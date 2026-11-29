//! The transformation engine.
//!
//! Target: the power log-frequency spectrogram of the input (one frame per
//! game tick, 3 bands per semitone). Dictionary: every usable Minecraft sound
//! event at every pitch of the grid, as a 1.5 s power spectrogram "atom".
//! Power, because overlapping sounds have unrelated phases: their powers add,
//! their magnitudes do not. A note's gain is the square root of its power
//! coefficient.
//!
//! The engine is a matching pursuit over (tick, atom) pairs: at each step it
//! places the single sound that removes the most squared error from the
//! residual spectrogram, anywhere in the current segment of ticks, with a gain in
//! [0, 1] (Minecraft cannot play a file louder than it is). Every atom is
//! non-negative, so placing a sound can only *lower* every other score: stale
//! scores stay valid upper bounds and only a handful need recomputing per step
//! (lazy greedy). That keeps whole songs fast.
//!
//! Segments of `SEGMENT` ticks run in two waves, even ones in parallel then odd
//! ones. A job owns its segment and the next one (an atom placed near the end
//! overlaps it), so jobs never share residual rows and the result is the same
//! whatever the number of threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::dictionary::Dictionary;
use crate::dsp;
use crate::linalg::{dot, dots_rows, energy, gemm_nt, gemv};

/// Ticks per pursuit segment (3.2 s). Segments run in parallel.
const SEGMENT: usize = 64;
/// Ticks checked for a better-aligned onset before committing.
const LOOKAHEAD: usize = 8;
/// Multiplicative updates per joint gain re-fit.
const REFINE_ITERS: usize = 25;
/// Candidates re-scored per lazy refresh.
const REFRESH: usize = 16;
/// Error weights: the target masks errors up to this many bands (1 semitone)
/// away, losing this factor per band...
const MASK_BANDS: usize = 3;
const MASK_DECAY: f32 = 0.7;
/// ...and never counts for less than this fraction of a loud bin (-30 dB).
const WEIGHT_FLOOR: f32 = 0.03;

/// Everything the quality slider (0-100) controls.
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub value: u32,
    /// Sounds started per tick at most.
    pub max_per_tick: u32,
    /// Pitch resolution of the dictionary.
    pub steps_per_semitone: usize,
    /// Stop when a sound would remove less than tau x a typical frame.
    pub tau: f64,
    /// Never play sounds quieter than this.
    pub min_gain: f32,
    /// Simultaneous sounds (the game mixes ~247 at most).
    pub max_voices: u32,
    /// Pursuit passes, each followed by a joint re-fit of all gains.
    pub rounds: usize,
}

impl Quality {
    pub fn from_slider(q: f64) -> Self {
        let q = q.clamp(0.0, 100.0);
        let t = q / 100.0;
        Quality {
            value: q.round_ties_even() as u32,
            max_per_tick: 1 + (t * 15.0).round_ties_even() as u32,
            steps_per_semitone: if q < 40.0 {
                1
            } else if q < 80.0 {
                2
            } else {
                4
            },
            tau: 10f64.powf(-0.3 - 2.2 * t),
            min_gain: (0.06 * (1.0 - t) + 0.01 * t) as f32,
            max_voices: (32.0 + t * 208.0).round_ties_even() as u32,
            rounds: 1 + (t * 3.0).round_ties_even() as usize,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Note {
    pub tick: usize,
    pub atom: usize,
    /// Linear amplitude actually heard (0..1].
    pub gain: f32,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub blocks: usize,
    pub refreshes: usize,
    pub deferred: usize,
    pub voice_limited: usize,
    pub threshold: f64,
}

pub struct Transcription {
    pub notes: Vec<Note>,
    pub n_ticks: usize,
    /// The input signal was multiplied by this before matching.
    pub scale: f64,
    /// 1 - |residual|^2 / |target|^2 (spectrogram model).
    pub explained: f64,
    pub seconds: f64,
    pub stats: Stats,
}

/// Squared-error reduction of the best gain g in [0, 1] for an atom.
#[inline]
fn delta(c: f32, n: f32) -> f32 {
    // also catches the infinite norm of an excluded atom (0 * inf = NaN)
    if !(n > 0.0 && n < f32::INFINITY) {
        return 0.0;
    }
    let g = (c / n).clamp(0.0, 1.0);
    g * (2.0 * c - g * n)
}

fn percentile(v: &mut [f32], p: f64) -> f64 {
    v.sort_by(f32::total_cmp);
    let pos = p / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let f = pos - lo as f64;
    v[lo] as f64 * (1.0 - f) + v[hi] as f64 * f
}

/// Scale (of the magnitudes) so the loud parts of the input carry the power of
/// about `level` typical sounds at full volume. `target` is in magnitudes,
/// the dictionary in power.
pub fn auto_scale(target: &[f32], dic: &Dictionary, level: f64) -> f64 {
    let (l, b) = (dic.n_frames, dic.bands);
    // each sound at the grid pitch closest to its own (the grid may be shifted)
    let half_step = std::f64::consts::LN_2 / (24 * dic.steps_per_semitone.max(1)) as f64;
    let mut peaks: Vec<f32> = (0..dic.len())
        .filter(|&i| dic.rates[i].ln().abs() <= half_step + 1e-9 && dic.second_moment(i).is_none())
        .map(|i| {
            dic.atom(i)
                .chunks_exact(b)
                .take(l)
                .map(|f| f.iter().sum::<f32>())
                .fold(f32::MIN, f32::max)
        })
        .collect();
    let atom_peak = if peaks.is_empty() {
        1.0
    } else {
        percentile(&mut peaks, 50.0)
    };
    let mut sums: Vec<f32> = target
        .chunks_exact(b)
        .map(|f| f.iter().map(|v| v * v).sum::<f32>())
        .filter(|&s| s > 0.0)
        .collect();
    let loud = if sums.is_empty() {
        1.0
    } else {
        percentile(&mut sums, 99.0)
    };
    (level * atom_peak / loud.max(1e-12)).sqrt()
}

/// What every segment of the pursuit shares (read-only).
struct Ctx<'a> {
    dic: &'a Dictionary,
    quality: &'a Quality,
    /// Ticks each atom keeps a voice busy.
    busy: &'a [usize],
    thr: f32,
    /// Perceptual weight of each (row, band) of the error, see `weights`.
    wgt: &'a [f32],
}

/// Turn a signal (mono, SR) into notes. `progress(fraction, n_sounds)` is
/// called from the worker threads as segments finish.
///
/// The pursuit runs on segments of `SEGMENT` ticks, in two waves: even
/// segments in parallel, then odd ones. A sound lasts at most `L` ticks, so two
/// even segments never touch the same part of the residual, and each odd
/// segment sees what its two neighbours placed. The result does not depend on
/// the number of threads.
pub fn transcribe(
    signal: &[f32],
    dic: &Dictionary,
    quality: &Quality,
    level: f64,
    progress: &(dyn Fn(f64, usize) + Sync),
) -> Transcription {
    let started = Instant::now();
    let (l, b) = (dic.n_frames, dic.bands);
    let m = dic.len();
    assert!(
        SEGMENT > l + LOOKAHEAD,
        "segments must be longer than an atom"
    );

    let n_ticks = signal.len().div_ceil(dsp::TICK).max(1);
    let mut x = vec![0.0f32; dsp::PAD];
    x.extend_from_slice(signal);
    let n_frames = n_ticks + dsp::PAD_FRAMES + 1;
    let mut target = dsp::spec(&x, Some(n_frames));
    let scale = auto_scale(&target, dic, level);
    for v in &mut target {
        *v *= scale as f32;
    }
    let rows = n_frames + l + SEGMENT + LOOKAHEAD;
    let mut tpad = vec![0.0f32; rows * b];
    tpad[..target.len()].copy_from_slice(&target);
    let wgt = weights(&tpad, n_frames, b);
    // from here on, everything is in power: sounds that overlap add their
    // power, not their magnitude (their phases are unrelated)
    let mag = tpad;
    let tpad: Vec<f32> = mag.iter().map(|v| v * v).collect();
    let wtar: Vec<f32> = tpad.iter().zip(&wgt).map(|(t, w)| t * w).collect();
    // the residual is kept weighted: W * (target - model)
    let mut r = wtar.clone();
    let total = energy(&target);

    let frame_e: Vec<f64> = tpad[..target.len()]
        .chunks_exact(b)
        .map(|f| f.iter().map(|&v| v as f64).sum())
        .collect();
    let frame_w: Vec<f64> = tpad[..target.len()]
        .chunks_exact(b)
        .zip(wtar.chunks_exact(b))
        .map(|(t, w)| t.iter().zip(w).map(|(&t, &w)| t as f64 * w as f64).sum())
        .collect();
    let emax = frame_e.iter().cloned().fold(0.0, f64::max);
    let active: Vec<f64> = frame_e
        .iter()
        .zip(&frame_w)
        .filter(|&(&e, _)| emax <= 0.0 || e > 1e-3 * emax)
        .map(|(_, &w)| w)
        .collect();
    let mean_active = if active.is_empty() {
        0.0
    } else {
        active.iter().sum::<f64>() / active.len() as f64
    };
    let thr = (quality.tau * mean_active) as f32;

    let busy: Vec<usize> = (0..m)
        .into_par_iter()
        .map(|i| {
            let e: Vec<f32> = dic
                .atom(i)
                .chunks_exact(b)
                .map(|f| f.iter().sum())
                .collect();
            let emax = e.iter().cloned().fold(f32::MIN, f32::max);
            match e.iter().rposition(|&v| v > 1e-8 * emax) {
                Some(p) => p + 1,
                None => l,
            }
        })
        .collect();
    let ctx = Ctx {
        dic,
        quality,
        busy: &busy,
        thr,
        wgt: &wgt,
    };

    let mut playing = vec![0u32; n_ticks + l + 1];
    let mut per_tick = vec![0u32; n_ticks];
    let mut notes: Vec<Note> = Vec::new();
    let mut stats = Stats {
        threshold: thr as f64,
        ..Default::default()
    };

    for rnd in 0..quality.rounds {
        let before = notes.len();
        let ticks_done = AtomicUsize::new(0);
        let placed = AtomicUsize::new(notes.len());

        // ---------------------------------------------------------- pursuit
        for wave in 0..2 {
            let off = wave * SEGMENT;
            if off >= n_ticks {
                break;
            }
            // each job owns its segment plus the next one: room for the atoms
            // (and the look-ahead) that start near its end
            let jobs: Vec<_> = r[off * b..]
                .chunks_mut(2 * SEGMENT * b)
                .zip(playing[off..].chunks_mut(2 * SEGMENT))
                .zip(per_tick[off..].chunks_mut(2 * SEGMENT))
                .enumerate()
                .map(|(j, ((r, p), t))| (off + 2 * j * SEGMENT, r, p, t))
                .collect();
            let results: Vec<(Vec<Note>, Stats)> = jobs
                .into_par_iter()
                .map(|(k0, r, playing, per_tick)| {
                    let w = SEGMENT.min(per_tick.len());
                    let mut st = Stats::default();
                    let found = pursue(&ctx, r, playing, &mut per_tick[..w], k0, &mut st);
                    let done = ticks_done.fetch_add(w, Ordering::Relaxed) + w;
                    let n = placed.fetch_add(found.len(), Ordering::Relaxed) + found.len();
                    progress(
                        (rnd as f64 + done as f64 / n_ticks as f64) / quality.rounds as f64,
                        n,
                    );
                    (found, st)
                })
                .collect();
            for (found, st) in results {
                notes.extend(found);
                stats.blocks += st.blocks;
                stats.refreshes += st.refreshes;
                stats.deferred += st.deferred;
                stats.voice_limited += st.voice_limited;
            }
        }

        // ------------------------------------------------------------ refit
        if quality.rounds > 1 || quality.value >= 20 {
            refine(
                &mut notes,
                dic,
                &wtar,
                &wgt,
                &mut r,
                rows,
                quality.min_gain.powi(2),
            );
            playing.iter_mut().for_each(|p| *p = 0);
            per_tick.iter_mut().for_each(|p| *p = 0);
            for n in &notes {
                for p in &mut playing[n.tick..n.tick + busy[n.atom]] {
                    *p += 1;
                }
                per_tick[n.tick] += 1;
            }
        }
        if rnd > 0 && notes.len() == before {
            break;
        }
    }

    notes.sort_by_key(|n| n.tick);
    // power coefficient -> amplitude
    for n in &mut notes {
        n.gain = n.gain.sqrt();
    }
    // in magnitudes, what the ear-facing preview would show
    let resid: f64 = (0..n_frames * b)
        .into_par_iter()
        .map(|k| {
            let model = (tpad[k] - r[k] / wgt[k]).max(0.0).sqrt();
            ((mag[k] - model) as f64).powi(2)
        })
        .sum();
    Transcription {
        notes,
        n_ticks,
        scale,
        explained: 1.0 - resid / total.max(1e-12),
        seconds: started.elapsed().as_secs_f64(),
        stats,
    }
}

/// Greedy pursuit on one segment of `per_tick.len()` ticks starting at tick
/// `k0`. `r` and `playing` start at that tick too, and reach at least
/// `L + LOOKAHEAD` ticks past the segment.
fn pursue(
    ctx: &Ctx,
    r: &mut [f32],
    playing: &mut [u32],
    per_tick: &mut [u32],
    k0: usize,
    stats: &mut Stats,
) -> Vec<Note> {
    let (dic, quality, busy, thr) = (ctx.dic, ctx.quality, ctx.busy, ctx.thr);
    let (l, b) = (dic.n_frames, dic.bands);
    let lb = l * b;
    let a = &dic.atoms;
    let m = dic.len();
    let w = per_tick.len();

    let mut wbuf = vec![0.0f32; w * lb];
    for t in 0..w {
        wbuf[t * lb..(t + 1) * lb].copy_from_slice(&r[t * b..t * b + lb]);
    }
    let mut cmat = vec![0.0f32; w * m];
    gemm_nt(&wbuf, w, lb, a, m, &mut cmat);
    // weighted norms: the weights move under the atom, so one per (tick, atom)
    let wl = &ctx.wgt[k0 * b..];
    for t in 0..w {
        wbuf[t * lb..(t + 1) * lb].copy_from_slice(&wl[t * b..t * b + lb]);
    }
    let nmat = weighted_norms(dic, &wbuf, w);
    drop(wbuf);
    let mut dmat = vec![0.0f32; w * m];
    dmat.par_chunks_mut(m)
        .zip(cmat.par_chunks(m))
        .zip(nmat.par_chunks(m))
        .for_each(|((d, c), n)| {
            for j in 0..m {
                d[j] = delta(c[j], n[j]);
            }
        });
    stats.blocks += 1;
    let mut idx: Vec<usize> = (0..m).collect();
    let mut fresh = vec![0.0f32; m];
    let mut notes = Vec::new();
    let mut exact_top = vec![true; w];
    let mut rowbound: Vec<f32> = (0..w)
        .map(|t| {
            if per_tick[t] >= quality.max_per_tick {
                -1.0
            } else {
                dmat[t * m..(t + 1) * m]
                    .iter()
                    .cloned()
                    .fold(f32::MIN, f32::max)
            }
        })
        .collect();

    loop {
        let t = argmax(&rowbound);
        if rowbound[t] < thr {
            break;
        }
        let row_c = &mut cmat[t * m..(t + 1) * m];
        let row_d = &mut dmat[t * m..(t + 1) * m];
        let row_n = &nmat[t * m..(t + 1) * m];
        if !exact_top[t] {
            let res = &r[t * b..t * b + lb];
            let mut s = REFRESH;
            loop {
                if s >= m / 4 {
                    gemv(a, m, lb, res, row_c);
                    for j in 0..m {
                        row_d[j] = delta(row_c[j], row_n[j]);
                    }
                    break;
                }
                // the s+1 highest bounds, the (s+1)-th one last
                idx.select_nth_unstable_by(s, |&i, &j| row_d[j].total_cmp(&row_d[i]));
                idx[..s + 1].sort_unstable_by(|&i, &j| row_d[j].total_cmp(&row_d[i]));
                let (top, rest) = (&idx[..s], idx[s]);
                dots_rows(a, lb, &dic.support, top, res, &mut fresh[..s]);
                let mut best = f32::MIN;
                for (q, &i) in top.iter().enumerate() {
                    row_c[i] = fresh[q];
                    row_d[i] = delta(fresh[q], row_n[i]);
                    best = best.max(row_d[i]);
                }
                stats.refreshes += 1;
                if best >= row_d[rest] {
                    break;
                }
                s *= 4;
            }
            exact_top[t] = true;
        }
        let i = argmax(row_d);
        let v = row_d[i];
        rowbound[t] = v;
        if v < thr {
            continue; // row exhausted (rowbound[t] now below thr)
        }
        rowbound[t] = f32::NEG_INFINITY;
        let other = rowbound.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        rowbound[t] = v;
        if v < other {
            continue; // another tick may do better: look there first
        }
        let g = (row_c[i] / row_n[i]).min(1.0);
        let ai = dic.active(i);
        // g is a power coefficient: the amplitude heard is its square root
        let mut ok = g >= quality.min_gain * quality.min_gain;
        if ok {
            // would this very sound fit better a few ticks later?
            let later = (1..=LOOKAHEAD)
                .map(|j| {
                    let rows = (t + j) * b..(t + j) * b + ai.len();
                    let wr = &wl[rows.clone()];
                    let n: f32 = match dic.second_moment(i) {
                        Some(q) => dot(&q[..ai.len()], wr),
                        None => ai.iter().zip(wr).map(|(a, w)| a * a * w).sum(),
                    };
                    delta(dot(&r[rows], ai), n)
                })
                .fold(f32::MIN, f32::max);
            if later > v {
                ok = false;
                stats.deferred += 1;
            }
        }
        if ok && playing[t..t + busy[i]].iter().max().copied().unwrap_or(0) >= quality.max_voices {
            ok = false;
            stats.voice_limited += 1;
        }
        if !ok {
            row_d[i] = -1.0;
            exact_top[t] = false;
            continue;
        }
        // commit
        for ((rv, av), wv) in r[t * b..].iter_mut().zip(ai).zip(&wl[t * b..]) {
            *rv -= g * av * wv;
        }
        notes.push(Note {
            tick: k0 + t,
            atom: i,
            gain: g,
        });
        for p in &mut playing[t..t + busy[i]] {
            *p += 1;
        }
        per_tick[t] += 1;
        row_c[i] -= g * row_n[i];
        row_d[i] = delta(row_c[i], row_n[i]);
        // scores near this tick only dropped: their maxima are now bounds
        for e in &mut exact_top[t.saturating_sub(l - 1)..(t + l).min(w)] {
            *e = false;
        }
        if per_tick[t] >= quality.max_per_tick {
            rowbound[t] = -1.0;
        }
    }
    notes
}

/// Weight of the squared error at each (row, band): `(ref / (S + floor))^3`,
/// where S is the target magnitude spread a little across bands and ticks
/// (what masks an error there) and `ref` a loud bin. The error is on power:
/// `dP^2 / S^3 ~ 4 dA^2 / S`, a magnitude error relative to the level. An error over a quiet part of the spectrum is far more audible than
/// the same error under a loud one; without this, the pursuit happily matches
/// a loud peak with a bell and leaves its ringing partials everywhere else.
fn weights(tpad: &[f32], n_frames: usize, b: usize) -> Vec<f32> {
    let (nl, ns) = (dsp::n_long(), dsp::n_short());
    // (columns, band spread) of each block of a row; the short frames share
    // one loudness reference
    let mut blocks = vec![(0..nl, MASK_BANDS)];
    for k in 0..if ns > 0 { dsp::SUB } else { 0 } {
        blocks.push((nl + k * ns..nl + (k + 1) * ns, 1));
    }
    let decay = MASK_DECAY;
    let rows = tpad.len() / b;
    // across bands, within each block
    let mut sb = vec![0.0f32; rows * b];
    sb.par_chunks_mut(b)
        .zip(tpad.par_chunks(b))
        .for_each(|(o, x)| {
            for (cols, spread) in &blocks {
                let (lo, hi) = (cols.start, cols.end);
                for j in lo..hi {
                    let mut v = x[j];
                    let mut d = 1.0;
                    for k in 1..=*spread {
                        d *= decay;
                        if j >= lo + k {
                            v = v.max(d * x[j - k]);
                        }
                        if j + k < hi {
                            v = v.max(d * x[j + k]);
                        }
                    }
                    o[j] = v;
                }
            }
        });
    // across ticks (masking lasts a little after a sound, less before)
    let mut s = sb.clone();
    for f in 0..rows {
        for (k, d) in [(1usize, 0.5f32), (2, 0.25)] {
            if f >= k {
                for j in 0..b {
                    s[f * b + j] = s[f * b + j].max(d * sb[(f - k) * b + j]);
                }
            }
        }
        if f + 1 < rows {
            for j in 0..b {
                s[f * b + j] = s[f * b + j].max(0.25 * sb[(f + 1) * b + j]);
            }
        }
    }
    let groups = [0..nl, nl..b];
    for cols in groups {
        if cols.is_empty() {
            continue;
        }
        let mut loud: Vec<f32> = tpad[..n_frames * b]
            .chunks_exact(b)
            .flat_map(|r| r[cols.clone()].iter().cloned())
            .filter(|&v| v > 0.0)
            .collect();
        let reference = if loud.is_empty() {
            1.0
        } else {
            percentile(&mut loud, 99.0) as f32
        };
        let eps = (WEIGHT_FLOOR * reference).max(1e-12);
        s.par_chunks_mut(b).for_each(|r| {
            for v in &mut r[cols.clone()] {
                *v = ((reference + eps) / (*v + eps)).powi(3);
            }
        });
    }
    s
}

/// `n[t][i] = sum over the atom of W(t + .) * a_i^2`, for the `w` weight windows
/// in `win` (w x lb).
fn weighted_norms(dic: &Dictionary, win: &[f32], w: usize) -> Vec<f32> {
    const CH: usize = 128;
    let (lb, m) = (dic.width(), dic.len());
    let parts: Vec<Vec<f32>> = (0..m.div_ceil(CH))
        .into_par_iter()
        .map(|c| {
            let (j0, j1) = (c * CH, ((c + 1) * CH).min(m));
            // E[P^2]: for a random sound the expected error also pays its variance
            let mut sq = Vec::with_capacity((j1 - j0) * lb);
            for i in j0..j1 {
                match dic.second_moment(i) {
                    Some(q) => sq.extend_from_slice(q),
                    None => sq.extend(dic.atom(i).iter().map(|v| v * v)),
                }
            }
            let mut out = vec![0.0f32; w * (j1 - j0)];
            gemm_nt(win, w, lb, &sq, j1 - j0, &mut out);
            out
        })
        .collect();
    let mut n = vec![0.0f32; w * m];
    for (c, part) in parts.iter().enumerate() {
        let (j0, k) = (c * CH, part.len() / w);
        for t in 0..w {
            n[t * m + j0..t * m + j0 + k].copy_from_slice(&part[t * k..(t + 1) * k]);
        }
    }
    // an infinite norm makes the best gain 0: the atom is never placed
    for (i, _) in dic.excluded.iter().enumerate().filter(|e| *e.1) {
        for t in 0..w {
            n[t * m + i] = f32::INFINITY;
        }
    }
    n
}

/// First index of the maximum.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Overlap-add every note into a (rows x bands) buffer.
fn model(
    notes: &[Note],
    gains: &[f32],
    dic: &Dictionary,
    rows: usize,
    order: &[usize],
) -> Vec<f32> {
    let (l, b) = (dic.n_frames, dic.bands);
    const CHUNK: usize = 64;
    let mut out = vec![0.0f32; rows * b];
    out.par_chunks_mut(CHUNK * b)
        .enumerate()
        .for_each(|(c, chunk)| {
            let (r0, r1) = (c * CHUNK, c * CHUNK + chunk.len() / b);
            // notes (sorted by tick through `order`) whose atom overlaps [r0, r1)
            let first = order.partition_point(|&q| notes[q].tick + l <= r0);
            for &q in &order[first..] {
                let n = &notes[q];
                if n.tick >= r1 {
                    break;
                }
                let g = gains[q];
                if g == 0.0 {
                    continue;
                }
                let ai = dic.atom(n.atom);
                let lo = r0.max(n.tick);
                let hi = r1.min(n.tick + l);
                let src = &ai[(lo - n.tick) * b..(hi - n.tick) * b];
                let dst = &mut chunk[(lo - r0) * b..(hi - r0) * b];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += g * s;
                }
            }
        });
    out
}

/// Jointly re-fit every gain (non-negative least squares with g <= 1,
/// multiplicative updates) and rebuild the residual. Greedy gains are myopic:
/// early sounds overshoot, later ones then cannot fit.
fn refine(
    notes: &mut Vec<Note>,
    dic: &Dictionary,
    wtar: &[f32],
    wgt: &[f32],
    r: &mut [f32],
    rows: usize,
    min_gain: f32,
) {
    if notes.is_empty() {
        return;
    }
    let b = dic.bands;
    let mut order: Vec<usize> = (0..notes.len()).collect();
    order.sort_by_key(|&q| notes[q].tick);
    let window = |buf: &[f32], n: &Note| -> f32 {
        let ai = dic.active(n.atom);
        dot(ai, &buf[n.tick * b..n.tick * b + ai.len()])
    };
    let weighted = |mut v: Vec<f32>| {
        v.par_iter_mut().zip(wgt).for_each(|(v, w)| *v *= w);
        v
    };
    let num: Vec<f32> = notes.par_iter().map(|n| window(wtar, n)).collect();
    // variance of a random sound under the weights: its expected error grows
    // by g^2 * var on top of the error of its average
    let var: Vec<f32> = notes
        .par_iter()
        .map(|n| match dic.second_moment(n.atom) {
            Some(q) => {
                let ai = dic.active(n.atom);
                let w = &wgt[n.tick * b..n.tick * b + ai.len()];
                ai.iter()
                    .zip(q)
                    .zip(w)
                    .map(|((a, q), w)| (q - a * a).max(0.0) * w)
                    .sum()
            }
            None => 0.0,
        })
        .collect();
    let mut g: Vec<f32> = notes.iter().map(|n| n.gain).collect();
    for _ in 0..REFINE_ITERS {
        let approx = weighted(model(notes, &g, dic, rows, &order));
        g = notes
            .par_iter()
            .zip(g.par_iter())
            .zip(num.par_iter())
            .zip(var.par_iter())
            .map(|(((n, &gi), &nu), &va)| {
                (gi * nu / (window(&approx, n) + gi * va).max(1e-12)).min(1.0)
            })
            .collect();
    }
    // sounds the re-fit made inaudible are dropped
    for gi in &mut g {
        if *gi < min_gain {
            *gi = 0.0;
        }
    }
    let approx = weighted(model(notes, &g, dic, rows, &order));
    for ((rv, tv), av) in r.iter_mut().zip(wtar).zip(&approx) {
        *rv = tv - av;
    }
    let mut kept = Vec::with_capacity(notes.len());
    for (n, &gi) in notes.iter().zip(&g) {
        if gi > 0.0 {
            kept.push(Note { gain: gi, ..*n });
        }
    }
    *notes = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_matches_the_readme_table() {
        let q0 = Quality::from_slider(0.0);
        let q50 = Quality::from_slider(50.0);
        let q100 = Quality::from_slider(100.0);
        assert_eq!(
            (q0.max_per_tick, q50.max_per_tick, q100.max_per_tick),
            (1, 9, 16)
        );
        assert_eq!(
            (
                q0.steps_per_semitone,
                q50.steps_per_semitone,
                q100.steps_per_semitone
            ),
            (1, 2, 4)
        );
        assert_eq!(
            (q0.max_voices, q50.max_voices, q100.max_voices),
            (32, 136, 240)
        );
        assert_eq!((q0.rounds, q50.rounds, q100.rounds), (1, 3, 4));
    }
}
