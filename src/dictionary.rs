//! The dictionary: every usable Minecraft sound at every pitch of the grid,
//! stored as a fixed-size log-frequency power spectrogram ("atom").
//!
//! A sound event with several files (the game picks one at random) is stored
//! as the average power of its files, plus the average of their squares: the
//! engine needs that second moment to know how much the random pick costs.

use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use sha1::{Digest, Sha1};

use crate::assets::{Assets, SoundEntry};
use crate::dsp;
use crate::linalg::energy;

pub const ATOM_SECONDS: f64 = 1.5;
/// Drop (sound, pitch) pairs that keep >10% of their energy past the atom.
pub const MAX_TAIL: f64 = 0.10;
const CACHE_MAGIC: &[u8; 8] = b"MCADIC02";
/// Pitch grid of the random sounds, in semitones (their pick is random anyway).
pub const RANDOM_STEP: i64 = 2;
/// Keep a random sound at a pitch only if its files look alike: the power of
/// their average is at least this share of their average power.
pub const MIN_CONSISTENCY: f64 = 0.5;
const NONE: u32 = u32::MAX;

/// Heard playback rates: every `1/steps` semitone, shifted by `tuning` cents,
/// within the game's [0.5, 2].
pub fn rate_grid(steps_per_semitone: usize, tuning: i32) -> Vec<f64> {
    grid(100.0 / steps_per_semitone as f64, tuning)
}

fn grid(step_cents: f64, tuning: i32) -> Vec<f64> {
    let n = (1200.0 / step_cents).round() as i64 + 1;
    (-n..=n)
        .map(|i| 2f64.powf((i as f64 * step_cents + tuning as f64) / 1200.0))
        .filter(|&r| (0.5 - 1e-9..=2.0 + 1e-9).contains(&r))
        .collect()
}

/// Grid shift (cents, a multiple of 5) that puts a pitch step on a recording
/// tuned `detected` cents away from A = 440 Hz.
pub fn grid_offset(detected: f64, steps_per_semitone: usize) -> i32 {
    let spacing = 100.0 / steps_per_semitone as f64;
    let c = (detected / 5.0).round() * 5.0;
    let wrapped = c - spacing * ((c + spacing / 2.0) / spacing).floor();
    (wrapped.round() as i32) / 5 * 5
}

/// The shift used unless asked otherwise: only on the 1-semitone grid, and only
/// for a recording at least 15 cents off. Finer grids already land within a
/// few cents, and shifting them costs the atoms the [0.5, 2] range cuts off,
/// which measured slightly worse.
pub fn auto_offset(detected: f64, steps_per_semitone: usize) -> i32 {
    let c = grid_offset(detected, steps_per_semitone);
    if steps_per_semitone == 1 && c.abs() >= 15 {
        c
    } else {
        0
    }
}

pub fn atom_frames() -> usize {
    (ATOM_SECONDS * dsp::SR as f64 / dsp::HOP as f64).round() as usize
}

pub struct Dictionary {
    pub sounds: Vec<SoundEntry>,
    /// Index into `sounds`, per atom.
    pub sound_idx: Vec<u32>,
    /// Playback rate actually heard (of the first file), per atom.
    pub rates: Vec<f64>,
    /// Power spectrograms (squared magnitudes), (atoms x n_frames x bands),
    /// row-major. For a random sound, the average over its files.
    pub atoms: Vec<f32>,
    pub n_frames: usize,
    pub bands: usize,
    /// Per atom, its row in `second`, or NONE for a single-file sound.
    pub second_idx: Vec<u32>,
    /// Average of the squared power over the files of each random atom.
    pub second: Vec<f32>,
    /// Floats worth reading per atom, see `active` (not stored in the cache).
    pub support: Vec<u32>,
    /// Atoms the engine must not use (empty: none), see `exclude`.
    pub excluded: Vec<bool>,
    pub steps_per_semitone: usize,
    /// Shift of the pitch grid, in cents (see `grid_offset`).
    pub tuning: i32,
}

impl Dictionary {
    pub fn len(&self) -> usize {
        self.rates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rates.is_empty()
    }

    /// Floats per atom.
    pub fn width(&self) -> usize {
        self.n_frames * self.bands
    }

    pub fn atom(&self, i: usize) -> &[f32] {
        let w = self.width();
        &self.atoms[i * w..(i + 1) * w]
    }

    /// E[P^2] of the atom: what its squared norm really is, on average.
    pub fn second_moment(&self, i: usize) -> Option<&[f32]> {
        let k = *self.second_idx.get(i)?;
        if k == NONE {
            return None;
        }
        let w = self.width();
        Some(&self.second[k as usize * w..(k as usize + 1) * w])
    }

    pub fn sound(&self, atom: usize) -> &SoundEntry {
        &self.sounds[self.sound_idx[atom] as usize]
    }

    /// The atom up to its last non-zero value (rounded up to 8 floats, so a
    /// dot product over it adds exactly the same terms as over the whole atom).
    /// Sounds shorter than 1.5 s end in zeros: about 28 % of the dictionary.
    pub fn active(&self, i: usize) -> &[f32] {
        let w = self.width();
        &self.atoms[i * w..i * w + self.support[i] as usize]
    }

    /// Forbid every sound whose event name contains one of `patterns`
    /// (case-insensitive). Returns the events left out.
    pub fn exclude(&mut self, patterns: &[String]) -> Vec<String> {
        let pats: Vec<String> = patterns
            .iter()
            .map(|p| p.trim().to_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        let off: Vec<bool> = self
            .sounds
            .iter()
            .map(|s| {
                let e = s.event.to_lowercase();
                pats.iter().any(|p| e.contains(p.as_str()))
            })
            .collect();
        self.excluded = self.sound_idx.iter().map(|&i| off[i as usize]).collect();
        let mut names: Vec<String> = self
            .sounds
            .iter()
            .zip(&off)
            .filter(|(_, o)| **o)
            .map(|(s, _)| s.event.trim_start_matches("minecraft:").to_string())
            .collect();
        names.dedup();
        names
    }

    pub fn is_excluded(&self, atom: usize) -> bool {
        self.excluded.get(atom).copied().unwrap_or(false)
    }

    fn finish(mut self) -> Self {
        let w = self.width();
        self.support = self
            .atoms
            .par_chunks(w)
            .map(|a| {
                let last = a.iter().rposition(|&v| v != 0.0).map_or(0, |p| p + 1);
                last.next_multiple_of(8).min(w) as u32
            })
            .collect();
        self
    }

    pub fn cache_path(assets: &Assets, steps_per_semitone: usize, tuning: i32) -> PathBuf {
        let sounds = assets.usable_sounds();
        let mut h = Sha1::new();
        h.update(format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|",
            assets.version,
            dsp::short_gain(),
            dsp::SHORT_FFT,
            dsp::SUB,
            dsp::SHORT_FMIN + dsp::SHORT_SEMIS * 1e4,
            tuning,
            RANDOM_STEP,
            MIN_CONSISTENCY,
            steps_per_semitone,
            atom_frames(),
            dsp::N_FFT,
            dsp::HOP,
            dsp::n_bands(),
            dsp::tilt(),
            MAX_TAIL
        ));
        for s in &sounds {
            h.update(s.event.as_bytes());
            for v in &s.variants {
                h.update(format!("|{}|{}|{}|{}", v.file, v.volume, v.pitch, v.weight));
            }
            h.update(";");
        }
        let sig: String = h
            .finalize()
            .iter()
            .take(6)
            .map(|b| format!("{b:02x}"))
            .collect();
        assets.cache_dir.join(format!(
            "{}{}c-{sig}.bin",
            Self::cache_prefix(assets, steps_per_semitone),
            tuning
        ))
    }

    /// One cached dictionary per version and pitch step: a build for another
    /// tuning replaces it (they are up to 1 GB each).
    fn cache_prefix(assets: &Assets, steps_per_semitone: usize) -> String {
        format!("dict-{}-{}st-", assets.version, steps_per_semitone)
    }

    /// Load the cached dictionary, or None if it has not been built yet.
    pub fn load(assets: &Assets, steps_per_semitone: usize, tuning: i32) -> Result<Option<Self>> {
        let path = Self::cache_path(assets, steps_per_semitone, tuning);
        if !path.exists() {
            return Ok(None);
        }
        let sounds = assets.usable_sounds();
        let mut f = BufReader::with_capacity(1 << 20, fs::File::open(&path)?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Ok(None);
        }
        let mut u = [0u8; 8];
        let mut read_u64 = |f: &mut BufReader<fs::File>| -> Result<usize> {
            f.read_exact(&mut u)?;
            Ok(u64::from_le_bytes(u) as usize)
        };
        let m = read_u64(&mut f)?;
        let n_frames = read_u64(&mut f)?;
        let bands = read_u64(&mut f)?;
        if n_frames != atom_frames() || bands != dsp::n_bands() {
            return Ok(None);
        }
        let mut sound_idx = vec![0u32; m];
        f.read_exact(bytemuck::cast_slice_mut(&mut sound_idx))?;
        let mut rates = vec![0f64; m];
        f.read_exact(bytemuck::cast_slice_mut(&mut rates))?;
        let n_second = read_u64(&mut f)?;
        let mut second_idx = vec![0u32; m];
        f.read_exact(bytemuck::cast_slice_mut(&mut second_idx))?;
        let mut atoms = vec![0f32; m * n_frames * bands];
        f.read_exact(bytemuck::cast_slice_mut(&mut atoms))?;
        let mut second = vec![0f32; n_second * n_frames * bands];
        f.read_exact(bytemuck::cast_slice_mut(&mut second))?;
        if sound_idx.iter().any(|&i| i as usize >= sounds.len())
            || second_idx
                .iter()
                .any(|&k| k != NONE && k as usize >= n_second)
        {
            bail!("corrupt dictionary cache {}", path.display());
        }
        Ok(Some(
            Dictionary {
                sounds,
                sound_idx,
                rates,
                atoms,
                n_frames,
                bands,
                second_idx,
                second,
                support: Vec::new(),
                excluded: Vec::new(),
                steps_per_semitone,
                tuning,
            }
            .finish(),
        ))
    }

    /// Build the dictionary and cache it. `progress(done, total)` counts sounds.
    pub fn build(
        assets: &Assets,
        steps_per_semitone: usize,
        tuning: i32,
        progress: &(dyn Fn(usize, usize) + Sync),
    ) -> Result<Self> {
        let sounds = assets.usable_sounds();
        let rates = rate_grid(steps_per_semitone, tuning);
        let l = atom_frames();
        let done = AtomicUsize::new(0);
        let random_rates = grid(100.0 * RANDOM_STEP as f64, tuning);
        let per_sound: Vec<Vec<Atom>> = sounds
            .par_iter()
            .map(|s| {
                let grid = if s.is_random() { &random_rates } else { &rates };
                let r = atoms_for(assets, s, grid, l).with_context(|| format!("sound {}", s.event));
                progress(done.fetch_add(1, Ordering::Relaxed) + 1, sounds.len());
                r
            })
            .collect::<Result<_>>()?;
        let bands = dsp::n_bands();
        let mut d = Dictionary {
            sounds,
            sound_idx: Vec::new(),
            rates: Vec::new(),
            atoms: Vec::new(),
            n_frames: l,
            bands,
            second_idx: Vec::new(),
            second: Vec::new(),
            support: Vec::new(),
            excluded: Vec::new(),
            steps_per_semitone,
            tuning,
        };
        let total: usize = per_sound.iter().map(Vec::len).sum();
        d.atoms.reserve_exact(total * l * bands);
        for (i, list) in per_sound.into_iter().enumerate() {
            for a in list {
                d.sound_idx.push(i as u32);
                d.rates.push(a.rate);
                d.atoms.extend_from_slice(&a.mean);
                match a.second {
                    Some(q) => {
                        d.second_idx.push((d.second.len() / (l * bands)) as u32);
                        d.second.extend_from_slice(&q);
                    }
                    None => d.second_idx.push(NONE),
                }
            }
        }
        let prefix = Self::cache_prefix(assets, steps_per_semitone);
        d.save(
            &Self::cache_path(assets, steps_per_semitone, tuning),
            &prefix,
        )?;
        Ok(d.finish())
    }

    fn save(&self, path: &Path, prefix: &str) -> Result<()> {
        let dir = path.parent().unwrap();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        // unique: two builds of the same dictionary may run at once
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let tmp = dir.join(format!(
            "building-{}-{}-{name}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        {
            let mut f = BufWriter::with_capacity(1 << 20, fs::File::create(&tmp)?);
            f.write_all(CACHE_MAGIC)?;
            for v in [self.len(), self.n_frames, self.bands] {
                f.write_all(&(v as u64).to_le_bytes())?;
            }
            f.write_all(bytemuck::cast_slice(&self.sound_idx))?;
            f.write_all(bytemuck::cast_slice(&self.rates))?;
            let n_second = self.second.len() / self.width().max(1);
            f.write_all(&(n_second as u64).to_le_bytes())?;
            f.write_all(bytemuck::cast_slice(&self.second_idx))?;
            f.write_all(bytemuck::cast_slice(&self.atoms))?;
            f.write_all(bytemuck::cast_slice(&self.second))?;
            f.flush()?;
        }
        // stale builds (other parameters or formats) are hundreds of MB each
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with(prefix) && n != name {
                    let _ = fs::remove_file(e.path());
                }
            }
        }
        fs::rename(&tmp, path).with_context(|| format!("cannot write {}", path.display()))?;
        Ok(())
    }
}

struct Atom {
    rate: f64,
    mean: Vec<f32>,
    second: Option<Vec<f32>>,
}

/// Power spectrogram of one file played at `rate`, or None if too much of it
/// lasts past the atom.
fn power_at(x: &[f32], rate: f64, amp: f64, l: usize) -> Option<Vec<f32>> {
    let covered = (l - 1) * dsp::HOP + dsp::N_FFT - dsp::PAD;
    let y = dsp::play_rate(x, rate);
    let tot = energy(&y);
    if tot <= 0.0 {
        return None;
    }
    let tail = if y.len() > covered {
        energy(&y[covered..])
    } else {
        0.0
    };
    if tail / tot > MAX_TAIL {
        return None;
    }
    let mut yp = vec![0.0f32; dsp::PAD];
    yp.extend_from_slice(&y[..y.len().min(covered)]);
    let a2 = (amp * amp) as f32;
    Some(
        dsp::spec(&yp, Some(l))
            .into_iter()
            .map(|v| v * v * a2)
            .collect(),
    )
}

/// The atoms of one sound event over a grid of rates (heard rates of its first
/// file). For a random event: the game multiplies the /playsound pitch and
/// volume by each file's own, then clamps the pitch to [0.5, 2].
fn atoms_for(assets: &Assets, s: &SoundEntry, rates: &[f64], l: usize) -> Result<Vec<Atom>> {
    let mut files = Vec::new();
    for v in &s.variants {
        let x = dsp::load_ogg(&assets.variant_path(v)?)?;
        if x.len() < 32 || energy(&x) < 1e-6 {
            if s.is_random() {
                continue;
            }
            return Ok(Vec::new());
        }
        files.push((v, x));
    }
    let wsum: f64 = files.iter().map(|(v, _)| v.weight).sum();
    if files.is_empty() || wsum <= 0.0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    'rates: for &r in rates {
        let cmd = r / s.pitch;
        if !(cmd > 0.0 && cmd <= 2.0) {
            continue;
        }
        if !s.is_random() {
            if let Some(p) = power_at(&files[0].1, r, 1.0, l) {
                out.push(Atom {
                    rate: r,
                    mean: p,
                    second: None,
                });
            }
            continue;
        }
        let w = l * dsp::n_bands();
        let (mut mean, mut second) = (vec![0.0f32; w], vec![0.0f32; w]);
        for (v, x) in &files {
            let heard = (cmd * v.pitch).clamp(0.5, 2.0);
            let Some(p) = power_at(x, heard, v.volume / s.volume, l) else {
                continue 'rates;
            };
            let f = (v.weight / wsum) as f32;
            for ((m, q), p) in mean.iter_mut().zip(&mut second).zip(&p) {
                *m += f * p;
                *q += f * p * p;
            }
        }
        let e2: f64 = mean.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let eq: f64 = second.iter().map(|&v| v as f64).sum();
        if eq <= 0.0 || e2 / eq < MIN_CONSISTENCY {
            continue;
        }
        out.push(Atom {
            rate: r,
            mean,
            second: Some(second),
        });
    }
    Ok(out)
}
