//! Signal processing: decoding, playback-rate change, STFT and semitone filterbank.

use std::fs::File;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Analysis and render sample rate.
pub const SR: usize = 48_000;
/// One Minecraft game tick (50 ms) in samples.
pub const TICK: usize = SR / 20;
/// STFT hop: one frame per tick (sounds can only start on ticks).
pub const HOP: usize = TICK;
/// ~170 ms: resolves a semitone down to ~100 Hz.
pub const N_FFT: usize = 8192;
pub const BANDS_PER_SEMITONE: usize = 3;
pub const FMIN: f64 = 40.0;
pub const FMAX: f64 = 12_000.0;
pub const TILT_PIVOT: f64 = 500.0;
/// Frames whose window reaches back before an onset: every signal is padded by
/// this many hops so that "sound starts at tick k" == "atom frame 0 at frame k".
pub const PAD_FRAMES: usize = N_FFT.div_ceil(HOP) - 1;
pub const PAD: usize = PAD_FRAMES * HOP;

/// Spectral tilt of the matching error: band weight = (f / TILT_PIVOT)^TILT.
/// Music and speech lose ~3-6 dB per octave, so an unweighted error would only
/// care about the bass; the same linear weight on target and dictionary keeps
/// the additive model exact. Override with `MCAUDIO_TILT`.
pub fn tilt() -> f64 {
    static T: OnceLock<f64> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("MCAUDIO_TILT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5)
    })
}

// ---------------------------------------------------------------- decoding

/// Decode a file with symphonia: (mono samples, sample rate).
fn decode_native(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow!("no audio track"))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("no audio codec parameters"))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())?;

    let mut mono = Vec::new();
    let mut buf: Vec<f32> = Vec::new();
    let mut rate = 0u32;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::ResetRequired) => break,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        let audio = match decoder.decode(&packet) {
            Ok(a) => a,
            Err(SymError::DecodeError(_)) | Err(SymError::IoError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        rate = audio.spec().rate();
        let ch = audio.spec().channels().count().max(1);
        buf.resize(audio.samples_interleaved(), 0.0);
        audio.copy_to_slice_interleaved(&mut buf);
        let inv = 1.0 / ch as f32;
        mono.extend(buf.chunks_exact(ch).map(|f| f.iter().sum::<f32>() * inv));
    }
    if rate == 0 {
        bail!("no audio decoded");
    }
    Ok((mono, rate))
}

/// Plain media containers only: playlist-like demuxers (hls, concat, ...) can
/// make ffmpeg open other files.
const FFMPEG_FORMATS: &str = "mp3,wav,flac,ogg,mov,mp4,m4a,matroska,webm,aiff,caf,aac,asf,avi,\
                              w64,au,amr,ape,wv,mpegts,mpeg,flv";

/// Fallback for formats symphonia cannot read (opus, wma, ...): ffmpeg, if installed.
fn decode_ffmpeg(path: &Path) -> Result<Vec<f32>> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
        ])
        .args(["-format_whitelist", FFMPEG_FORMATS, "-i"])
        .arg(path)
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            &SR.to_string(),
            "-f",
            "f32le",
            "-",
        ])
        .output()
        .context("ffmpeg not found")?;
    if !out.status.success() {
        bail!("{}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// Decode any audio file (or the audio of a video) to mono f32 at SR.
pub fn load_any(path: &Path) -> Result<Vec<f32>> {
    match decode_native(path) {
        Ok((x, rate)) => Ok(resample(&x, rate as usize, SR)),
        Err(native) => decode_ffmpeg(path).map_err(|ff| {
            anyhow!(
                "cannot decode {}: {native} (ffmpeg fallback: {ff})",
                path.display()
            )
        }),
    }
}

/// Decode a Minecraft .ogg to mono f32 at SR.
pub fn load_ogg(path: &Path) -> Result<Vec<f32>> {
    let (x, rate) = decode_native(path)?;
    Ok(resample(&x, rate as usize, SR))
}

// -------------------------------------------------------------- resampling

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..200 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Polyphase resampling with a Kaiser-windowed sinc, like scipy's resample_poly.
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let g = gcd(from, to);
    let (up, down) = (to / g, from / g);
    let max_rate = up.max(down);
    let half = 10 * max_rate;
    let taps = 2 * half + 1;
    let cutoff = 1.0 / max_rate as f64;
    let beta = 5.0;
    let i0b = bessel_i0(beta);
    let mut h: Vec<f64> = (0..taps)
        .map(|n| {
            let m = n as f64 - half as f64;
            let s = if m == 0.0 {
                1.0
            } else {
                let a = std::f64::consts::PI * cutoff * m;
                a.sin() / a
            };
            let r = 2.0 * n as f64 / (taps - 1) as f64 - 1.0;
            cutoff * s * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect();
    let sum: f64 = h.iter().sum();
    for v in &mut h {
        *v *= up as f64 / sum;
    }
    let h: Vec<f32> = h.into_iter().map(|v| v as f32).collect();
    let n_out = (x.len() * up).div_ceil(down);
    let mut y = vec![0.0f32; n_out];
    y.par_chunks_mut(4096).enumerate().for_each(|(c, out)| {
        for (j, o) in out.iter_mut().enumerate() {
            let m = c * 4096 + j;
            let t = m * down + half; // position in the upsampled signal + filter delay
            let k_lo = t.saturating_sub(2 * half).div_ceil(up);
            let k_hi = (t / up).min(x.len() - 1);
            let mut acc = 0.0f32;
            let mut k = k_lo;
            while k <= k_hi {
                acc += x[k] * h[t - k * up];
                k += 1;
            }
            *o = acc;
        }
    });
    y
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// What the game does for `pitch`: read the sample `rate` times faster (linear
/// interpolation, like OpenAL). Frequencies x rate, duration / rate.
pub fn play_rate(x: &[f32], rate: f64) -> Vec<f32> {
    if rate == 1.0 || x.is_empty() {
        return x.to_vec();
    }
    let n = ((x.len() - 1) as f64 / rate) as usize + 1;
    let last = x.len() - 1;
    (0..n)
        .map(|i| {
            let t = i as f64 * rate;
            let i0 = (t.floor() as usize).min(last);
            let i1 = (i0 + 1).min(last);
            let f = (t - i0 as f64) as f32;
            x[i0] + (x[i1] - x[i0]) * f
        })
        .collect()
}

// --------------------------------------------------------------- filterbank

/// Triangular bands spaced `semis` semitones apart (a cheap constant-Q
/// transform). Where that is narrower than the FFT resolution the spacing
/// falls back to one FFT bin, so no band is empty or duplicated.
pub struct Filterbank {
    /// (first FFT bin, weights) per band.
    pub bands: Vec<(usize, Vec<f32>)>,
    pub centers: Vec<f64>,
}

impl Filterbank {
    fn new(n_fft: usize, fmin: f64, semis: f64) -> Self {
        let df = SR as f64 / n_fft as f64;
        let step = 2f64.powf(semis / 12.0);
        let mut centers = vec![fmin];
        while *centers.last().unwrap() < FMAX {
            let c = *centers.last().unwrap();
            centers.push((c * step).max(c + df));
        }
        let mut hz = vec![centers[0] - df];
        hz.extend(&centers);
        hz.push(centers.last().unwrap() * step);
        let n_bins = n_fft / 2 + 1;
        let tilt = tilt();
        let mut bands = Vec::with_capacity(centers.len());
        for i in 0..centers.len() {
            let (lo, c, hi) = (hz[i], hz[i + 1], hz[i + 2]);
            let w: Vec<f64> = (0..n_bins)
                .map(|b| {
                    let f = b as f64 * df;
                    ((f - lo) / (c - lo)).min((hi - f) / (hi - c)).max(0.0)
                })
                .collect();
            let first = w.iter().position(|&v| v > 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&v| v > 0.0).unwrap_or(0);
            let sum: f64 = w.iter().sum();
            let gain = (centers[i] / TILT_PIVOT).powf(tilt) / sum; // band = mean magnitude, tilted
            bands.push((
                first,
                w[first..=last].iter().map(|v| (v * gain) as f32).collect(),
            ));
        }
        Filterbank { bands, centers }
    }

    /// The main (long-window) filterbank.
    pub fn get() -> &'static Filterbank {
        static FB: OnceLock<Filterbank> = OnceLock::new();
        FB.get_or_init(|| Filterbank::new(N_FFT, FMIN, 1.0 / BANDS_PER_SEMITONE as f64))
    }

    /// The coarse filterbank of the short window.
    pub fn short() -> &'static Filterbank {
        static FB: OnceLock<Filterbank> = OnceLock::new();
        FB.get_or_init(|| Filterbank::new(SHORT_FFT, SHORT_FMIN, SHORT_SEMIS))
    }
}

/// Short window (~43 ms) that sees attacks the long one smears over 3 ticks.
pub const SHORT_FFT: usize = 2048;
/// Short frames per tick, appended to each row of the spectrogram.
pub const SUB: usize = 2;
pub const SHORT_FMIN: f64 = 300.0;
/// Semitones per short band: the short window cannot resolve pitch anyway.
pub const SHORT_SEMIS: f64 = 2.0;

/// Scale of the short-window part of each row (0 leaves it out); its share
/// of the matching error grows as its 4th power. Measured on the samples: 2
/// sharpens attacks (+0.3 to +0.4 dB of short-window SNR) at no cost to the
/// long-window match; 3 sharpens them more but blurs the pitch. Override with
/// `MCAUDIO_SHORT`.
pub fn short_gain() -> f64 {
    static G: OnceLock<f64> = OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("MCAUDIO_SHORT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2.0)
    })
}

/// Bands of the long-window part of a row.
pub fn n_long() -> usize {
    Filterbank::get().bands.len()
}

/// Bands of one short frame.
pub fn n_short() -> usize {
    if short_gain() > 0.0 {
        Filterbank::short().bands.len()
    } else {
        0
    }
}

/// Floats per spectrogram row: the long bands, then SUB short frames.
pub fn n_bands() -> usize {
    n_long() + SUB * n_short()
}

type Plan = (Arc<dyn RealToComplex<f32>>, Vec<f32>);

fn make_plan(n: usize) -> Plan {
    let plan = RealFftPlanner::<f32>::new().plan_fft_forward(n);
    // numpy's np.hanning: symmetric Hann window
    let win = (0..n)
        .map(|k| {
            (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64).cos()) as f32
        })
        .collect();
    (plan, win)
}

fn fft() -> &'static Plan {
    static F: OnceLock<Plan> = OnceLock::new();
    F.get_or_init(|| make_plan(N_FFT))
}

fn short_fft() -> &'static Plan {
    static F: OnceLock<Plan> = OnceLock::new();
    F.get_or_init(|| make_plan(SHORT_FFT))
}

/// Default frame count for a padded signal of `len` samples.
pub fn default_frames(len: usize) -> usize {
    let a = len as i64 - N_FFT as i64;
    let ceil = -((-a).div_euclid(HOP as i64));
    (ceil + 1).max(1) as usize
}

/// Filterbank magnitudes of the windows starting at `start(i, k)` for k in
/// 0..per_row, written into the rows (`width` floats) of `out` from column `col`.
fn bank_into(
    x: &[f32],
    out: &mut [f32],
    (width, col): (usize, usize),
    (plan, fb): (&Plan, &Filterbank),
    per_row: usize,
    start: impl Fn(usize, usize) -> isize + Sync,
    gain: f32,
) {
    let (plan, win) = plan;
    let n = win.len();
    let nb = fb.bands.len();
    out.par_chunks_mut(width).enumerate().for_each_init(
        || {
            (
                plan.make_input_vec(),
                plan.make_output_vec(),
                plan.make_scratch_vec(),
                vec![0.0f32; n / 2 + 1],
            )
        },
        |(inp, spc, scratch, mag), (i, row)| {
            for k in 0..per_row {
                let s = start(i, k);
                for (j, v) in inp.iter_mut().enumerate() {
                    let p = s + j as isize;
                    let xv = if p < 0 {
                        0.0
                    } else {
                        x.get(p as usize).copied().unwrap_or(0.0)
                    };
                    *v = xv * win[j];
                }
                plan.process_with_scratch(inp, spc, scratch).expect("fft");
                for (m, c) in mag.iter_mut().zip(spc.iter()) {
                    *m = c.norm();
                }
                let o = &mut row[col + k * nb..col + (k + 1) * nb];
                for (o, (first, w)) in o.iter_mut().zip(&fb.bands) {
                    *o = gain * crate::linalg::dot(&mag[*first..first + w.len()], w);
                }
            }
        },
    );
}

/// Long-window part only (frames x n_long), see `spec`.
pub fn long_spec(x: &[f32], n_frames: Option<usize>) -> Vec<f32> {
    let n_frames = n_frames.unwrap_or_else(|| default_frames(x.len()));
    let nb = n_long();
    let mut out = vec![0.0f32; n_frames * nb];
    bank_into(
        x,
        &mut out,
        (nb, 0),
        (fft(), Filterbank::get()),
        1,
        |i, _| (i * HOP) as isize,
        1.0,
    );
    out
}

/// Short-window part only (frames x SUB*short bands), unweighted, see `spec`.
pub fn short_spec(x: &[f32], n_frames: Option<usize>) -> Vec<f32> {
    let n_frames = n_frames.unwrap_or_else(|| default_frames(x.len()));
    let nb = SUB * Filterbank::short().bands.len();
    let mut out = vec![0.0f32; n_frames * nb];
    bank_into(
        x,
        &mut out,
        (nb, 0),
        (short_fft(), Filterbank::short()),
        SUB,
        short_start,
        1.0,
    );
    out
}

/// Short frames sit around the centre of the long frame of their row.
fn short_start(i: usize, k: usize) -> isize {
    let centre = (i * HOP + N_FFT / 2) as isize;
    let offset = ((2 * k + 1) * HOP / (2 * SUB)) as isize - (HOP / 2) as isize;
    centre + offset - (SHORT_FFT / 2) as isize
}

/// Magnitude spectrogram, row-major (frames x n_bands), of a signal *already
/// padded* with PAD leading zeros. Row i: the long-window bands of samples
/// [i*HOP, i*HOP + N_FFT), then SUB short frames around its centre.
pub fn spec(x: &[f32], n_frames: Option<usize>) -> Vec<f32> {
    let n_frames = n_frames.unwrap_or_else(|| default_frames(x.len()));
    let (nl, width) = (n_long(), n_bands());
    let mut out = vec![0.0f32; n_frames * width];
    bank_into(
        x,
        &mut out,
        (width, 0),
        (fft(), Filterbank::get()),
        1,
        |i, _| (i * HOP) as isize,
        1.0,
    );
    if n_short() > 0 {
        let g = short_gain() as f32;
        bank_into(
            x,
            &mut out,
            (width, nl),
            (short_fft(), Filterbank::short()),
            SUB,
            short_start,
            g,
        );
    }
    out
}

/// Tuning of a recording against A = 440 Hz, in cents in [-50, 50): the
/// magnitude-weighted circular mean of where its spectral peaks (80 Hz to
/// 4 kHz) fall between two equal-tempered semitones. None if it has too few.
pub fn tuning_cents(x: &[f32]) -> Option<f64> {
    let (plan, win) = fft();
    let n_frames = x.len().saturating_sub(N_FFT) / (2 * HOP) + 1;
    let bin = SR as f64 / N_FFT as f64;
    let (lo, hi) = ((80.0 / bin) as usize, (4000.0 / bin) as usize);
    let (re, im, total) = (0..n_frames)
        .into_par_iter()
        .map_init(
            || {
                (
                    plan.make_input_vec(),
                    plan.make_output_vec(),
                    plan.make_scratch_vec(),
                )
            },
            |(inp, spc, scratch), i| {
                let s = i * 2 * HOP;
                for (j, v) in inp.iter_mut().enumerate() {
                    *v = x.get(s + j).copied().unwrap_or(0.0) * win[j];
                }
                plan.process_with_scratch(inp, spc, scratch).expect("fft");
                let mag: Vec<f64> = spc.iter().map(|c| c.norm() as f64).collect();
                let floor = 0.05 * mag[lo..hi].iter().cloned().fold(0.0, f64::max);
                let mut acc = (0.0f64, 0.0f64, 0.0f64);
                for k in lo.max(1)..hi {
                    let (a, b, c) = (mag[k - 1], mag[k], mag[k + 1]);
                    if b <= floor || b <= a || b < c {
                        continue;
                    }
                    // parabolic peak on the log magnitude
                    let (la, lb, lc) = (a.max(1e-12).ln(), b.ln(), c.max(1e-12).ln());
                    let d = 0.5 * (la - lc) / (la - 2.0 * lb + lc);
                    let f = (k as f64 + d.clamp(-0.5, 0.5)) * bin;
                    let phase = 2.0 * std::f64::consts::PI * 12.0 * (f / 440.0).log2();
                    acc.0 += b * phase.cos();
                    acc.1 += b * phase.sin();
                    acc.2 += b;
                }
                acc
            },
        )
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    // a weak resultant means the peaks do not agree on a tuning
    if total <= 0.0 || (re * re + im * im).sqrt() < 0.05 * total {
        return None;
    }
    let cents = im.atan2(re) / (2.0 * std::f64::consts::PI) * 100.0;
    Some(if cents >= 50.0 { cents - 100.0 } else { cents })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filterbank_shape() {
        assert_eq!(n_long(), 237);
        assert_eq!(PAD_FRAMES, 3);
    }

    #[test]
    fn resample_keeps_a_sine() {
        let x: Vec<f32> = (0..44_100)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin())
            .collect();
        let y = resample(&x, 44_100, SR);
        assert_eq!(y.len(), SR);
        for (i, v) in y.iter().enumerate().skip(1000).take(1000) {
            let want = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SR as f32).sin();
            assert!((v - want).abs() < 1e-2, "{i}: {v} vs {want}");
        }
    }

    #[test]
    fn tuning_of_a_detuned_chord() {
        for cents in [-30.0f64, 0.0, 17.0] {
            let x: Vec<f32> = (0..SR * 2)
                .map(|i| {
                    let t = i as f64 / SR as f64;
                    [220.0, 277.18, 329.63, 440.0]
                        .iter()
                        .map(|f| {
                            (2.0 * std::f64::consts::PI * f * 2f64.powf(cents / 1200.0) * t).sin()
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            let got = tuning_cents(&x).unwrap();
            assert!((got - cents).abs() < 3.0, "{cents}: {got}");
        }
    }

    #[test]
    fn play_rate_length() {
        let x = vec![1.0f32; 1000];
        assert_eq!(play_rate(&x, 2.0).len(), 500);
        assert_eq!(play_rate(&x, 0.5).len(), 1999);
    }
}
