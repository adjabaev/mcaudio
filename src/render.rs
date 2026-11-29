//! Offline preview: mix the chosen sounds exactly as the game would play them.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use anyhow::Result;

use crate::assets::Assets;
use crate::dictionary::Dictionary;
use crate::dsp;
use crate::engine::Note;

/// What the game plays for a note: (variant, heard rate, amplitude). A random
/// event draws one of its files (weighted) on every /playsound; the preview
/// draws one too, deterministically from the note, so reruns sound the same.
pub fn heard(note: &Note, dic: &Dictionary) -> (usize, f64, f32) {
    let s = dic.sound(note.atom);
    if !s.is_random() {
        return (0, dic.rates[note.atom], note.gain);
    }
    let total: f64 = s.variants.iter().map(|v| v.weight).sum();
    let mut x = (note.tick as u64) << 32 ^ note.atom as u64;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    let mut pick = (x >> 11) as f64 / (1u64 << 53) as f64 * total;
    let mut k = s.variants.len() - 1;
    for (j, v) in s.variants.iter().enumerate() {
        if pick < v.weight {
            k = j;
            break;
        }
        pick -= v.weight;
    }
    let v = &s.variants[k];
    let cmd = dic.rates[note.atom] / s.pitch;
    let rate = (cmd * v.pitch).clamp(0.5, 2.0);
    let amp = (note.gain as f64 * v.volume / s.volume).min(1.0) as f32;
    (k, rate, amp)
}

pub fn render(
    notes: &[Note],
    dic: &Dictionary,
    assets: &Assets,
    n_ticks: usize,
) -> Result<Vec<f32>> {
    let mut raw: HashMap<(u32, usize), Vec<f32>> = HashMap::new();
    let mut pitched: HashMap<(u32, usize, u64), Vec<f32>> = HashMap::new();
    let mut end = n_ticks * dsp::TICK;
    let plays: Vec<_> = notes.iter().map(|n| heard(n, dic)).collect();
    for (n, &(k, rate, _)) in notes.iter().zip(&plays) {
        let s = dic.sound_idx[n.atom];
        let key = (s, k, rate.to_bits());
        if let Entry::Vacant(e) = pitched.entry(key) {
            if let Entry::Vacant(e) = raw.entry((s, k)) {
                let path = assets.variant_path(&dic.sounds[s as usize].variants[k])?;
                e.insert(dsp::load_ogg(&path)?);
            }
            e.insert(dsp::play_rate(&raw[&(s, k)], rate));
        }
        end = end.max(n.tick * dsp::TICK + pitched[&key].len());
    }
    let mut out = vec![0.0f32; end];
    for (n, &(k, rate, amp)) in notes.iter().zip(&plays) {
        let y = &pitched[&(dic.sound_idx[n.atom], k, rate.to_bits())];
        let start = n.tick * dsp::TICK;
        for (o, v) in out[start..start + y.len()].iter_mut().zip(y) {
            *o += amp * v;
        }
    }
    Ok(out)
}

/// Spectrograms of the reference and of the approximation: the engine's
/// long-window bands (frames x bands each), and its short frames, which show
/// how sharp and well placed the attacks are.
pub struct Comparison {
    pub reference: Vec<f32>,
    pub approx: Vec<f32>,
    pub frames: usize,
    pub bands: usize,
    pub short_reference: Vec<f32>,
    pub short_approx: Vec<f32>,
}

impl Comparison {
    pub fn new(reference: &[f32], approx: &[f32]) -> Self {
        let n = reference.len().max(approx.len());
        let pad = |x: &[f32]| {
            let mut v = vec![0.0f32; dsp::PAD + n];
            v[dsp::PAD..dsp::PAD + x.len()].copy_from_slice(x);
            v
        };
        let a = pad(reference);
        let frames = dsp::default_frames(a.len());
        let b = pad(approx);
        Comparison {
            reference: dsp::long_spec(&a, Some(frames)),
            approx: dsp::long_spec(&b, Some(frames)),
            frames,
            bands: dsp::n_long(),
            short_reference: dsp::short_spec(&a, Some(frames)),
            short_approx: dsp::short_spec(&b, Some(frames)),
        }
    }

    /// Spectral SNR in dB.
    pub fn snr_db(&self) -> f64 {
        snr(&self.reference, &self.approx)
    }

    /// Spectral SNR of the short-window frames, in dB: attacks and rhythm.
    pub fn short_snr_db(&self) -> f64 {
        snr(&self.short_reference, &self.short_approx)
    }

    /// Correlation of the log spectra over the non-silent frames.
    pub fn log_spec_corr(&self) -> f64 {
        let b = self.bands;
        let sums: Vec<f64> = self
            .reference
            .chunks_exact(b)
            .map(|f| f.iter().map(|&v| v as f64).sum())
            .collect();
        let max = sums.iter().cloned().fold(0.0, f64::max);
        let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (f, &s) in sums.iter().enumerate() {
            if s <= 1e-3 * max {
                continue;
            }
            for j in 0..b {
                let x = (self.reference[f * b + j] as f64 + 1e-4).log10();
                let y = (self.approx[f * b + j] as f64 + 1e-4).log10();
                n += 1.0;
                sa += x;
                sb += y;
                saa += x * x;
                sbb += y * y;
                sab += x * y;
            }
        }
        if n < 2.0 {
            return 0.0;
        }
        let cov = sab - sa * sb / n;
        let va = saa - sa * sa / n;
        let vb = sbb - sb * sb / n;
        if va <= 0.0 || vb <= 0.0 {
            0.0
        } else {
            cov / (va * vb).sqrt()
        }
    }

    /// Original on top, Minecraft below, log magnitude, low frequencies at the bottom.
    pub fn write_png(&self, path: &Path) -> Result<()> {
        const WIDTH: usize = 1200;
        const ROW_PX: usize = 2;
        const GAP: usize = 6;
        let b = self.bands;
        let panel = b * ROW_PX;
        let height = 2 * panel + GAP;
        let lmax = self
            .reference
            .iter()
            .chain(&self.approx)
            .cloned()
            .fold(0.0f32, f32::max)
            .max(1e-9)
            .log10();
        let lmin = lmax - 4.0;
        let mut img = vec![0u8; WIDTH * height * 3];
        for (p, s) in [&self.reference, &self.approx].into_iter().enumerate() {
            let y0 = p * (panel + GAP);
            for x in 0..WIDTH {
                let f = (x * self.frames / WIDTH).min(self.frames.saturating_sub(1));
                for band in 0..b {
                    let v = s[f * b + band].max(1e-9).log10();
                    let c = magma(((v - lmin) / (lmax - lmin)).clamp(0.0, 1.0));
                    for dy in 0..ROW_PX {
                        let y = y0 + (b - 1 - band) * ROW_PX + dy;
                        img[(y * WIDTH + x) * 3..(y * WIDTH + x) * 3 + 3].copy_from_slice(&c);
                    }
                }
            }
        }
        let mut enc = png::Encoder::new(
            BufWriter::new(File::create(path)?),
            WIDTH as u32,
            height as u32,
        );
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(&img)?;
        Ok(())
    }
}

/// Matplotlib's "magma", sampled at 9 points.
fn magma(t: f32) -> [u8; 3] {
    const C: [[f32; 3]; 9] = [
        [0.0, 0.0, 4.0],
        [28.0, 16.0, 68.0],
        [79.0, 18.0, 123.0],
        [129.0, 37.0, 129.0],
        [181.0, 54.0, 122.0],
        [229.0, 80.0, 100.0],
        [251.0, 135.0, 97.0],
        [254.0, 194.0, 135.0],
        [252.0, 253.0, 191.0],
    ];
    let x = t * 8.0;
    let i = (x.floor() as usize).min(7);
    let f = x - i as f32;
    let mut out = [0u8; 3];
    for k in 0..3 {
        out[k] = (C[i][k] + (C[i + 1][k] - C[i][k]) * f).round() as u8;
    }
    out
}

/// 16-bit WAV at SR, normalised so that `peak` maps to -1 dBFS.
fn snr(reference: &[f32], approx: &[f32]) -> f64 {
    let (mut err, mut refe) = (0.0f64, 0.0f64);
    for (a, b) in reference.iter().zip(approx) {
        err += ((a - b) as f64).powi(2);
        refe += (*a as f64).powi(2);
    }
    10.0 * (refe / err.max(1e-12)).log10()
}

pub fn write_wav(path: &Path, x: &[f32], peak: f32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: dsp::SR as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    let k = 0.89 / peak.max(1e-9);
    for &v in x {
        w.write_sample(((v * k).clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
    }
    w.finalize()?;
    Ok(())
}
