//! One conversion, end to end: audio in, data pack + preview out.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::json;

use crate::assets::Assets;
use crate::datapack;
use crate::dictionary::Dictionary;
use crate::dsp;
use crate::engine::{Quality, Transcription, transcribe};
use crate::render::{self, Comparison};

pub struct Options<'a> {
    pub song: &'a str,
    pub out_dir: &'a Path,
    pub quality: Quality,
    pub level: f64,
    pub preview: bool,
    pub source_name: &'a str,
    /// Data pack format of the target game (see `Assets::data_pack_format`).
    pub pack_format: (u32, u32),
}

pub struct Files {
    pub datapack: PathBuf,
    pub events: PathBuf,
    pub preview: Option<PathBuf>,
    pub original: Option<PathBuf>,
    pub compare: Option<PathBuf>,
}

pub struct Conversion {
    pub song: String,
    pub quality: Quality,
    pub result: Transcription,
    pub seconds_in: f64,
    pub snr_db: Option<f64>,
    pub log_spec_corr: Option<f64>,
    pub top_sounds: Vec<(String, usize)>,
    pub files: Files,
}

/// Run the engine (with `progress(fraction, n_sounds)`), then write everything.
/// `writing()` is called once the engine is done and the files are being written.
pub fn convert(
    signal: &[f32],
    dic: &Dictionary,
    assets: &Assets,
    opts: &Options,
    progress: &(dyn Fn(f64, usize) + Sync),
    writing: &dyn Fn(),
) -> Result<Conversion> {
    let q = opts.quality;
    let song = datapack::slugify(opts.song);
    fs::create_dir_all(opts.out_dir)?;
    let res = transcribe(signal, dic, &q, opts.level, progress);
    writing();

    let description = format!("{song} in Minecraft sounds (mcaudio q{})", q.value);
    let datapack = datapack::build(
        &res.notes,
        dic,
        &song,
        opts.out_dir,
        opts.pack_format,
        &description,
    )?;

    let events: Vec<_> = res
        .notes
        .iter()
        .map(|n| {
            let (ev, vol, pitch) = datapack::playsound_args(n, dic);
            json!({"tick": n.tick, "sound": ev, "volume": round4(vol),
                   "pitch": round4(pitch), "gain": round4(n.gain as f64)})
        })
        .collect();
    let events_path = opts.out_dir.join("events.json");
    fs::write(
        &events_path,
        serde_json::to_string_pretty(&json!({
            "input": opts.source_name, "version": assets.version, "quality": q.value,
            "ticks": res.n_ticks, "events": events,
        }))?,
    )?;

    let mut files = Files {
        datapack,
        events: events_path,
        preview: None,
        original: None,
        compare: None,
    };
    let (mut snr, mut corr) = (None, None);
    if opts.preview {
        let mix = render::render(&res.notes, dic, assets, res.n_ticks)?;
        let reference: Vec<f32> = signal.iter().map(|v| v * res.scale as f32).collect();
        let cmp = Comparison::new(&reference, &mix);
        snr = Some(cmp.snr_db());
        corr = Some(cmp.log_spec_corr());
        let peak = mix
            .iter()
            .chain(&reference)
            .fold(1e-9f32, |m, v| m.max(v.abs()));
        let (p, o, c) = (
            opts.out_dir.join("preview.wav"),
            opts.out_dir.join("original.wav"),
            opts.out_dir.join("compare.png"),
        );
        render::write_wav(&p, &mix, peak)?;
        render::write_wav(&o, &reference, peak)?;
        cmp.write_png(&c)?;
        files.preview = Some(p);
        files.original = Some(o);
        files.compare = Some(c);
    }

    // most used sounds, ties in order of first use
    let mut counts: Vec<(String, usize)> = Vec::new();
    for n in &res.notes {
        let name = dic.sound(n.atom).event.trim_start_matches("minecraft:");
        match counts.iter_mut().find(|(s, _)| s == name) {
            Some((_, c)) => *c += 1,
            None => counts.push((name.to_string(), 1)),
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1)); // stable: ties keep first-use order
    counts.truncate(8);

    Ok(Conversion {
        song,
        quality: q,
        seconds_in: signal.len() as f64 / dsp::SR as f64,
        result: res,
        snr_db: snr,
        log_spec_corr: corr,
        top_sounds: counts,
        files,
    })
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}
