//! How close the rendered preview is to the input, one JSON line per quality.
//! cargo run --release --example measure -- <file> [quality...]
//! NO_RANDOM=1 leaves out the random-variant sounds (for comparisons).

use std::path::Path;

use mcaudio::assets::Assets;
use mcaudio::dictionary::Dictionary;
use mcaudio::engine::{Quality, transcribe};
use mcaudio::render::{Comparison, render};

fn main() -> anyhow::Result<()> {
    let assets = Assets::new("26.3", None)?;
    let mut args = std::env::args().skip(1);
    let file = args.next().expect("usage: measure <file> [quality...]");
    let mut qs: Vec<f64> = args.map(|a| a.parse().unwrap()).collect();
    if qs.is_empty() {
        qs = vec![30.0, 60.0, 100.0];
    }
    let sig = mcaudio::dsp::load_any(Path::new(&file))?;
    for q in qs {
        let qq = Quality::from_slider(q);
        let t = std::time::Instant::now();
        // TUNING=<cents> forces the grid shift, otherwise it is detected
        let tuning = match std::env::var("TUNING") {
            Ok(c) => c.parse()?,
            Err(_) => mcaudio::dsp::tuning_cents(&sig).map_or(0, |c| {
                mcaudio::dictionary::auto_offset(c, qq.steps_per_semitone)
            }),
        };
        let mut dic = match Dictionary::load(&assets, qq.steps_per_semitone, tuning)? {
            Some(d) => d,
            None => Dictionary::build(&assets, qq.steps_per_semitone, tuning, &|_, _| {})?,
        };
        let load = t.elapsed().as_secs_f64();
        if std::env::var_os("NO_RANDOM").is_some() {
            dic.excluded = (0..dic.len())
                .map(|i| dic.second_moment(i).is_some())
                .collect();
        }
        let n_random = (0..dic.len())
            .filter(|&i| dic.second_moment(i).is_some())
            .count();
        let res = transcribe(&sig, &dic, &qq, 1.0, &|_, _| {});
        let mix = render(&res.notes, &dic, &assets, res.n_ticks)?;
        let reference: Vec<f32> = sig.iter().map(|v| v * res.scale as f32).collect();
        let c = Comparison::new(&reference, &mix);
        let snr = c.snr_db();
        let placed_random = res
            .notes
            .iter()
            .filter(|n| dic.second_moment(n.atom).is_some())
            .count();
        println!(
            r#"{{"file": "{}", "q": {q}, "tuning": {tuning}, "atoms": {}, "random_atoms": {n_random}, "sounds": {}, "random_sounds": {placed_random}, "engine_explained": {:.4}, "explained": {:.4}, "corr": {:.4}, "snr_db": {:.2}, "short_snr_db": {:.2}, "seconds": {:.2}, "load": {load:.1}}}"#,
            Path::new(&file).file_name().unwrap().to_string_lossy(),
            dic.len(),
            res.notes.len(),
            res.explained,
            1.0 - 10f64.powf(-snr / 10.0),
            c.log_spec_corr(),
            snr,
            c.short_snr_db(),
            res.seconds,
        );
    }
    Ok(())
}
