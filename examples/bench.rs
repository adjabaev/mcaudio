//! Engine numbers on the samples, one JSON line per (file, quality).
//! cargo run --release --example bench -- samples/song.wav [more files...]

use std::path::Path;

use mcaudio::assets::Assets;
use mcaudio::dictionary::Dictionary;
use mcaudio::engine::{Quality, transcribe};
use mcaudio::render::{Comparison, render};

fn main() -> anyhow::Result<()> {
    let assets = Assets::new("26.3", None)?;
    let files: Vec<String> = std::env::args().skip(1).collect();
    for steps in [1, 2, 4] {
        let t = std::time::Instant::now();
        let dic = match Dictionary::load(&assets, steps, 0)? {
            Some(d) => d,
            None => Dictionary::build(&assets, steps, 0, &|_, _| {})?,
        };
        eprintln!(
            "dictionary {steps}st: {} atoms in {:.1} s",
            dic.len(),
            t.elapsed().as_secs_f64()
        );
        for f in &files {
            let sig = mcaudio::dsp::load_any(Path::new(f))?;
            for q in [30.0, 60.0, 100.0] {
                let qq = Quality::from_slider(q);
                if qq.steps_per_semitone != steps {
                    continue;
                }
                let res = transcribe(&sig, &dic, &qq, 1.0, &|_, _| {});
                let mut line = format!(
                    r#"{{"file": "{}", "q": {q}, "sounds": {}, "explained": {:.4}, "scale": {:.6}, "seconds": {:.2}, "atoms": {}"#,
                    Path::new(f).file_name().unwrap().to_string_lossy(),
                    res.notes.len(),
                    res.explained,
                    res.scale,
                    res.seconds,
                    dic.len()
                );
                if sig.len() < 30 * mcaudio::dsp::SR {
                    let mix = render(&res.notes, &dic, &assets, res.n_ticks)?;
                    let reference: Vec<f32> = sig.iter().map(|v| v * res.scale as f32).collect();
                    let c = Comparison::new(&reference, &mix);
                    line += &format!(
                        r#", "corr": {:.4}, "snr_db": {:.2}"#,
                        c.log_spec_corr(),
                        c.snr_db()
                    );
                }
                println!("{line}}}");
            }
        }
    }
    Ok(())
}
