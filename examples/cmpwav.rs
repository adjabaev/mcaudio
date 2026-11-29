//! Scores of a rendered preview against the original, from two wav files.
//! cargo run --release --example cmpwav -- original.wav preview.wav
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = mcaudio::dsp::load_any(std::path::Path::new(&a[0]))?;
    let p = mcaudio::dsp::load_any(std::path::Path::new(&a[1]))?;
    let c = mcaudio::render::Comparison::new(&r, &p);
    let snr = c.snr_db();
    println!(
        "explained {:.4}  corr {:.4}  snr {:.2} dB  short snr {:.2} dB",
        1.0 - 10f64.powf(-snr / 10.0),
        c.log_spec_corr(),
        snr,
        c.short_snr_db()
    );
    Ok(())
}
