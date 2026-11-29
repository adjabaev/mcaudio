//! End-to-end checks of the engine on signals made of known Minecraft sounds.
//!
//! Needs the Minecraft 26.3 assets (local launcher install, or downloaded once).
//! Run: cargo test --release

use std::io::Read;
use std::sync::OnceLock;

use mcaudio::assets::Assets;
use mcaudio::datapack;
use mcaudio::dictionary::Dictionary;
use mcaudio::dsp;
use mcaudio::engine::{Note, Quality, transcribe};
use mcaudio::pipeline::{self, Options};

/// (event, semitones, tick, gain)
const PARTS: [(&str, i32, usize, f32); 4] = [
    ("minecraft:block.note_block.harp", 4, 3, 0.5),
    ("minecraft:block.note_block.harp", 7, 3, 0.3),
    ("minecraft:block.note_block.bell", -5, 20, 0.8),
    ("minecraft:block.anvil.land", 0, 30, 0.6),
];

fn assets() -> &'static Assets {
    static A: OnceLock<Assets> = OnceLock::new();
    A.get_or_init(|| Assets::new("26.3", None).expect("Minecraft 26.3 assets"))
}

fn dictionary(steps: usize) -> Dictionary {
    let a = assets();
    match Dictionary::load(a, steps, 0).unwrap() {
        Some(d) => d,
        None => Dictionary::build(a, steps, 0, &|_, _| {}).unwrap(),
    }
}

fn mix(dic: &Dictionary, ticks: usize) -> Vec<f32> {
    let mut sig = vec![0f32; dsp::TICK * ticks];
    for (event, semis, tick, gain) in PARTS {
        let entry = dic.sounds.iter().find(|s| s.event == event).unwrap();
        let x = dsp::load_ogg(&assets().sound_path(entry).unwrap()).unwrap();
        let y = dsp::play_rate(&x, 2f64.powf(semis as f64 / 12.0));
        let s = tick * dsp::TICK;
        for (o, v) in sig[s..].iter_mut().zip(&y) {
            *o += gain * v;
        }
    }
    sig
}

fn semitones(dic: &Dictionary, atom: usize) -> f64 {
    (12.0 * dic.rates[atom].log2() * 100.0).round() / 100.0
}

#[test]
fn recovers_known_sounds() {
    for q in [30.0, 60.0, 100.0] {
        let quality = Quality::from_slider(q);
        let dic = dictionary(quality.steps_per_semitone);
        let res = transcribe(&mix(&dic, 60), &dic, &quality, 1.0, &|_, _| {});
        // two harps started together interfere a little (the engine models
        // power, as for unrelated sounds): ignore inaudible fill-ins (< -26 dB)
        let mut found: Vec<(usize, String, f64, f32)> = res
            .notes
            .iter()
            .filter(|n| n.gain >= 0.05)
            .map(|n| {
                (
                    n.tick,
                    dic.sound(n.atom).event.clone(),
                    semitones(&dic, n.atom),
                    n.gain,
                )
            })
            .collect();
        found.sort_by(|a, b| (a.0, &a.1, a.2).partial_cmp(&(b.0, &b.1, b.2)).unwrap());
        let mut expected: Vec<(usize, String, f64)> = PARTS
            .iter()
            .map(|&(e, s, t, _)| (t, e.to_string(), s as f64))
            .collect();
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let got: Vec<_> = found.iter().map(|f| (f.0, f.1.clone(), f.2)).collect();
        assert_eq!(got, expected, "q{q}: {found:?}");
        assert!(res.explained > 0.99, "q{q}: explained {}", res.explained);
        // gains keep the original ratios (the absolute scale is the auto level)
        let gain = |t: usize, s: f64| found.iter().find(|f| f.0 == t && f.2 == s).unwrap().3;
        let ratio = gain(3, 7.0) / gain(3, 4.0);
        assert!((ratio - 0.6).abs() < 0.05, "q{q}: ratio {ratio}");
    }
}

#[test]
fn datapack_contents() {
    let quality = Quality::from_slider(40.0);
    let dic = dictionary(quality.steps_per_semitone);
    let out = std::env::temp_dir().join(format!("mcaudio-test-{}", std::process::id()));
    let opts = Options {
        song: "Test Song!",
        out_dir: &out,
        quality,
        level: 1.0,
        preview: false,
        source_name: "test.wav",
        pack_format: (121, 0),
    };
    let c = pipeline::convert(&mix(&dic, 60), &dic, assets(), &opts, &|_, _| {}, &|| {}).unwrap();
    assert_eq!(c.song, "test_song");
    assert!(c.files.events.is_file());
    assert!(c.files.preview.is_none());

    let mut z = zip::ZipArchive::new(std::fs::File::open(&c.files.datapack).unwrap()).unwrap();
    let mut read = |name: &str| {
        let mut s = String::new();
        z.by_name(name)
            .unwrap_or_else(|_| panic!("{name} missing"))
            .read_to_string(&mut s)
            .unwrap();
        s
    };
    let meta: serde_json::Value = serde_json::from_str(&read("pack.mcmeta")).unwrap();
    assert!(meta["pack"]["min_format"][0].as_u64().unwrap() >= 61);
    let base = "data/mcaudio/function/test_song/";
    for f in ["play", "stop", "step"] {
        read(&format!("{base}{f}.mcfunction"));
    }
    assert!(read(&format!("{base}frame.mcfunction")).starts_with("$execute "));
    let tick3 = read(&format!("{base}t/3.mcfunction"));
    let lines: Vec<&str> = tick3.lines().collect();
    assert_eq!(lines.len(), 2, "{tick3}");
    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[..2], ["playsound", "minecraft:block.note_block.harp"]);
        let vol: f64 = parts[7].parse().unwrap();
        let pitch: f64 = parts[8].parse().unwrap();
        assert!(vol > 0.0 && vol <= 1.0, "{line}");
        assert!((0.5..=2.0).contains(&pitch), "{line}");
    }
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn playsound_args_undo_sounds_json_multipliers() {
    let dic = dictionary(1);
    for i in (0..dic.len()).step_by(97) {
        let entry = dic.sound(i);
        let (_, vol, pitch) = datapack::playsound_args(
            &Note {
                tick: 0,
                atom: i,
                gain: 0.5,
            },
            &dic,
        );
        assert!((vol * entry.volume - 0.5).abs() < 1e-6);
        assert!((pitch * entry.pitch - dic.rates[i]).abs() < 1e-6);
        assert!(pitch > 0.0 && pitch <= 2.0);
    }
}

#[test]
fn excluded_sounds_are_never_placed() {
    let quality = Quality::from_slider(60.0);
    let mut dic = dictionary(quality.steps_per_semitone);
    let left_out = dic.exclude(&["BELL".to_string(), " ".to_string()]);
    assert!(
        left_out.contains(&"block.note_block.bell".to_string()),
        "{left_out:?}"
    );
    assert!(left_out.iter().all(|e| e.contains("bell")), "{left_out:?}");
    let res = transcribe(&mix(&dic, 60), &dic, &quality, 1.0, &|_, _| {});
    assert!(!res.notes.is_empty());
    for n in &res.notes {
        assert!(!dic.sound(n.atom).event.contains("bell"), "{n:?}");
    }
    // the harps and the anvil are still found
    for (event, _, tick, _) in PARTS.iter().filter(|p| !p.0.contains("bell")) {
        assert!(
            res.notes
                .iter()
                .any(|n| n.tick == *tick && dic.sound(n.atom).event == *event),
            "{event} at {tick} missing"
        );
    }
}
