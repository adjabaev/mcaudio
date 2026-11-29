//! Write the result as a vanilla data pack.
//!
//! Playback: `step` runs once per tick (self-scheduled), reads a tick counter
//! and calls the frame function for that tick through a macro, for every
//! player, at the player's eyes (distance 0 = no attenuation).
//!
//! ```text
//! /function mcaudio:<song>/play
//! /function mcaudio:<song>/stop
//! ```

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use serde_json::json;
use zip::write::SimpleFileOptions;

use crate::dictionary::Dictionary;
use crate::engine::Note;

pub const NS: &str = "mcaudio";

/// Lowercase, `[a-z0-9_]` only, never empty: a valid function path segment.
pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut sep = false;
    for c in name.to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' {
            out.push(c);
            sep = false;
        } else if !sep {
            out.push('_');
            sep = true;
        }
    }
    let s = out.trim_matches('_').to_string();
    if s.is_empty() { "song".into() } else { s }
}

/// (event, /playsound volume, /playsound pitch) for a note.
pub fn playsound_args<'a>(note: &Note, dic: &'a Dictionary) -> (&'a str, f64, f64) {
    let entry = dic.sound(note.atom);
    // The game multiplies by the sounds.json volume/pitch, then clamps the
    // volume to [0, 1] and the pitch to [0.5, 2].
    let volume = note.gain as f64 / entry.volume;
    let pitch = dic.rates[note.atom] / entry.pitch;
    (&entry.event, volume, pitch)
}

/// Oldest data pack format that has function macros (`$(t)`): 1.20.2.
pub const MIN_PACK_FORMAT: u32 = 18;

/// `data/<ns>/functions` was renamed `function` in 24w21a (format 45, 1.21).
fn function_dir(major: u32) -> &'static str {
    if major >= 45 { "function" } else { "functions" }
}

/// `min_format`/`max_format` replaced `pack_format` in 25w31a (format 82, 1.21.9).
fn pack_mcmeta((major, minor): (u32, u32), description: &str) -> serde_json::Value {
    if major >= 82 {
        json!({"pack": {
            "description": description,
            "pack_format": major,
            "min_format": [major, minor],
            "max_format": [major, minor],
        }})
    } else {
        json!({"pack": {"description": description, "pack_format": major}})
    }
}

pub fn zip_name(song: &str) -> String {
    format!("{NS}_{song}_datapack.zip")
}

pub fn build(
    notes: &[Note],
    dic: &Dictionary,
    song: &str,
    out_dir: &Path,
    pack_format: (u32, u32),
    description: &str,
) -> Result<PathBuf> {
    let song = slugify(song);
    let func = format!("{NS}:{song}");
    let mut sorted: Vec<&Note> = notes.iter().collect();
    sorted.sort_by(|a, b| a.tick.cmp(&b.tick).then(b.gain.total_cmp(&a.gain)));
    let mut per_tick: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for n in sorted {
        let (event, vol, pitch) = playsound_args(n, dic);
        per_tick.entry(n.tick).or_default().push(format!(
            "playsound {event} master @s ~ ~ ~ {vol:.3} {pitch:.4} 0"
        ));
    }
    let last = per_tick.keys().next_back().copied().unwrap_or(0);
    let major = pack_format.0;
    if major < MIN_PACK_FORMAT {
        bail!(
            "data pack format {major} is too old: playback needs function macros, \
             Minecraft 1.20.2 (format {MIN_PACK_FORMAT}) or newer"
        );
    }

    let mut files: Vec<(String, String)> = Vec::new();
    files.push((
        "pack.mcmeta".into(),
        serde_json::to_string_pretty(&pack_mcmeta(pack_format, description))?,
    ));
    let base = format!("data/{NS}/{}/{song}", function_dir(major));
    files.push((
        format!("{base}/play.mcfunction"),
        [
            format!("scoreboard objectives add {NS} dummy"),
            format!("scoreboard players set #{song} {NS} 0"),
            format!("function {func}/step"),
            format!(
                r#"tellraw @a [{{"text":"[mcaudio] ","color":"green"}},{{"text":"{song}","color":"white"}}]"#
            ),
        ]
        .join("\n")
            + "\n",
    ));
    files.push((
        format!("{base}/stop.mcfunction"),
        format!("schedule clear {func}/step\nstopsound @a master\n"),
    ));
    files.push((
        format!("{base}/step.mcfunction"),
        [
            format!("execute store result storage {func} t int 1 run scoreboard players get #{song} {NS}"),
            format!("function {func}/frame with storage {func}"),
            format!("scoreboard players add #{song} {NS} 1"),
            format!("execute if score #{song} {NS} matches ..{last} run schedule function {func}/step 1t replace"),
        ]
        .join("\n")
            + "\n",
    ));
    files.push((
        format!("{base}/frame.mcfunction"),
        format!("$execute as @a at @s anchored eyes positioned ^ ^ ^ run function {func}/t/$(t)\n"),
    ));
    for k in 0..=last {
        let body = match per_tick.get(&k) {
            Some(lines) => lines.join("\n") + "\n",
            None => "\n".into(),
        };
        files.push((format!("{base}/t/{k}.mcfunction"), body));
    }

    fs::create_dir_all(out_dir)?;
    let path = out_dir.join(zip_name(&song));
    let mut z = zip::ZipWriter::new(File::create(&path)?);
    let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (name, content) in files {
        z.start_file(name, opts)?;
        z.write_all(content.as_bytes())?;
    }
    z.finish()?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_follows_the_pack_format() {
        assert_eq!(function_dir(26), "functions");
        assert_eq!(function_dir(48), "function");
        assert!(
            pack_mcmeta((61, 0), "x")["pack"]
                .get("min_format")
                .is_none()
        );
        assert_eq!(
            pack_mcmeta((121, 0), "x")["pack"]["max_format"],
            json!([121, 0])
        );
        let out = std::env::temp_dir();
        let too_old = build(&[], &dummy(), "x", &out, (15, 0), "x");
        assert!(too_old.is_err());
    }

    fn dummy() -> Dictionary {
        Dictionary {
            sounds: vec![],
            sound_idx: vec![],
            rates: vec![],
            atoms: vec![],
            n_frames: 0,
            bands: 0,
            second_idx: vec![],
            second: vec![],
            support: vec![],
            excluded: vec![],
            steps_per_semitone: 1,
            tuning: 0,
        }
    }

    #[test]
    fn slugs() {
        assert_eq!(slugify("Test Song!"), "test_song");
        assert_eq!(slugify("  Été -- 2026 "), "t_2026");
        assert_eq!(slugify("***"), "song");
        assert_eq!(slugify("my_song"), "my_song");
    }
}
