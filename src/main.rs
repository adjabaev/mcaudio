//! mcaudio command line: interactive in a terminal, scriptable with flags.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use console::{Term, style};
use dialoguer::theme::ColorfulTheme;
use dialoguer::{Confirm, FuzzySelect, Input, Select};
use indicatif::{ProgressBar, ProgressStyle};

use mcaudio::assets::Assets;
use mcaudio::datapack;
use mcaudio::dictionary::{self, Dictionary};
use mcaudio::dsp;
use mcaudio::engine::Quality;
use mcaudio::pipeline::{self, Options};

const EXAMPLES: &str = "\
Examples:
  mcaudio                              ask for everything
  mcaudio song.mp3                     ask only for the quality and the world
  mcaudio song.mp3 -q 60               no questions
  mcaudio song.mp3 -q 80 -s 1:10 -d 30 -w \"My World\"
  mcaudio song.mp3 -m 1.21.11          use the sounds of another version
  mcaudio versions                     list the installed versions
  mcaudio sounds                       list the usable sounds

Questions are only asked in a terminal, and only for what the flags leave
out. -y/--yes never asks and uses the defaults.";

#[derive(Parser)]
#[command(
    name = "mcaudio",
    version,
    about = "Rebuild any audio out of vanilla Minecraft sounds, as a datapack.",
    args_conflicts_with_subcommands = true,
    after_help = EXAMPLES
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    convert: ConvertArgs,
    /// Minecraft version (or modded profile) whose sounds are used [default: 26.3]
    #[arg(short = 'm', long, global = true, value_name = "VERSION")]
    mc_version: Option<String>,
    /// .minecraft folder [default: the launcher's]
    #[arg(long, global = true, value_name = "DIR")]
    mc_dir: Option<PathBuf>,
    /// Never ask anything: use the default of every option not given
    #[arg(short = 'y', long, global = true)]
    yes: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert an audio file into a datapack (the default command)
    Convert(Box<ConvertArgs>),
    /// List the sounds the engine can use
    Sounds,
    /// List the installed Minecraft versions (--all: every Mojang version)
    Versions {
        /// Every version Mojang publishes, not only the installed ones
        #[arg(short, long)]
        all: bool,
    },
}

const DEFAULT_VERSION: &str = "26.3";

impl Cli {
    fn version(&self) -> &str {
        self.mc_version.as_deref().unwrap_or(DEFAULT_VERSION)
    }

    fn mc_dir(&self) -> PathBuf {
        self.mc_dir
            .clone()
            .unwrap_or_else(mcaudio::assets::default_mc_dir)
    }
}

#[derive(Args, Clone)]
struct ConvertArgs {
    /// Audio or video file to convert
    input: Option<PathBuf>,
    /// Quality, 0-100: more sounds, finer pitch, more passes [default: 60]
    #[arg(short, long, value_parser = clap::value_parser!(u8).range(0..=100))]
    quality: Option<u8>,
    /// Loudness: loud passages are worth about N sounds at full volume [default: 1]
    #[arg(short, long, value_parser = parse_level)]
    level: Option<f64>,
    /// Song name in game, as in /function mcaudio:<NAME>/play [default: the file name]
    #[arg(short, long)]
    name: Option<String>,
    /// Start of the excerpt, in seconds or m:ss [default: 0]
    #[arg(short, long, value_name = "TIME", value_parser = parse_time)]
    start: Option<f64>,
    /// Length of the excerpt, in seconds or m:ss [default: until the end]
    #[arg(short, long, value_name = "TIME", value_parser = parse_time)]
    duration: Option<f64>,
    /// Output folder
    #[arg(short, long, default_value = "out", value_name = "DIR")]
    output: PathBuf,
    /// Also install the datapack into this world: a folder name in saves/, or a path
    #[arg(short, long)]
    world: Option<String>,
    /// Data pack format to write [default: the game version's]
    #[arg(long, num_args = 2, value_names = ["MAJOR", "MINOR"])]
    pack_format: Option<Vec<u32>>,
    /// Never use the sounds whose name contains this (repeat or separate with commas),
    /// e.g. -x bell,chime. See `mcaudio sounds` for the names
    #[arg(short = 'x', long, value_name = "PATTERN", value_delimiter = ',')]
    exclude: Vec<String>,
    /// Tuning of the input against A = 440 Hz, in cents [default: detected].
    /// The pitch grid is shifted to match it; 0 turns this off
    #[arg(long, value_name = "CENTS", allow_negative_numbers = true)]
    tuning: Option<f64>,
    /// Do not write preview.wav, original.wav and compare.png
    #[arg(long)]
    no_preview: bool,
}

fn parse_time(s: &str) -> Result<f64, String> {
    let mut total = 0.0;
    for part in s.trim().split(':') {
        let v: f64 = part
            .trim()
            .parse()
            .map_err(|_| format!("'{s}' is not a time (use seconds, m:ss or h:mm:ss)"))?;
        total = total * 60.0 + v;
    }
    if total < 0.0 || !total.is_finite() {
        return Err(format!("'{s}' is not a positive time"));
    }
    Ok(total)
}

fn parse_level(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !(0.1..=8.0).contains(&v) {
        return Err("the level must be between 0.1 and 8".into());
    }
    Ok(v)
}

fn main() {
    ctrlc::set_handler(|| {
        restore_cursor();
        std::process::exit(130);
    })
    .ok();
    let cli = Cli::parse();
    let res = match &cli.cmd {
        Some(Cmd::Sounds) => cmd_sounds(&cli),
        Some(Cmd::Versions { all }) => cmd_versions(&cli, *all),
        Some(Cmd::Convert(a)) => cmd_convert(&cli, (**a).clone()),
        None => cmd_convert(&cli, cli.convert.clone()),
    };
    if let Err(e) = res {
        restore_cursor();
        eprintln!("{} {e:#}", style("error:").red().bold().for_stderr());
        std::process::exit(1);
    }
}

// ------------------------------------------------------------------ helpers

/// Prompts hide the cursor; put it back when quitting halfway through one.
fn restore_cursor() {
    let t = Term::stderr();
    if t.is_term() {
        let _ = t.show_cursor();
    }
}

fn theme() -> ColorfulTheme {
    ColorfulTheme::default()
}

/// Unwrap a prompt answer; Ctrl+C or Esc quit quietly.
fn answer<T>(r: dialoguer::Result<Option<T>>) -> T {
    match r {
        Ok(Some(v)) => v,
        _ => {
            restore_cursor();
            eprintln!("{}", style("Cancelled.").dim().for_stderr());
            std::process::exit(130);
        }
    }
}

fn answer_text<T>(r: dialoguer::Result<T>) -> T {
    answer(r.map(Some))
}

fn spinner(msg: impl Into<String>) -> ProgressBar {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", " "]),
    );
    pb.set_message(msg.into());
    pb.enable_steady_tick(Duration::from_millis(80));
    pb
}

fn bar(len: u64, template: &str) -> ProgressBar {
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template(template)
            .unwrap()
            .progress_chars("━━─")
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", " "]),
    );
    pb.enable_steady_tick(Duration::from_millis(80));
    pb
}

/// Replace a spinner or bar by a "✔ message" line (also printed when hidden).
fn done(pb: &ProgressBar, msg: String) {
    let line = format!("{} {msg}", style("✔").green().for_stderr());
    if pb.is_hidden() {
        eprintln!("{line}");
    } else {
        pb.set_style(ProgressStyle::with_template("{msg}").unwrap());
        pb.finish_with_message(line);
    }
}

fn fail(pb: &ProgressBar) {
    pb.finish_and_clear();
}

fn fmt_int(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn fmt_time(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

fn pitch_step(steps: usize) -> &'static str {
    match steps {
        1 => "1 semitone",
        2 => "½ semitone",
        _ => "¼ semitone",
    }
}

fn describe(q: &Quality) -> String {
    format!(
        "≤{} sounds/tick · {} · {} voices · {} pass{}",
        q.max_per_tick,
        pitch_step(q.steps_per_semitone),
        q.max_voices,
        q.rounds,
        if q.rounds > 1 { "es" } else { "" }
    )
}

/// Quote a value for a POSIX shell when needed.
fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=@%+,".contains(c))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', r"'\''"))
    }
}

/// A path typed or dragged into the terminal: quotes, backslash escapes, ~.
fn clean_path(s: &str) -> PathBuf {
    let mut s = s.trim().to_string();
    for q in ['"', '\''] {
        if s.len() >= 2 && s.starts_with(q) && s.ends_with(q) {
            s = s[1..s.len() - 1].to_string();
        }
    }
    if !cfg!(windows) {
        let mut out = String::new();
        let mut it = s.chars();
        while let Some(c) = it.next() {
            if c == '\\' {
                if let Some(n) = it.next() {
                    out.push(n);
                }
            } else {
                out.push(c);
            }
        }
        s = out;
    }
    if let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return Path::new(&home).join(rest);
    }
    PathBuf::from(s)
}

const MEDIA_EXT: &[&str] = &[
    "mp3", "wav", "flac", "ogg", "oga", "opus", "m4a", "aac", "aif", "aiff", "caf", "wma", "mp4",
    "m4v", "mov", "mkv", "webm", "avi",
];

/// Audio and video files under `dir` (3 levels), most recent first.
fn find_media(dir: &Path) -> Vec<PathBuf> {
    fn walk(d: &Path, depth: usize, out: &mut Vec<(std::time::SystemTime, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if depth > 0 && !matches!(name.as_str(), "target" | "node_modules" | "out") {
                    walk(&p, depth - 1, out);
                }
            } else if p
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| MEDIA_EXT.contains(&x.to_ascii_lowercase().as_str()))
            {
                let t = e
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                out.push((t, p));
            }
            if out.len() > 2000 {
                return;
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, 3, &mut out);
    out.sort_by_key(|e| std::cmp::Reverse(e.0));
    out.into_iter().take(300).map(|(_, p)| p).collect()
}

// ------------------------------------------------------------------ prompts

fn ask_path() -> PathBuf {
    let s: String = answer_text(
        Input::with_theme(&theme())
            .with_prompt("Path to the audio file (you can drag it here)")
            .validate_with(|s: &String| -> Result<(), String> {
                let p = clean_path(s);
                if p.is_file() {
                    Ok(())
                } else {
                    Err(format!("no file at {}", p.display()))
                }
            })
            .interact_text(),
    );
    clean_path(&s)
}

fn pick_input() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let files = find_media(&cwd);
    if files.is_empty() {
        return ask_path();
    }
    let mut items = vec!["Type a path…".to_string()];
    items.extend(
        files
            .iter()
            .map(|p| p.strip_prefix(&cwd).unwrap_or(p).display().to_string()),
    );
    let i = answer(
        FuzzySelect::with_theme(&theme())
            .with_prompt("Audio file to convert (type to filter)")
            .items(&items)
            .default(1)
            .max_length(12)
            .interact_opt(),
    );
    if i == 0 {
        ask_path()
    } else {
        let p = &files[i - 1];
        p.strip_prefix(&cwd)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| p.clone())
    }
}

fn ask_quality() -> u8 {
    const PRESETS: [(&str, u8); 5] = [
        ("Raw", 0),
        ("Light", 25),
        ("Balanced", 60),
        ("Fine", 80),
        ("Maximum", 100),
    ];
    let mut items: Vec<String> = PRESETS
        .iter()
        .map(|(name, v)| {
            let q = Quality::from_slider(*v as f64);
            format!(
                "{name:<9} {:<5} {}",
                format!("q{v}"),
                style(describe(&q)).dim()
            )
        })
        .collect();
    items.push("Custom…".into());
    let i = answer(
        Select::with_theme(&theme())
            .with_prompt("Quality (more = more sounds, more precise, slower)")
            .items(&items)
            .default(2)
            .interact_opt(),
    );
    if i < PRESETS.len() {
        return PRESETS[i].1;
    }
    answer_text(
        Input::with_theme(&theme())
            .with_prompt("Quality, 0-100")
            .default(60u8)
            .validate_with(|v: &u8| if *v <= 100 { Ok(()) } else { Err("0 to 100") })
            .interact_text(),
    )
}

fn ask_time(prompt: &str, default: Option<&str>) -> Option<f64> {
    let theme = theme();
    let mut input = Input::<String>::with_theme(&theme)
        .with_prompt(prompt)
        .allow_empty(true)
        .validate_with(|s: &String| -> Result<(), String> {
            if s.trim().is_empty() {
                Ok(())
            } else {
                parse_time(s).map(|_| ())
            }
        });
    if let Some(d) = default {
        input = input.default(d.to_string());
    }
    let s = answer_text(input.interact_text());
    if s.trim().is_empty() {
        None
    } else {
        parse_time(&s).ok()
    }
}

// ------------------------------------------------------------------ commands

/// Load the version's sounds and find its data pack format.
fn load_assets(
    cli: &Cli,
    version: &str,
    forced: Option<(u32, u32)>,
) -> Result<(Assets, (u32, u32))> {
    let pb = spinner(format!("Reading the Minecraft {version} sounds"));
    let res = (|| {
        let a = Assets::new(version, cli.mc_dir.as_deref())?;
        let pf = match forced {
            Some(f) => f,
            None => {
                pb.set_message(format!(
                    "Reading the data pack format of Minecraft {version}"
                ));
                a.data_pack_format()
                    .context("pass the data pack format with --pack-format <MAJOR> <MINOR>")?
            }
        };
        if pf.0 < datapack::MIN_PACK_FORMAT {
            bail!(
                "Minecraft {version} is too old (data pack format {}): playback needs function \
                 macros, from 1.20.2 (format {})",
                pf.0,
                datapack::MIN_PACK_FORMAT
            );
        }
        Ok((a, pf))
    })();
    match res {
        Ok((a, pf)) => {
            let n = a.usable_sounds().len();
            let based = if a.base_version != a.version {
                format!(" (based on {})", a.base_version)
            } else {
                String::new()
            };
            done(
                &pb,
                format!(
                    "Minecraft {}{based} · {n} usable sounds · data pack format {}.{}",
                    a.version, pf.0, pf.1
                ),
            );
            Ok((a, pf))
        }
        Err(e) => {
            fail(&pb);
            Err(e)
        }
    }
}

fn version_label(v: &mcaudio::assets::VersionInfo) -> String {
    match &v.inherits_from {
        Some(base) => format!("modded, based on {base}"),
        None => v.kind.replace('_', " "),
    }
}

fn cmd_versions(cli: &Cli, all: bool) -> Result<()> {
    let mc_dir = cli.mc_dir();
    let installed = mcaudio::assets::installed_versions(&mc_dir);
    if all {
        let pb = spinner("Fetching Mojang's version list");
        let vs = mcaudio::assets::mojang_versions().inspect_err(|_| fail(&pb))?;
        pb.finish_and_clear();
        for v in &vs {
            let mark = if installed.iter().any(|i| i.id == v.id) {
                "installed"
            } else {
                ""
            };
            println!(
                "{:<28} {:<10} {}  {}",
                v.id,
                v.kind.replace('_', " "),
                style(v.release_time.get(..10).unwrap_or("")).dim(),
                style(mark).green()
            );
        }
        eprintln!(
            "{} versions. Use one with --mc-version <VERSION>.",
            vs.len()
        );
        return Ok(());
    }
    if installed.is_empty() {
        eprintln!(
            "No versions installed in {}. Any Mojang version works too (mcaudio versions --all).",
            mc_dir.join("versions").display()
        );
        return Ok(());
    }
    for v in &installed {
        let jar = mc_dir
            .join("versions")
            .join(&v.id)
            .join(format!("{}.jar", v.id));
        let format = match mcaudio::assets::jar_data_pack_format(&jar) {
            Ok((a, b)) if a < datapack::MIN_PACK_FORMAT => format!("format {a}.{b}, too old"),
            Ok((a, b)) => format!("format {a}.{b}"),
            Err(_) if v.inherits_from.is_some() => String::new(),
            Err(_) => "game not installed".into(),
        };
        let default = if v.id == DEFAULT_VERSION {
            "default"
        } else {
            ""
        };
        println!(
            "{:<28} {:<26} {:<20} {}",
            v.id,
            version_label(v),
            style(format).dim(),
            style(default).green()
        );
    }
    eprintln!(
        "{} installed versions in {}. Use one with --mc-version <VERSION>; \
         mcaudio versions --all lists the others.",
        installed.len(),
        mc_dir.join("versions").display()
    );
    Ok(())
}

/// Wizard: pick a version among the installed ones, or type any Mojang id.
fn ask_version(mc_dir: &Path) -> String {
    let installed = mcaudio::assets::installed_versions(mc_dir);
    let mut items: Vec<String> = installed
        .iter()
        .map(|v| {
            let note = if v.has_jar || v.inherits_from.is_some() {
                version_label(v)
            } else {
                format!("{}, game not installed", version_label(v))
            };
            format!("{:<24} {}", v.id, style(note).dim())
        })
        .collect();
    items.push("Other version…".into());
    let default = installed
        .iter()
        .position(|v| v.id == DEFAULT_VERSION)
        .unwrap_or(0);
    let i = answer(
        FuzzySelect::with_theme(&theme())
            .with_prompt("Minecraft version (type to filter)")
            .items(&items)
            .default(default)
            .max_length(10)
            .interact_opt(),
    );
    if i < installed.len() {
        return installed[i].id.clone();
    }
    answer_text(
        Input::<String>::with_theme(&theme())
            .with_prompt("Version id (e.g. 1.21.11, 26.4-snapshot-7; see mcaudio versions --all)")
            .validate_with(|s: &String| {
                if s.trim().is_empty() {
                    Err("empty")
                } else {
                    Ok(())
                }
            })
            .interact_text(),
    )
    .trim()
    .to_string()
}

fn cmd_sounds(cli: &Cli) -> Result<()> {
    let assets = Assets::new(cli.version(), cli.mc_dir.as_deref())?;
    let sounds = assets.usable_sounds();
    for s in &sounds {
        let extra = if s.is_random() {
            format!("  (+{} random variants)", s.variants.len() - 1)
        } else if (s.volume, s.pitch) == (1.0, 1.0) {
            String::new()
        } else {
            format!("  (volume {}, pitch {})", s.volume, s.pitch)
        };
        println!(
            "{:<60} {}{}",
            s.event,
            style(&s.file).dim(),
            style(extra).dim()
        );
    }
    let random = sounds.iter().filter(|s| s.is_random()).count();
    eprintln!(
        "{} usable sounds ({} with random variants)",
        sounds.len(),
        random
    );
    Ok(())
}

fn resolve_world(mc_dir: &Path, w: &str) -> Result<PathBuf> {
    let p = clean_path(w);
    if p.join("level.dat").is_file() {
        return Ok(p);
    }
    let named = mc_dir.join("saves").join(w);
    if named.join("level.dat").is_file() {
        return Ok(named);
    }
    let names: Vec<String> = mcaudio::assets::worlds(mc_dir)
        .iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .collect();
    if names.is_empty() {
        bail!(
            "no world called '{w}' (no worlds in {})",
            mc_dir.join("saves").display()
        );
    }
    bail!("no world called '{w}'. Worlds: {}", names.join(", "))
}

fn cmd_convert(cli: &Cli, mut a: ConvertArgs) -> Result<()> {
    let term = Term::stderr();
    let interactive = !cli.yes && term.is_term() && std::io::stdin().is_terminal();
    let wizard = interactive && (a.input.is_none() || a.quality.is_none());
    if a.input.is_none() && !interactive {
        bail!(
            "no input file. Pass one (mcaudio song.mp3 -q 60), or run mcaudio in a terminal to be asked"
        );
    }
    if wizard {
        eprintln!(
            "{}  {}\n",
            style("mcaudio").green().bold().for_stderr(),
            style("rebuild any audio with Minecraft sounds")
                .dim()
                .for_stderr()
        );
    }

    let mc_dir = cli.mc_dir();

    // ---- input
    let input = match a.input.take() {
        Some(p) => p,
        None => pick_input(),
    };
    if !input.is_file() {
        bail!("no file at {}", input.display());
    }
    let source_name = input
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let pb = spinner(format!("Decoding {source_name}"));
    let full = match dsp::load_any(&input) {
        Ok(s) => s,
        Err(e) => {
            fail(&pb);
            return Err(e);
        }
    };
    if full.is_empty() {
        fail(&pb);
        bail!("no audio in {source_name}");
    }
    let full_secs = full.len() as f64 / dsp::SR as f64;
    done(&pb, format!("{source_name} · {}", fmt_time(full_secs)));

    // ---- settings
    let quality = match a.quality {
        Some(q) => q,
        None if wizard => ask_quality(),
        None => 60,
    };
    let default_name = datapack::slugify(&input.file_stem().unwrap_or_default().to_string_lossy());
    let mut version = cli.version().to_string();
    let untouched = a.name.is_none()
        && a.start.is_none()
        && a.duration.is_none()
        && a.level.is_none()
        && a.exclude.is_empty()
        && cli.mc_version.is_none();
    if wizard
        && untouched
        && answer_text(
            Confirm::with_theme(&theme())
                .with_prompt(format!(
                    "Change the Minecraft version ({version}), the name, the excerpt, the loudness or the sounds?"
                ))
                .default(false)
                .interact(),
        )
    {
        version = ask_version(&mc_dir);
        a.name = Some(answer_text(
            Input::with_theme(&theme())
                .with_prompt("Name in game (/function mcaudio:<name>/play)")
                .default(default_name.clone())
                .interact_text(),
        ));
        a.start = ask_time("Start (seconds or m:ss)", Some("0"));
        a.duration = ask_time("Length (empty = until the end)", None);
        a.level = Some(answer_text(
            Input::with_theme(&theme())
                .with_prompt("Loudness (loud passages ≈ N sounds at full volume)")
                .default(1.0f64)
                .validate_with(|v: &f64| parse_level(&v.to_string()).map(|_| ()))
                .interact_text(),
        ));
        let x: String = answer_text(
            Input::with_theme(&theme())
                .with_prompt("Sounds to leave out (e.g. bell,chime; empty = none)")
                .allow_empty(true)
                .interact_text(),
        );
        a.exclude = x.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect();
    }
    let world = match &a.world {
        Some(w) => Some(resolve_world(&mc_dir, w)?),
        None if wizard => {
            let worlds = mcaudio::assets::worlds(&mc_dir);
            if worlds.is_empty() {
                None
            } else {
                let mut items = vec!["No, just write the files".to_string()];
                items.extend(
                    worlds
                        .iter()
                        .map(|p| p.file_name().unwrap().to_string_lossy().to_string()),
                );
                let i = answer(
                    Select::with_theme(&theme())
                        .with_prompt("Install the datapack into a world?")
                        .items(&items)
                        .default(0)
                        .max_length(10)
                        .interact_opt(),
                );
                if i == 0 {
                    None
                } else {
                    Some(worlds[i - 1].clone())
                }
            }
        }
        None => None,
    };
    let level = a.level.unwrap_or(1.0);
    let song = datapack::slugify(a.name.as_deref().unwrap_or(&default_name));
    let start = a.start.unwrap_or(0.0);
    let s0 = ((start * dsp::SR as f64) as usize).min(full.len());
    let s1 = match a.duration {
        Some(d) if d > 0.0 => (s0 + (d * dsp::SR as f64) as usize).min(full.len()),
        _ => full.len(),
    };
    if s1 <= s0 {
        bail!(
            "the excerpt is empty: the file lasts {}",
            fmt_time(full_secs)
        );
    }
    let signal = &full[s0..s1];
    let q = Quality::from_slider(quality as f64);
    if wizard {
        eprintln!();
    }
    let forced = a.pack_format.as_ref().map(|v| (v[0], v[1]));
    let (assets, pack_format) = load_assets(cli, &version, forced)?;

    // ---- dictionary
    let pb = spinner(format!(
        "Loading the sound dictionary ({})",
        pitch_step(q.steps_per_semitone)
    ));
    let t = Instant::now();
    let tuning = match a.tuning {
        Some(c) => dictionary::grid_offset(c, q.steps_per_semitone),
        None => dsp::tuning_cents(signal)
            .map_or(0, |c| dictionary::auto_offset(c, q.steps_per_semitone)),
    };
    if tuning != 0 {
        eprintln!(
            "{} Pitch grid shifted {tuning:+} cents to the tuning of the input",
            style("✔").green().for_stderr()
        );
    }
    let mut dic = match Dictionary::load(&assets, q.steps_per_semitone, tuning)? {
        Some(d) => {
            done(
                &pb,
                format!("Sound dictionary · {} atoms", fmt_int(d.len())),
            );
            d
        }
        None => {
            fail(&pb);
            let n = assets.usable_sounds().len() as u64;
            let pb = bar(
                n,
                "{spinner:.cyan} Building the sound dictionary, once  {bar:28.cyan/dim}  {pos}/{len} sounds",
            );
            let d = Dictionary::build(&assets, q.steps_per_semitone, tuning, &|i, _| {
                pb.set_position(i as u64)
            })
            .inspect_err(|_| fail(&pb))?;
            done(
                &pb,
                format!(
                    "Sound dictionary built · {} atoms · {:.1} s (cached in {})",
                    fmt_int(d.len()),
                    t.elapsed().as_secs_f64(),
                    assets.cache_dir.display()
                ),
            );
            d
        }
    };

    if !a.exclude.is_empty() {
        let left_out = dic.exclude(&a.exclude);
        if left_out.is_empty() {
            bail!(
                "no sound matches {}: see `mcaudio sounds` for the names",
                a.exclude.join(", ")
            );
        }
        let shown: Vec<&str> = left_out.iter().take(6).map(String::as_str).collect();
        let more = if left_out.len() > 6 {
            format!(" and {} more", left_out.len() - 6)
        } else {
            String::new()
        };
        eprintln!(
            "{} Left out {} sounds: {}{more}",
            style("✔").green().for_stderr(),
            left_out.len(),
            shown.join(", ")
        );
    }

    // ---- engine + files
    let out_dir = a.output.join(&song);
    let opts = Options {
        song: &song,
        out_dir: &out_dir,
        quality: q,
        level,
        preview: !a.no_preview,
        source_name: &source_name,
        pack_format,
    };
    let engine_bar = bar(
        1000,
        "{spinner:.cyan} Placing sounds  {bar:28.cyan/dim} {percent:>3}%  {msg}  {elapsed}",
    );
    engine_bar.set_message(format!(
        "q{} · {}",
        q.value,
        fmt_time(signal.len() as f64 / dsp::SR as f64)
    ));
    let writer = std::cell::RefCell::new(None::<ProgressBar>);
    let conv = pipeline::convert(
        signal,
        &dic,
        &assets,
        &opts,
        &|f, n| {
            engine_bar.set_position((f * 1000.0) as u64);
            engine_bar.set_message(format!("{} sounds", fmt_int(n)));
        },
        &|| {
            *writer.borrow_mut() = Some(spinner(if opts.preview {
                "Writing the datapack and the preview"
            } else {
                "Writing the datapack"
            }));
        },
    );
    let conv = match conv {
        Ok(c) => c,
        Err(e) => {
            fail(&engine_bar);
            if let Some(w) = writer.borrow().as_ref() {
                fail(w);
            }
            return Err(e);
        }
    };
    let r = &conv.result;
    done(
        &engine_bar,
        format!(
            "{} sounds placed · {:.1} % of the spectrum explained · {:.1} s",
            fmt_int(r.notes.len()),
            100.0 * r.explained,
            r.seconds
        ),
    );
    if let Some(w) = writer.borrow().as_ref() {
        done(w, format!("Files written to {}", out_dir.display()));
    }

    // ---- install
    let installed = match &world {
        Some(w) => {
            let dir = w.join("datapacks");
            std::fs::create_dir_all(&dir)?;
            let dst = dir.join(datapack::zip_name(&conv.song));
            std::fs::copy(&conv.files.datapack, &dst)
                .with_context(|| format!("cannot copy the datapack to {}", dst.display()))?;
            Some(
                w.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string(),
            )
        }
        None => None,
    };

    // ---- summary (stdout)
    let label = |s: &str| style(format!("{s:<10}")).dim();
    println!();
    println!("  {} {}", label("Datapack"), conv.files.datapack.display());
    if let (Some(p), Some(o)) = (&conv.files.preview, &conv.files.original) {
        println!(
            "  {} {}  {}",
            label("Preview"),
            p.display(),
            style(format!("(original: {})", o.display())).dim()
        );
    }
    if let Some(c) = &conv.files.compare {
        println!(
            "  {} {}  {}",
            label("Spectrum"),
            c.display(),
            style("(top: original, bottom: Minecraft)").dim()
        );
    }
    if let (Some(c), Some(s)) = (conv.log_spec_corr, conv.snr_db) {
        println!(
            "  {} log-spectrum correlation {c:.3} · spectral SNR {s:.1} dB",
            label("Fidelity")
        );
    }
    if !conv.top_sounds.is_empty() {
        let top: Vec<String> = conv
            .top_sounds
            .iter()
            .take(5)
            .map(|(s, n)| format!("{s} ×{n}"))
            .collect();
        println!("  {} {}", label("Most used"), top.join(", "));
    }
    println!();
    let play = format!("/function mcaudio:{}/play", conv.song);
    let stop = format!("/function mcaudio:{}/stop", conv.song);
    match &installed {
        Some(w) => println!(
            "  {} installed in \"{w}\": /reload, then {}   {}",
            style("In game").green().bold(),
            style(&play).bold(),
            style(format!("(stop: {stop})")).dim()
        ),
        None => println!(
            "  {} put the .zip in saves/<world>/datapacks/, /reload, then {}   {}",
            style("In game").green().bold(),
            style(&play).bold(),
            style(format!("(stop: {stop})")).dim()
        ),
    }

    // ---- the same run without questions
    if wizard {
        let mut cmd = vec![
            "mcaudio".to_string(),
            shell_quote(&input.to_string_lossy()),
            format!("-q {quality}"),
        ];
        if song != default_name {
            cmd.push(format!("-n {}", shell_quote(&song)));
        }
        if start > 0.0 {
            cmd.push(format!("-s {}", fmt_time(start)));
        }
        if let Some(d) = a.duration {
            cmd.push(format!("-d {}", fmt_time(d)));
        }
        if level != 1.0 {
            cmd.push(format!("-l {level}"));
        }
        if !a.exclude.is_empty() {
            cmd.push(format!("-x {}", shell_quote(&a.exclude.join(","))));
        }
        if let Some(c) = a.tuning {
            cmd.push(format!("--tuning {c}"));
        }
        if version != DEFAULT_VERSION {
            cmd.push(format!("-m {}", shell_quote(&version)));
        }
        if let Some(w) = &installed {
            cmd.push(format!("-w {}", shell_quote(w)));
        }
        if a.output != Path::new("out") {
            cmd.push(format!("-o {}", shell_quote(&a.output.to_string_lossy())));
        }
        println!(
            "\n  {}\n  {}",
            style("Same thing, without the questions:").dim(),
            cmd.join(" ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn times() {
        assert_eq!(parse_time("75").unwrap(), 75.0);
        assert_eq!(parse_time("1:15").unwrap(), 75.0);
        assert_eq!(parse_time("1:00:01").unwrap(), 3601.0);
        assert_eq!(parse_time("12.5").unwrap(), 12.5);
        assert!(parse_time("abc").is_err());
    }

    #[test]
    fn flags_and_subcommands() {
        let c = Cli::try_parse_from(["mcaudio", "song.mp3", "-q", "80", "-w", "My World"]).unwrap();
        assert!(c.cmd.is_none());
        assert_eq!(c.convert.quality, Some(80));
        assert_eq!(c.convert.world.as_deref(), Some("My World"));
        let c =
            Cli::try_parse_from(["mcaudio", "convert", "x.wav", "--quality", "10", "-y"]).unwrap();
        assert!(matches!(c.cmd, Some(Cmd::Convert(ref a)) if a.quality == Some(10)));
        assert!(c.yes);
        let c = Cli::try_parse_from(["mcaudio", "sounds", "--mc-version", "26.3"]).unwrap();
        assert!(matches!(c.cmd, Some(Cmd::Sounds)));
        assert!(Cli::try_parse_from(["mcaudio", "x.wav", "-q", "101"]).is_err());
    }

    #[test]
    fn paths_from_the_terminal() {
        assert_eq!(clean_path("'/a b/c.mp3' "), PathBuf::from("/a b/c.mp3"));
        assert_eq!(
            clean_path(r"/a\ b/c\(1\).mp3"),
            PathBuf::from("/a b/c(1).mp3")
        );
        assert_eq!(shell_quote("My World"), "'My World'");
        assert_eq!(shell_quote("song.mp3"), "song.mp3");
    }
}
