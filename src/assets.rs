//! Locate Minecraft sound assets (local launcher install, or Mojang's servers).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use sha1::{Digest, Sha1};

const MANIFEST_URL: &str = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json";
const RESOURCES_URL: &str = "https://resources.download.minecraft.net";

/// Event prefixes never used as building blocks (long music tracks).
const EXCLUDED_PREFIXES: [&str; 2] = ["music.", "music_disc."];
/// Events with more files than this are too unpredictable to be worth it.
const MAX_VARIANTS: usize = 8;

pub fn default_mc_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default();
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/minecraft")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or(home)
            .join(".minecraft")
    } else {
        home.join(".minecraft")
    }
}

pub fn default_cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("MCAUDIO_CACHE") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(".cache").join("mcaudio")
}

fn fetch(url: &str) -> Result<Vec<u8>> {
    let mut resp = ureq::get(url)
        .header("User-Agent", "mcaudio")
        .call()
        .with_context(|| format!("download failed: {url}"))?;
    let mut out = Vec::new();
    resp.body_mut()
        .with_config()
        .limit(512 * 1024 * 1024)
        .reader()
        .read_to_end(&mut out)?;
    Ok(out)
}

fn sha1_hex(data: &[u8]) -> String {
    Sha1::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A sound event the engine can use: one file, or a few that /playsound picks
/// from at random. `file`, `hash`, `volume` and `pitch` are those of the first.
#[derive(Clone, Debug)]
pub struct SoundEntry {
    /// Full sound event id, e.g. "minecraft:block.note_block.harp".
    pub event: String,
    /// e.g. "note/harp2" (the first variant).
    pub file: String,
    /// Asset object hash of the .ogg (the first variant).
    pub hash: String,
    /// sounds.json volume multiplier (the first variant).
    pub volume: f64,
    /// sounds.json pitch multiplier (the first variant).
    pub pitch: f64,
    /// Every file the game may pick for this event, at random (one for most
    /// note blocks, several for steps, hits, mobs...).
    pub variants: Vec<Variant>,
}

#[derive(Clone, Debug)]
pub struct Variant {
    pub file: String,
    pub hash: String,
    pub volume: f64,
    pub pitch: f64,
    /// Relative chance of being picked.
    pub weight: f64,
}

impl SoundEntry {
    /// /playsound picks one of several files at random.
    pub fn is_random(&self) -> bool {
        self.variants.len() > 1
    }
}

pub struct Assets {
    /// The version asked for (a vanilla id, or a modded profile name).
    pub version: String,
    /// The vanilla version it is based on (`inheritsFrom`), for modded profiles.
    pub base_version: String,
    pub mc_dir: PathBuf,
    pub cache_dir: PathBuf,
    jar: Jar,
    index: HashMap<String, String>,
    sounds_json: serde_json::Map<String, Value>,
}

/// Where the game jar is: installed, or only downloadable.
enum Jar {
    Local(PathBuf),
    Remote { url: String, size: u64 },
    Unknown,
}

/// One entry of `versions/`, or of Mojang's version list.
#[derive(Clone, Debug)]
pub struct VersionInfo {
    pub id: String,
    /// "release", "snapshot", "old_beta"…
    pub kind: String,
    /// ISO 8601, sorts chronologically.
    pub release_time: String,
    /// Vanilla parent of a modded profile.
    pub inherits_from: Option<String>,
    /// The game jar is installed.
    pub has_jar: bool,
}

/// Versions installed by the launcher, newest first.
pub fn installed_versions(mc_dir: &Path) -> Vec<VersionInfo> {
    let Ok(rd) = fs::read_dir(mc_dir.join("versions")) else {
        return Vec::new();
    };
    let mut out: Vec<VersionInfo> = rd
        .flatten()
        .filter_map(|e| {
            let id = e.file_name().to_string_lossy().to_string();
            let dir = e.path();
            let json = fs::read(dir.join(format!("{id}.json"))).ok()?;
            let v: Value = serde_json::from_slice(&json).ok()?;
            Some(VersionInfo {
                kind: v["type"].as_str().unwrap_or("release").to_string(),
                release_time: v["releaseTime"].as_str().unwrap_or("").to_string(),
                inherits_from: v["inheritsFrom"].as_str().map(str::to_string),
                has_jar: dir.join(format!("{id}.jar")).is_file(),
                id,
            })
        })
        .collect();
    out.sort_by(|a, b| b.release_time.cmp(&a.release_time).then(a.id.cmp(&b.id)));
    out
}

/// Every version Mojang publishes, newest first.
pub fn mojang_versions() -> Result<Vec<VersionInfo>> {
    let manifest: Value = serde_json::from_slice(&fetch(MANIFEST_URL)?)?;
    let vs = manifest["versions"]
        .as_array()
        .ok_or_else(|| anyhow!("unexpected version manifest"))?;
    Ok(vs
        .iter()
        .filter_map(|v| {
            Some(VersionInfo {
                id: v["id"].as_str()?.to_string(),
                kind: v["type"].as_str().unwrap_or("").to_string(),
                release_time: v["releaseTime"].as_str().unwrap_or("").to_string(),
                inherits_from: None,
                has_jar: false,
            })
        })
        .collect())
}

/// Worlds of a launcher install, most recently played first.
pub fn worlds(mc_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(mc_dir.join("saves")) else {
        return Vec::new();
    };
    let mut w: Vec<(std::time::SystemTime, PathBuf)> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("level.dat").is_file())
        .map(|p| {
            let t = fs::metadata(p.join("level.dat"))
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (t, p)
        })
        .collect();
    w.sort_by_key(|e| std::cmp::Reverse(e.0));
    w.into_iter().map(|(_, p)| p).collect()
}

impl Assets {
    pub fn new(version: &str, mc_dir: Option<&Path>) -> Result<Self> {
        let mc_dir = mc_dir.map(Path::to_path_buf).unwrap_or_else(default_mc_dir);
        let cache_dir = default_cache_dir();
        fs::create_dir_all(&cache_dir)
            .with_context(|| format!("cannot create {}", cache_dir.display()))?;
        // A modded profile (Fabric, Forge, OptiFine…) points to its vanilla
        // version with `inheritsFrom`; the asset index and the jar come from there.
        let chain = version_chain(version, &mc_dir, &cache_dir)?;
        let ai = chain
            .iter()
            .map(|(_, v)| &v["assetIndex"])
            .find(|a| a.is_object())
            .ok_or_else(|| anyhow!("{version} has no asset index"))?;
        let base_version = chain.last().map(|(id, _)| id.clone()).unwrap_or_default();
        let jar = chain
            .iter()
            .find_map(|(id, _)| {
                let p = mc_dir.join("versions").join(id).join(format!("{id}.jar"));
                p.is_file().then_some(Jar::Local(p))
            })
            .or_else(|| {
                chain.iter().find_map(|(_, v)| {
                    let c = &v["downloads"]["client"];
                    Some(Jar::Remote {
                        url: c["url"].as_str()?.to_string(),
                        size: c["size"].as_u64()?,
                    })
                })
            })
            .unwrap_or(Jar::Unknown);
        let id = ai["id"]
            .as_str()
            .ok_or_else(|| anyhow!("asset index id missing"))?;
        let local = mc_dir.join("assets/indexes").join(format!("{id}.json"));
        let raw = if local.exists() {
            fs::read(&local)?
        } else {
            let cached = cache_dir.join("indexes").join(format!("{id}.json"));
            if !cached.exists() {
                let url = ai["url"]
                    .as_str()
                    .ok_or_else(|| anyhow!("asset index url missing"))?;
                fs::create_dir_all(cached.parent().unwrap())?;
                fs::write(&cached, fetch(url)?)?;
            }
            fs::read(&cached)?
        };
        let idx: Value = serde_json::from_slice(&raw)?;
        let index = idx["objects"]
            .as_object()
            .ok_or_else(|| anyhow!("asset index has no objects"))?
            .iter()
            .filter_map(|(k, v)| Some((k.clone(), v["hash"].as_str()?.to_string())))
            .collect();
        let mut a = Assets {
            version: version.to_string(),
            base_version,
            mc_dir,
            cache_dir,
            jar,
            index,
            sounds_json: Default::default(),
        };
        let sj = a.object_path("minecraft/sounds.json")?;
        a.sounds_json = match serde_json::from_slice(&fs::read(sj)?)? {
            Value::Object(m) => m,
            _ => bail!("sounds.json is not an object"),
        };
        Ok(a)
    }

    /// (major, minor) data pack format of the game, from `version.json` in its
    /// jar. When the jar is not installed, only that file is read from Mojang's
    /// servers (HTTP ranges, a few MB of the 40 MB jar), then cached.
    pub fn data_pack_format(&self) -> Result<(u32, u32)> {
        if let Jar::Local(p) = &self.jar {
            return jar_data_pack_format(p);
        }
        let cached = self
            .cache_dir
            .join("versions")
            .join(format!("{}.pack", self.base_version));
        let parse = |s: &str| -> Option<(u32, u32)> {
            let (a, b) = s.trim().split_once('.')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        };
        if let Some(f) = fs::read_to_string(&cached).ok().as_deref().and_then(parse) {
            return Ok(f);
        }
        let Jar::Remote { url, size } = &self.jar else {
            bail!("no game jar for {}", self.version);
        };
        let f = read_zip_entry(RemoteFile::new(url, *size), "version.json")
            .and_then(|t| parse_pack_version(&t))
            .context("cannot read the data pack format from Mojang's servers")?;
        fs::create_dir_all(cached.parent().unwrap())?;
        fs::write(&cached, format!("{}.{}", f.0, f.1))?;
        Ok(f)
    }

    /// Path of an asset object by hash: launcher install, else cache (downloaded once).
    pub fn object_by_hash(&self, h: &str) -> Result<PathBuf> {
        let local = self.mc_dir.join("assets/objects").join(&h[..2]).join(h);
        if local.exists() {
            return Ok(local);
        }
        let cached = self.cache_dir.join("objects").join(&h[..2]).join(h);
        if !cached.exists() {
            let data = fetch(&format!("{RESOURCES_URL}/{}/{h}", &h[..2]))?;
            if sha1_hex(&data) != h {
                bail!("corrupt download for asset {h}");
            }
            fs::create_dir_all(cached.parent().unwrap())?;
            let tmp = cached.with_extension("part");
            fs::write(&tmp, data)?;
            fs::rename(tmp, &cached)?;
        }
        Ok(cached)
    }

    pub fn object_path(&self, key: &str) -> Result<PathBuf> {
        let h = self
            .index
            .get(key)
            .ok_or_else(|| anyhow!("{key} not in the asset index"))?;
        self.object_by_hash(h)
    }

    pub fn sound_path(&self, s: &SoundEntry) -> Result<PathBuf> {
        self.object_by_hash(&s.hash)
    }

    fn resolve(
        &self,
        event: &str,
        seen: &mut Vec<String>,
    ) -> Vec<Option<serde_json::Map<String, Value>>> {
        let mut out = Vec::new();
        let Some(sounds) = self
            .sounds_json
            .get(event)
            .and_then(|e| e["sounds"].as_array())
        else {
            return out;
        };
        for s in sounds {
            let s = match s {
                Value::String(name) => {
                    let mut m = serde_json::Map::new();
                    m.insert("name".into(), Value::String(name.clone()));
                    m
                }
                Value::Object(m) => m.clone(),
                _ => {
                    out.push(None);
                    continue;
                }
            };
            if s.get("type").and_then(Value::as_str) == Some("event") {
                let name = s.get("name").and_then(Value::as_str).unwrap_or("");
                let r = name.strip_prefix("minecraft:").unwrap_or(name).to_string();
                if self.sounds_json.contains_key(&r) && !seen.contains(&r) && r != event {
                    seen.push(event.to_string());
                    out.extend(self.resolve(&r, seen));
                    seen.pop();
                } else {
                    out.push(None);
                }
            } else {
                out.push(Some(s));
            }
        }
        out
    }

    /// Every sound event the engine can use, sorted by event name.
    ///
    /// /playsound picks a random variant for multi-file events: those are kept
    /// too (the engine models them by their average and their spread), up to
    /// `MAX_VARIANTS` files. Duplicates (same files, volumes and pitches) are
    /// collapsed onto the shortest event name.
    pub fn usable_sounds(&self) -> Vec<SoundEntry> {
        let mut events: Vec<&String> = self.sounds_json.keys().collect();
        events.sort_by(|a, b| a.len().cmp(&b.len()).then(a.cmp(b)));
        let mut seen_ident = HashSet::new();
        let mut out = Vec::new();
        'events: for event in events {
            if EXCLUDED_PREFIXES.iter().any(|p| event.starts_with(p)) {
                continue;
            }
            let resolved = self.resolve(event, &mut Vec::new());
            if resolved.is_empty() || resolved.len() > MAX_VARIANTS {
                continue;
            }
            let mut variants = Vec::new();
            for s in &resolved {
                let Some(s) = s else { continue 'events };
                if s.get("stream").and_then(Value::as_bool) == Some(true) {
                    continue 'events; // long streamed loops: few channels, not useful
                }
                let Some(name) = s.get("name").and_then(Value::as_str) else {
                    continue 'events;
                };
                let name = name.strip_prefix("minecraft:").unwrap_or(name);
                let Some(hash) = self.index.get(&format!("minecraft/sounds/{name}.ogg")) else {
                    continue 'events;
                };
                variants.push(Variant {
                    file: name.to_string(),
                    hash: hash.clone(),
                    volume: s.get("volume").and_then(Value::as_f64).unwrap_or(1.0),
                    pitch: s.get("pitch").and_then(Value::as_f64).unwrap_or(1.0),
                    weight: s
                        .get("weight")
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0)
                        .max(0.0),
                });
            }
            if variants.iter().all(|v| v.weight <= 0.0) {
                continue;
            }
            let mut ident: Vec<(String, i64, i64, i64)> = variants
                .iter()
                .map(|v| {
                    let r = |x: f64| (x * 1e4).round() as i64;
                    (v.file.clone(), r(v.volume), r(v.pitch), r(v.weight))
                })
                .collect();
            ident.sort();
            if !seen_ident.insert(ident) {
                continue;
            }
            let first = variants[0].clone();
            out.push(SoundEntry {
                event: format!("minecraft:{event}"),
                file: first.file,
                hash: first.hash,
                volume: first.volume,
                pitch: first.pitch,
                variants,
            });
        }
        out.sort_by(|a, b| a.event.cmp(&b.event));
        out
    }

    pub fn variant_path(&self, v: &Variant) -> Result<PathBuf> {
        self.object_by_hash(&v.hash)
    }
}

/// The version's json, then its `inheritsFrom` parents, as (id, json).
fn version_chain(version: &str, mc_dir: &Path, cache_dir: &Path) -> Result<Vec<(String, Value)>> {
    let mut chain: Vec<(String, Value)> = Vec::new();
    let mut id = version.to_string();
    loop {
        if chain.iter().any(|(i, _)| *i == id) || chain.len() > 8 {
            bail!("{version}: inheritsFrom loops");
        }
        let v = version_json(&id, mc_dir, cache_dir)?;
        let parent = v["inheritsFrom"].as_str().map(str::to_string);
        chain.push((id, v));
        match parent {
            Some(p) => id = p,
            None => return Ok(chain),
        }
    }
}

/// (major, minor) data pack format of an installed game jar.
pub fn jar_data_pack_format(jar: &Path) -> Result<(u32, u32)> {
    parse_pack_version(&read_zip_entry(fs::File::open(jar)?, "version.json")?)
}

/// `pack_version` of the jar's version.json: an int (≤ 1.19.3), then
/// {resource, data}, then {data_major, data_minor} (1.21.9+).
fn parse_pack_version(version_json: &str) -> Result<(u32, u32)> {
    let v: Value = serde_json::from_str(version_json)?;
    let pv = &v["pack_version"];
    if let Some(major) = pv["data_major"].as_u64() {
        return Ok((major as u32, pv["data_minor"].as_u64().unwrap_or(0) as u32));
    }
    match pv["data"].as_u64().or(pv.as_u64()) {
        Some(d) => Ok((d as u32, 0)),
        None => bail!("no data pack format in version.json"),
    }
}

fn read_zip_entry(r: impl Read + Seek, name: &str) -> Result<String> {
    let mut z = zip::ZipArchive::new(r)?;
    let mut s = String::new();
    z.by_name(name)?.read_to_string(&mut s)?;
    Ok(s)
}

/// A remote file read lazily with HTTP range requests, in blocks.
struct RemoteFile {
    url: String,
    size: u64,
    pos: u64,
    blocks: HashMap<u64, Vec<u8>>,
}

impl RemoteFile {
    const BLOCK: u64 = 512 * 1024;

    fn new(url: &str, size: u64) -> Self {
        RemoteFile {
            url: url.to_string(),
            size,
            pos: 0,
            blocks: HashMap::new(),
        }
    }

    fn block(&mut self, i: u64) -> io::Result<&[u8]> {
        if let std::collections::hash_map::Entry::Vacant(e) = self.blocks.entry(i) {
            let start = i * Self::BLOCK;
            let end = (start + Self::BLOCK).min(self.size) - 1;
            let mut resp = ureq::get(&self.url)
                .header("User-Agent", "mcaudio")
                .header("Range", format!("bytes={start}-{end}"))
                .call()
                .map_err(io::Error::other)?;
            if resp.status() != 206 {
                return Err(io::Error::other("the server ignored the range request"));
            }
            e.insert(resp.body_mut().read_to_vec().map_err(io::Error::other)?);
        }
        Ok(&self.blocks[&i])
    }
}

impl Read for RemoteFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.size || buf.is_empty() {
            return Ok(0);
        }
        let off = (self.pos % Self::BLOCK) as usize;
        let data = self.block(self.pos / Self::BLOCK)?;
        let n = buf.len().min(data.len().saturating_sub(off));
        buf[..n].copy_from_slice(&data[off..off + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for RemoteFile {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let p = match to {
            SeekFrom::Start(p) => p as i64,
            SeekFrom::End(d) => self.size as i64 + d,
            SeekFrom::Current(d) => self.pos as i64 + d,
        };
        if p < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start",
            ));
        }
        self.pos = p as u64;
        Ok(self.pos)
    }
}

fn version_json(version: &str, mc_dir: &Path, cache_dir: &Path) -> Result<Value> {
    let local = mc_dir
        .join("versions")
        .join(version)
        .join(format!("{version}.json"));
    if local.exists() {
        return Ok(serde_json::from_slice(&fs::read(local)?)?);
    }
    let cached = cache_dir.join("versions").join(format!("{version}.json"));
    if !cached.exists() {
        let manifest: Value = serde_json::from_slice(&fetch(MANIFEST_URL)?)?;
        let url = manifest["versions"]
            .as_array()
            .and_then(|vs| vs.iter().find(|v| v["id"] == version))
            .and_then(|v| v["url"].as_str())
            .ok_or_else(|| {
                anyhow!("unknown Minecraft version '{version}' (see: mcaudio versions --all)")
            })?
            .to_string();
        fs::create_dir_all(cached.parent().unwrap())?;
        fs::write(&cached, fetch(&url)?)?;
    }
    Ok(serde_json::from_slice(&fs::read(cached)?)?)
}
