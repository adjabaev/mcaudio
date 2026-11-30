# mcaudio

Replays any audio (music, speech, sound effects) using only the vanilla sounds
of Minecraft 26.3, played through `/playsound` with the right pitch, volume and
tick. Output: a vanilla datapack, no resource pack and no mods.

## Install

```bash
cargo install --path .          # or: cargo build --release, then ./target/release/mcaudio
```

Sounds are read from the launcher install (`~/Library/Application
Support/minecraft`, `%APPDATA%\.minecraft`, `~/.minecraft`), or downloaded once
from Mojang's servers. MP3, WAV, FLAC, Ogg, AAC/M4A, AIFF and most video files
are decoded natively. `ffmpeg`, if installed, is used for anything else (Opus,
WMA…).

## Usage

Run `mcaudio` in a terminal and it asks for what it needs: the file (a fuzzy
list of the audio files around you, or a path you can drag in), the quality, an
optional excerpt, name and loudness, and a world to install the datapack into.
At the end it prints the same command with flags, to skip the questions next
time.

Every question has a flag. Questions are only asked for what the flags leave
out, and never when the input or output is not a terminal (scripts, CI):

```bash
mcaudio                                   # ask for everything
mcaudio song.mp3                          # ask only for the quality and the world
mcaudio song.mp3 -q 60                    # no questions
mcaudio song.mp3 -q 80 -s 1:10 -d 30 -w "My World"
mcaudio song.mp3 -y                       # no questions, defaults for the rest
mcaudio song.mp3 -q 60 -m 1.21.11         # the sounds of another Minecraft version
mcaudio song.mp3 -q 60 -x bell,chime      # never use the bells and chimes
mcaudio versions                          # installed versions (--all: every Mojang version)
mcaudio sounds                            # the 1,323 usable sound events (of 26.3)
```

| Flag | Default | |
|---|---|---|
| `[INPUT]` | asked | audio or video file |
| `-q, --quality <0-100>` | asked, else 60 | see the table below |
| `-n, --name <NAME>` | file name | `/function mcaudio:<NAME>/play` |
| `-s, --start <TIME>` | 0 | excerpt start, seconds or `m:ss` |
| `-d, --duration <TIME>` | until the end | excerpt length |
| `-l, --level <N>` | 1 | loud passages are worth about N sounds at full volume |
| `-x, --exclude <PATTERN>` | none | never use the sounds whose name contains it (comma-separated or repeated), e.g. `-x bell,chime,xylophone` |
| `--tuning <CENTS>` | detected | tuning of the input against A = 440 Hz; the pitch grid follows it (`0`: off) |
| `-w, --world <NAME\|PATH>` | asked, else none | copy the pack into `saves/<world>/datapacks/` |
| `-o, --output <DIR>` | `out` | files go to `<DIR>/<name>/` |
| `--no-preview` | | skip `preview.wav`, `original.wav` and `compare.png` |
| `-m, --mc-version <VERSION>` | `26.3` | any Mojang version id, or an installed modded profile |
| `--pack-format <MAJOR> <MINOR>` | the version's | override the data pack format |
| `--mc-dir <DIR>` | the launcher's | `.minecraft` folder |
| `-y, --yes` | | never ask |

Output, in `out/<name>/`:

- `mcaudio_<name>_datapack.zip`, the datapack;
- `events.json`, every sound with its tick, volume and pitch;
- `preview.wav`, what the game will play (rendered offline), next to
  `original.wav` at the same level;
- `compare.png`, the two spectrograms (top: original, bottom: Minecraft).

In game: copy the `.zip` into `saves/<world>/datapacks/` (or use `-w`), run
`/reload`, then `/function mcaudio:<name>/play` (`.../stop` to stop). Each
player hears the song at the position of their ears.

## Minecraft versions

The sounds, and the datapack, follow the version given with `-m` (in the
interactive mode: "Change the Minecraft version…"). Everything comes from the
launcher's `versions/<id>/<id>.json`:

- its `assetIndex` gives the sound list (`sounds.json`) and the `.ogg` hashes,
  read from `assets/` or downloaded once;
- a modded profile (Fabric, Forge, OptiFine…) points to its vanilla version with
  `inheritsFrom`, which is followed;
- the data pack format comes from `version.json` inside the game jar. When the
  jar is not installed, only that file is read from Mojang's servers with HTTP
  range requests (a few MB of the 40 MB jar), then cached.

A version that is not installed at all works too: its json comes from Mojang's
version list. The pack layout follows the format: `function/` or `functions/`
(before 1.21), `min_format`/`max_format` or `pack_format` (before 1.21.9).
Playback needs function macros, so 1.20.2 (format 18) is the oldest version
supported. Tested in game servers: 1.20.4, 1.21.11 and 26.3.

Each version has its own sound dictionary in the cache (1,206 usable sound
events in 1.21.11, 1,323 in 26.3, 1,368 in 26.4-snapshot-7).

## How it works

1. **Usable sounds.** 289 events of 26.3 always play the same file (note
   blocks, many mob and block sounds). The other 1,034 used here make
   `/playsound` pick one of 2 to 8 files at random (`sounds.json` weights,
   volumes and pitches), so the engine cannot know which one will be heard: it
   models them by the average of their files' power spectra and pays for their
   spread (see 3). A random event is only kept at a pitch if its files look
   alike (the power of their average is at least half of their average power),
   on a coarser grid (every 2 semitones). Music and streamed ambient sounds are
   excluded. They help a little and stay a small share of the notes (2 to
   8 %), where the note blocks do not fit.
2. **The dictionary.** Each sound is resampled at every pitch on the grid (0.5
   to 2, i.e. ±1 octave, in steps of 1, ½ or ¼ semitone). Minecraft's pitch
   changes the playback speed, so it changes both the pitch *and* the duration.
   Then its spectrogram is computed, one row per 50 ms tick: 237 bands at 3
   bands per semitone from an 8192-point FFT (170 ms, a kind of CQT), then two
   43 ms frames (2048 points, 33 bands of 2 semitones) around the middle of the
   tick. The long window resolves pitch but smears an attack over 3 ticks; the
   short frames show where in time it is, and how sharp. This gives 12,000 to
   29,000 "atoms", built in about 5 to 15 seconds and cached in `~/.cache/mcaudio`
   (or `$MCAUDIO_CACHE`, 0.7 to 1.3 GB per pitch step).

   **Tuning.** Recordings are not always tuned to A = 440 Hz. The tuning is
   detected from the spectral peaks and, on the 1-semitone grid (below q40),
   the whole grid is shifted to match instead of leaving every note up to 50
   cents off.
   Finer grids already land within about 10 cents, and shifting them cuts off
   atoms at the ends of the [0.5, 2] range, so they stay on A = 440 unless
   `--tuning` is given.
3. **The engine** (`src/engine.rs`) runs *matching pursuit* over (tick, sound)
   pairs. At each step it places the sound that removes the most weighted
   squared error (see 5) from the residual spectrogram of the input, with a
   gain between 0 and 1, since Minecraft cannot play a file louder than it is.
   For a random event the expected error is `|T - gP|² + g² var`, where P is
   the average of its files and var their spread: its norm is the average of
   the squared spectra, so an event whose files differ a lot is placed softer,
   or not at all.
   The spectrograms are compared in **power**, not in magnitude: sounds that
   overlap have unrelated phases, so their powers add up, their magnitudes do
   not. Ten sounds together are about 3 times louder than one, not 10. A
   magnitude model thought it had placed twice the sound it really had in busy
   passages; the power model matches the rendered preview within a few %, and
   it is faster. Atoms are
   non-negative, so placing a sound can only lower the other scores. Only a few
   candidates are therefore recomputed at each step (lazy greedy).
4. **Refit.** After each round, all gains are refitted together (bounded
   non-negative least squares, with multiplicative updates). A new round then
   fills in the residual.
5. **Weighting.** A +3 dB per octave tilt is applied the same way to the target
   and to the dictionary. Without it, the error would only see the bass. Hi-hats
   and consonants are rendered this way. On top of that, the error in each
   (tick, band) is weighted by how loud the input is there, spread over ±1
   semitone and a couple of ticks (what masks it), with a floor at -30 dB (the
   short frames get their own reference level): a
   power error dP² is divided by S³, which is a magnitude error relative to
   the level.
   A plain squared error is dominated by the loud bins: it would match a loud
   note with a bell and not care about the partials and the ringing the bell
   adds where the input is quiet, which is exactly what the ear notices. With
   the weighting, what the result adds that is not in the input is halved.

6. **Parallel segments.** The input is cut into 3.2 s segments (64 ticks).
   Even segments are matched at the same time on all cores, then odd ones, so
   two jobs never touch the same part of the residual. The output does not
   depend on the number of cores: 1 or 18 threads give the same notes.
   Only the non-zero part of each atom is read (sounds shorter than 1.5 s end
   in silence, 28 % of the dictionary), with exactly the same result.

On macOS the matrix products use Accelerate; elsewhere `matrixmultiply`, with
rayon for the rest. The engine reads the whole dictionary (about 650 MB at
q60) over and over, so it is limited by memory bandwidth more than by cores:
past about 6 threads, more cores barely help.

## The quality slider (0 to 100)

| | 0 | 50 | 100 |
|---|---|---|---|
| sounds started per tick, at most | 1 | 9 | 16 |
| pitch resolution | 1 semitone | ½ | ¼ |
| simultaneous voices (the game mixes about 247) | 32 | 136 | 240 |
| pursuit + refit rounds | 1 | 3 | 4 |
| stopping threshold | high | | very low |

Measured on an Apple M5 (6 performance + 12 efficiency cores): sounds placed,
then how close the rendered preview is to the input (spectral SNR of the long
window, correlation of the log spectra, spectral SNR of the short window, which
shows the attacks), then the time.

| input | q30 | q60 | q100 |
|---|---|---|---|
| 8.7 s test song (`samples/song.wav`) | 189 · 7.9 dB · 0.66 · 9.0 dB · 0.5 s | 490 · 8.1 dB · 0.73 · 9.6 dB · 1.4 s | 1,197 · 7.6 dB · 0.77 · 9.1 dB · 3.7 s |

The times were taken with the machine busy, so they are on the slow side. The
short frames raise the short-window SNR by 0.1 to 0.8 dB on the samples; on
the synthetic `melody.wav` the log-spectrum correlation drops by 0.01 to 0.02.
The engine does more work for them and for the random events: 60 % more atoms,
rows 28 % wider. At most 16 sounds start per tick, well within what the game
handles.

If some sounds still bother you, leave them out with `-x` (`mcaudio sounds`
lists the names): without the bells, chimes and xylophones, the other note
blocks take over and the fidelity barely drops.

`--level` sets the intensity: loud passages are worth about N sounds at full
volume. Higher values bring out quiet details better, but need more stacked
sounds.

## Limits

The result sounds like the original played by an orchestra of note blocks and
mobs. The melody, rhythm and envelope are there. The exact timbre and the phase
are lost, and a voice gets "spoken" by instruments. Testing with *all* 4,869
sound files (through a resource pack) only adds +1 to +3 points, for 8× slower
compute. That mode is therefore not included.

Random events are random in game too: `preview.wav` draws one file per note
(always the same, from the note), the game draws again at every play, so each
playback differs a little from the preview and from the others.

Not done, on purpose: cutting sounds short with `/stopsound` stops every copy
of that event for the player, including the ones that should keep ringing; and
stereo (placing sounds left and right of the player with `^` coordinates) only
holds while the player keeps their head still, since a sound stays where it
started.

## Tests

```bash
cargo test --release                      # the engine recovers known Minecraft sounds
cargo run --release --example bench -- samples/*.wav samples/*.aiff
cargo run --release --example measure -- samples/song.wav 30 60 100   # how close the preview is
cargo run --release --example cmpwav -- out/x/original.wav out/x/preview.wav
tools/test_server.sh out/x/mcaudio_x_datapack.zip x   # loads the pack in a throwaway 26.3 server
```

`samples/` holds short test inputs: `melody.wav` and `song.wav` (synthetic) and
`voice.aiff` (macOS `say`).

## License

MIT, see [LICENSE](LICENSE). This covers the code only: the Minecraft sounds
belong to Mojang. They are read from your own game install or Mojang's servers
and are never included in this repository; the datapacks only reference them
by name, but `preview.wav` contains them, so do not redistribute previews.
