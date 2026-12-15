# AutoDJ

AutoDJ is a Windows app that mixes electronic dance music on its own, in real time. It reads the tracks you give it, works out each track's tempo, bars, phrases, bass and key, and then mixes from one track to the next the way a DJ would. Both tracks are beatmatched and phrase-aligned. The two basslines are swapped on a phrase boundary, so the bass never doubles up.

It is made for continuous playback of a folder or playlist, with as little attention as you like. You can take over the EQ and faders at any time and hand them back.

## Features

- **Beat grid:** exact tempo and phase, fitted to the whole track. Downbeats and phrases (4, 8 or 16 bars) are found from the music itself.
- **Mix points:** where the mix can start (START), where the track takes over (MAIN), where its content ends and only DJ beats or a fade-out follow (OUTRO), and where it ends (OUT).
- **Transitions:**
  - The incoming track starts a whole intro ahead of the swap, up to 64 bars.
  - The bass swap lands on a phrase boundary in both tracks (where the outgoing track's outro starts
    and where the incoming track takes over), so the phrases run in step. Each deck has a three-band EQ.
  - Tempo glides gradually to the new track's tempo after the swap.
- **Keylock:** Rubber Band time-stretching keeps the pitch when the tempo changes. It can be turned off.
- **Smart order:** optionally sorts the queue by tempo, key (Camelot wheel) and style.
- **Track editor:** "Open in editor …" on a queue row or waveform shows the whole track with bars, phrases and markers, and how strongly each bar starts something new. Listen around a phrase start (with a click on each downbeat), pick the phrase length and start, and move the markers. Snaps to bars and beats.
- **Corrections:** when the analysis gets something wrong, fix it in the editor, or right-click the waveform or a queue row. You can set the downbeat, beat grid, phrase start, mix points or tempo family (for example 106 → 160 BPM). Corrections are kept in `corrections.json` and survive re-analysis.
- **Mastering:** an optional multiband compressor (firmest on the bass, so levels match across the swap) and a limiter on the master output.
- **Waveform colours:** a few palettes under View → Waveform colours.
- **Formats:** WAV, FLAC, AIFF, Ogg, MP3, M4A/AAC, Opus and WMA. Nothing else to install.
- **Sound output:** any output under Audio → Output (WASAPI, shared mode).

## Requirements

- Windows 10 or 11
- Python 3.13 (to run from source)

WAV, FLAC, AIFF, Ogg and MP3 are read with libsndfile. Other formats (M4A/AAC, Opus, WMA)
and damaged MP3 files that libsndfile rejects are decoded with FFmpeg's libraries through
[PyAV](https://github.com/PyAV-Org/PyAV), which is installed with the other requirements.

## Install from source

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

For the development tools (analysis plots):

```
.venv\Scripts\pip install -r requirements-dev.txt
```

## Run

Double-click `AutoDJ.bat`, or drop tracks or folders onto it. From a terminal:

```
.venv\Scripts\python -m autodj.gui [tracks, folders or playlists]
```

Playlists (`.m3u`, `.m3u8`) and folders are expanded.

### Keys

| Key | Action |
|---|---|
| M | Mix now (at the next phrase) |
| F | Extend: swap 16 bars later |
| S | Skip the next track |
| P | Automix on/off (when off, the current track plays to the end) |
| C | Multiband compressor on/off |

### Command line

The mixer also runs without the GUI, live or rendered to a file:

```
.venv\Scripts\python -m autodj.director <tracks…> [--out mix.flac] [--minutes N] [--smart] [--keylock off|faster|finer]
.venv\Scripts\python -m autodj.analyze <tracks…>      # analyse only, writes cache/
```

## Build the Windows app

```
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python packaging\build.py [--installer]
```

This runs PyInstaller (`packaging\autodj.spec`) and leaves the app in `dist\AutoDJ\` (one
folder, `AutoDJ.exe` plus `_internal\`), a zip of it (`dist\AutoDJ-<version>-win64.zip`: unpack
and run) and, with `--installer` and [Inno Setup 6](https://jrsoftware.org/isinfo.php)
installed, `dist\AutoDJ-<version>-setup.exe` (`packaging\autodj.iss`).

`packaging\gpl_sources.py` collects the source code of the bundled GPL software (FFmpeg,
x264, x265, Rubber Band, FFTW) into `dist\AutoDJ-<version>-gpl-sources.zip`.
`tools\ci_check.py` checks decoding, analysis and an offline mix on synthetic tracks
(`--frozen dist\AutoDJ\AutoDJ.exe` also checks the built app), and `tools\sandbox_check.py`
tests the zip and the installer in Windows Sandbox.

On GitHub, `.github\workflows\build.yml` runs the checks on every push. Pushing a tag
`vX.Y.Z` (matching `__version__` in `autodj\__init__.py`) builds everything and creates a
draft release with the installer, the zip, the GPL sources and checksums.

Where the built app keeps its data:

- **Zip (portable)**: everything (queue, settings, corrections, analysis cache, `autodj.log`)
  goes in a `data` folder next to `AutoDJ.exe`, because the zip contains `portable.txt`.
  Delete that file to use AppData instead. If the folder is not writable, AppData is used.
- **Installer**: queue, settings and corrections in `%APPDATA%\AutoDJ`, the analysis cache
  and log file in `%LOCALAPPDATA%\AutoDJ`.

Help → Open log folder opens the folder with the log.

## How it works

- `autodj/analyze.py`: decoding, beat grid (`beatgrid.py`), structure and mix points (`structure.py`), key and loudness (`tonality.py`).
- `autodj/director.py`: the queue and transition planning.
- `autodj/engine/`: the beat-locked mixer, EQ, time-stretching and master chain.
- `autodj/live.py`: rendering ahead of time and the WASAPI output stream.
- `autodj/gui/`: the PySide6 interface.

Analysis results are cached in `cache/`, keyed by file content. A track is analysed again only when its analysis version or its corrections change.

## Privacy

AutoDJ does not send any information to other networked systems. It reads the music
files you give it and keeps its queue, settings, corrections, analysis cache and log
file on your own computer (see above). The only network action is opening the project's
web page in your browser, when you click the link in Help → About AutoDJ.

## License

AutoDJ is free software under the [GNU General Public License](LICENSE), version 3 or later.

It uses [Rubber Band](https://breakfastquay.com/rubberband/) (GPL) through `pylibrb`, FFmpeg through PyAV, Qt through PySide6, and the Barlow and IBM Plex Mono fonts (SIL Open Font License; see `autodj/gui/fonts/`). All bundled third-party software and its licenses are listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
