# DanceTrack Editor

Upload a dance video, choose a style, and the soundtrack gets re-scored to fit the dance using
**Stable Audio 3**. The app finds every hit in the choreography and fills the ones the music misses
with generated sound effects. It brings a new style (e.g. a vogue section in a hip-hop routine) in
with a generated beat that's locked to the song's tempo, and gives a groove to stretches where the
dancer keeps moving but the music goes quiet.

Built for the Music Hackspace London hackathon (Dec 2026), Stability AI track.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your key in STABILITY_API_KEY
python main.py              # open http://127.0.0.1:7860
```

There is no separate ffmpeg install: `imageio-ffmpeg` bundles one. The MediaPipe pose model
downloads to `models/` the first time you analyze a video.

**No key, or saving credits?** Choose **Offline demo sounds** in the app. The whole pipeline runs with
synthesised drums, so you can test without spending credits.

Command line, for testing without the UI:

```powershell
python -m dancetrack.cli dance.mp4 --style vogue --offline
python -m dancetrack.cli dance.mp4 --style vogue --sections "0:42-1:05" --prompt "dark, cinematic"
```

## How it works

```
dance video ─┬─► ffmpeg: extract soundtrack ─► librosa: tempo, beats, onsets, loudness
             └─► MediaPipe pose (33 landmarks) ─► arm / leg / core speed ─► hits = sharp stops
                                                     │
                     compare hits with the music: which already have a sound, which are gaps
                                                     │
          Stable Audio 3: SFX palette per style + section beats at the song's BPM (+ optional inpaint)
                                                     │
          mix: SFX on hits, beats layered and beat-aligned, original ducked underneath, limiter
                                                     │
                               ffmpeg: new soundtrack back onto the video
```

| Step | Code |
|---|---|
| Pose tracking, hit detection, movement features | [dancetrack/motion.py](dancetrack/motion.py) |
| Tempo, beats, onsets, quiet stretches, beat-matching generated loops | [dancetrack/music.py](dancetrack/music.py) |
| Style presets: Stable Audio prompts + movement signatures | [dancetrack/styles.py](dancetrack/styles.py) |
| Section parsing and auto-suggesting style sections | [dancetrack/sections.py](dancetrack/sections.py) |
| Stable Audio 3 API client (async submit/poll, disk cache) | [dancetrack/stable_audio.py](dancetrack/stable_audio.py) |
| Generation backends (Stability API, offline synth) | [dancetrack/backends.py](dancetrack/backends.py) |
| One-shot trimming, ducking, layering, limiter | [dancetrack/mixer.py](dancetrack/mixer.py) |
| Orchestration: `analyze()` and `generate()` | [dancetrack/pipeline.py](dancetrack/pipeline.py) |
| Gradio UI | [main.py](main.py) |

### Where Stable Audio 3 is used

1. **SFX palette (text-to-audio).** One short generation per hit strength (impact / accent / tick)
   for the chosen style, e.g. *"Ballroom vogue dip impact, huge crash cymbal layered with a deep booming
   kick, single isolated one-shot sample"*. Each clip is trimmed to a tight one-shot and reused on every
   hit, with slight pitch variations, so a whole video costs a few calls rather than one per hit.
2. **Section beats (text-to-audio).** For each style section, a beat in that style prompted at the
   song's detected BPM. It's then time-stretched to the exact tempo and its first beat is placed on the song's beat grid.
   The original track is lowered under it.
3. **Quiet fills (text-to-audio).** The same, for stretches where the music drops out but the dancer
   keeps moving. A video with no music gets a full generated track.
4. **Inpainting (optional).** Regenerates the section *inside the song itself* in the new style.
   Stability refuses copyrighted audio (HTTP 422), so this only works with royalty-free or your own
   tracks. If it's refused, the app falls back to layering a beat.

Every request is cached in `cache/stable_audio/`, keyed by its exact parameters. Re-running with the same
settings and seed is free; change the **Seed** to get new sounds. Each new generation is 8 credits
($0.08). The app shows an estimate before you generate and the actual spend afterwards.

### Style detection

Each style has a *movement signature* in [styles.py](dancetrack/styles.py). For example, vogue
favours arm-dominant movement, hands framing the face, frequent sharp hits and low dips; breaking
favours a tilted torso and low hips. The app scores 2-second windows of the dance against the
signature and suggests the windows that stand out. This is a heuristic that ranks parts of *this*
dance against each other, so the suggested sections are editable.

## Demo tips

- Use a clip with one dancer, full body in frame, steady camera.
- For the strongest demo, use a royalty-free track and turn on **inpainting**, then play the original and the edited version one after the other.
- Pre-generate your demo once before presenting. After that it's served from the cache, so it's instant and costs nothing.

## Deploying (publicly available)

To host on Hugging Face Spaces (Gradio SDK), add this to the top of the Space's README:

```yaml
---
title: DanceTrack Editor
sdk: gradio
app_file: main.py
---
```

Add `STABILITY_API_KEY` as a Space secret. Every visitor's generations spend from that key, and
hackathon keys are limited, so keep an eye on usage. Without the secret, the Space runs in offline mode only.
