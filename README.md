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
          AI listening (CLAP): genre, mood, instruments · key, parts, energy · what each move is
                                                     │
          Claude (or the built-in writer): Stable Audio prompts written for this song and these moves
                                                     │
          Stable Audio 3: a sound palette for the moves + section beats at the song's BPM and key
                                                     │
          Demucs: split the original song into vocals / drums / bass / other
                                                     │
          auto-mix: per-section stem levels (vocal kept up, clashing parts down), SFX on hits
                                                     │
          master: 30 Hz high-pass, glue compression, loudness to LUFS target, -1 dBTP true-peak limit
                                                     │
                               ffmpeg: new soundtrack back onto the video
```

| Step | Code |
|---|---|
| Pose tracking, hit detection, movement features | [dancetrack/motion.py](dancetrack/motion.py) |
| Tempo, beats, onsets, quiet stretches, beat-matching generated loops | [dancetrack/music.py](dancetrack/music.py) |
| Dance styles: movement signatures + a note on each style's music | [dancetrack/styles.py](dancetrack/styles.py) |
| AI listening: genre / mood / instrument tags (CLAP) | [dancetrack/listening.py](dancetrack/listening.py) |
| Measured context: song key, parts, energy; what each move is | [dancetrack/context.py](dancetrack/context.py) |
| Prompt writing: Claude or built-in, per video | [dancetrack/prompt_writer.py](dancetrack/prompt_writer.py) |
| Which moves get a sound | [dancetrack/accents.py](dancetrack/accents.py) |
| Section parsing and auto-suggesting style sections | [dancetrack/sections.py](dancetrack/sections.py) |
| Stable Audio 3 API client (async submit/poll, disk cache) | [dancetrack/stable_audio.py](dancetrack/stable_audio.py) |
| Generation backends (Stability API, offline synth) | [dancetrack/backends.py](dancetrack/backends.py) |
| AI source separation (Demucs htdemucs, cached stems) | [dancetrack/stems.py](dancetrack/stems.py) |
| Auto-mixer: which parts of the song stay loud, and why | [dancetrack/automix.py](dancetrack/automix.py) |
| One-shot trimming, per-stem levels, layering | [dancetrack/mixer.py](dancetrack/mixer.py) |
| Stage mastering: LUFS loudness, true-peak limiter | [dancetrack/mastering.py](dancetrack/mastering.py) |
| Orchestration: `analyze()` and `generate()` | [dancetrack/pipeline.py](dancetrack/pipeline.py) |
| Gradio UI | [main.py](main.py) |

### Prompts written for each video

There are no prompt templates. Every Stable Audio prompt is written for the video in front of it,
from what the app measures:

- **The song.** Tempo and **key** (chroma analysis), loudness, brightness, how busy the drums are,
  and the level of each separated part, including whether there's a lead vocal. **AI listening**
  ([CLAP](https://huggingface.co/laion/clap-htsat-unfused), an open audio-text model running
  locally) guesses the genre, mood and instruments, with a probability for each guess.
- **The dancer.** Every move that gets a sound is classified from the pose track: a drop, a jump
  landing, a turn, an arm strike or snap, hands framing the face, a stomp, a body hit. Each comes
  with how hard it is, how fast the dancer came into it, and how long they hold it after (a freeze).
  Each style section gets its energy, how staccato or flowing it is, which part of the body leads,
  and how much is floorwork.

**Claude** (`claude-opus-5-5`, when `ANTHROPIC_API_KEY` is set) gets all of that as JSON. It
designs a small palette of sounds for the moves, decides which move gets which sound, and writes
a beat prompt per section and a fill groove, each with a reason shown in the report. The beats use
the song's genre, instruments, tempo and key so they blend with it, and stay instrumental so the
song's vocal stays on top. The answer is a structured JSON schema and is checked before use.
Server-side fallback is on, so if Claude declines a request the API retries on a fallback model.
Without a key, or if the call fails, a **built-in writer** composes prompts from the same
measurements. Plans are cached per video and seed, so re-running reuses the same prompts (and
Stable Audio's cache); a new seed asks for fresh ideas.

### Where Stable Audio 3 is used

1. **Sound palette (text-to-audio).** Up to three short generations, one per sound in the palette
   (heavy, medium or light), reused on every move assigned to it with slight pitch variations.
   Each clip is checked before use: if its high frequencies keep ringing after the hit (a
   cymbal-like wash) or it's harsh, it's generated once more with another seed. It's then cut to a
   tight one-shot (0.9 / 0.5 / 0.3 s) and set to a loudness relative to the song.
2. **Section beats (text-to-audio).** For each style section, a beat at the song's tempo and key.
   The song's and the generated beat's exact tempos are measured by fitting a line
   through their tracked beats (librosa's own tempo value is rounded enough to drift ~100 ms within a
   few bars). The beat is time-stretched to match, then slid against the song's rhythm
   (cross-correlation) so its kicks and snares land with the song's. With no music, it locks to a beat
   grid fitted to the dancer's hits. The original track is lowered under it.
3. **Quiet fills (text-to-audio).** A neutral groove at the same tempo for stretches where the music
   drops out but the dancer keeps moving, so the style sections still stand out. A video with no
   music gets one continuous generated track.
4. **Inpainting (optional).** Regenerates the section *inside the song itself* in the new style.
   Stability refuses copyrighted audio (HTTP 422), so this only works with royalty-free or your own
   tracks. If it's refused, the app falls back to layering a beat.

Every request is cached in `cache/stable_audio/`, keyed by its exact parameters. Re-running with the same
settings and seed is free; change the **Seed** to get new sounds. Each new generation is 8 credits
($0.08). The app shows an estimate before you generate and the actual spend afterwards.

### Not every move gets a sound

A dancer produces a detectable "hit" every few hundred milliseconds. A sound on each one turns
into noise; a 23-second vogue clip has about 60. [accents.py](dancetrack/accents.py) picks the
moments an audience would point at:
- Only the strongest moves qualify.
- Moves are taken strongest first, with a minimum gap counted in beats.
- Inside style sections the generated beat already carries the rhythm, so the bar is higher there.
- A hit within ~35 ms before or 60 ms after a beat is nudged onto it, so the sound locks into the groove.
- The big impact sound is limited to one every two bars.

**How many sound effects** sets the amount: *Minimal* (≈5 on that clip), *Balanced* (≈9, the
default) or *Busy* (≈20).

### Keeping the vocal, losing the clash (auto-mix)

Before mixing, the original song is split into **vocals, drums, bass and other** with
[Demucs](https://github.com/facebookresearch/demucs), a neural source-separation model. This takes
about the length of the song on a CPU the first time, and is cached after that. For every style
section the auto-mixer measures each stem against the generated beat:

- **Spectral overlap:** how much of the stem's energy sits in the same frequency bands as the new
  beat. Sounds in the same band mask each other.
- **Rhythmic agreement (drums):** whether the original drum hits line up with the generated ones.
- **Presence:** a stem that's barely there is left alone.

Then it applies mixing rules:
- The lead vocal stays at full level, and the generated beat gets a gentle 2.5 kHz dip so the words cut through.
- The original drums give way to the new kit, by 4–24 dB depending on the clash.
- Bass goes down by up to 15 dB if the new beat brings its own low end.
- Melody goes down only by as much as its overlap needs.

Sound effects duck everything except the vocal. The report lists every decision with its reason.
You can switch to **Manual levels** for vocals, drums, bass and other.

The mixer only ever adds the *difference* a level change makes, so audio outside the sections, and
everything outside **Parts to edit**, stays bit-for-bit identical to the original.

### Stage-ready output

- Stable Audio is asked for lossless WAV, and the prompt writers ask for production quality
  (e.g. *"professional studio mix"*) alongside the per-video description.
- Generated beats are time-stretched with Rubber Band, which keeps transients sharp, instead of a
  phase vocoder.
- Generated audio gets a 30 Hz high-pass (rumble eats PA headroom) and light 2:1 glue compression.
- The full track is mastered to a loudness target: **Stage −11 LUFS**, **Battle/club −9**, or
  **Reference −14**. The limiter is a look-ahead true-peak limiter at **−1 dBTP**, so nothing
  clips on a PA or after encoding.
- When only some parts are edited, the loudness is left alone. Only the edited parts are
  peak-limited, so they splice cleanly into the untouched original.
- Outputs are a **24-bit WAV**, the video with **320 kbps AAC**, and a **generated-only WAV**
  with the same timing and level, for a sound desk that wants the new layer on its own fader.

### Hit detection with several people in frame

MediaPipe tracks one person at a time and sometimes jumps between dancers. A jump like that would
look like impossibly fast movement and create fake hits, so the track is split wherever the hips
jump more than ~0.6 torso lengths in a frame, and each stretch is analysed separately. Single-frame
joint glitches are filtered out, and hits that rely on frames where no pose was found are dropped.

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
