# DanceTrack Editor

Upload a dance video and the app **recognises the dance style** (vogue, hip-hop, krump, breaking,
popping, house, waacking) from the dancer's movement, then re-scores the soundtrack in that style using
**Stable Audio 3**. It finds every hit in the choreography and fills the ones the music misses with
generated sound effects, brings in a beat in the detected style where it's danced most clearly
(locked to the song's tempo and key), and gives a groove to stretches where the dancer keeps moving
but the music goes quiet. A routine that changes style mid-way gets a matching beat for each part.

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
python -m dancetrack.cli dance.mp4 --offline                     # style detected from the dance
python -m dancetrack.cli dance.mp4 --sections "0:42-1:05" --prompt "dark, cinematic"
python -m dancetrack.cli dance.mp4 --style breaking --offline    # override the detection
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
          Prompt writer: Stable Audio prompts written for this song and these moves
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
| Dance styles: movement signatures + the music each style is danced to | [dancetrack/styles.py](dancetrack/styles.py) |
| Recognising the dance style (whole video and per section) | [dancetrack/style_detect.py](dancetrack/style_detect.py) |
| AI listening: genre / mood / instrument tags (CLAP) | [dancetrack/listening.py](dancetrack/listening.py) |
| Measured context: song key, parts, energy; what each move is | [dancetrack/context.py](dancetrack/context.py) |
| Prompt writing, per video | [dancetrack/prompt_writer.py](dancetrack/prompt_writer.py) |
| Which moves get a sound | [dancetrack/accents.py](dancetrack/accents.py) |
| Section parsing and auto-suggesting style sections | [dancetrack/sections.py](dancetrack/sections.py) |
| Stable Audio 3 API client (async submit/poll, disk cache) | [dancetrack/stable_audio.py](dancetrack/stable_audio.py) |
| Generation backends (Stability API, offline synth) | [dancetrack/backends.py](dancetrack/backends.py) |
| AI source separation (Demucs htdemucs, cached stems) | [dancetrack/stems.py](dancetrack/stems.py) |
| Auto-mixer: which parts of the song stay loud, and why | [dancetrack/automix.py](dancetrack/automix.py) |
| One-shot trimming, per-stem levels, layering | [dancetrack/mixer.py](dancetrack/mixer.py) |
| Blending: tone and bandwidth matching, tuning to the key | [dancetrack/blend.py](dancetrack/blend.py) |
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

The **prompt writer** turns all of that into Stable Audio prompts: one sound per kind of move
(the strongest kinds first, weighted by how hard the moves hit), a beat per style section shaped by
how the dancer moves there, and a fill groove. The beats use the song's genre, instruments, tempo
and key so they blend with it, and stay instrumental so the song's vocal stays on top. Every prompt
can be rewritten and re-generated clip by clip in the **Studio** tab.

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

### Making generated audio sound like part of the song

Stable Audio renders bright, full-band, studio-clean audio, and each generation sounds like its own
record. Laid straight onto a phone-recorded song, it stands out. Each generated part is fitted to
the song, and every part is fitted to the same target, so they also match each other:

- **Same sound.** Beats and fills are EQ'd towards the long-term spectrum of the song's instrumental
  (third-octave bands, linear-phase so nothing smears), and cut off where the song's own audio stops
  (often ~16 kHz after AAC encoding). Sound effects keep their character but lose any extra
  brightness, and a clearly pitched one is tuned to the song's key.
- **Same timing.** Bar lines are found from the song (where the bass lands, where the chords
  change). A beat fades in over a fraction of a beat and arrives on the one. It hands back over the
  last half beat before a bar line.
- **Same level.** Inside a section, the beat plus what's left of the song under it plays as loud as
  the song did there. The beat fades in as the song's drums fade out, along matched (equal-power)
  curves, so there is no dip mid-change. Where the song drops away (a break, a stop before a drop),
  the beat drops with it instead of playing straight through.
- **Same punch.** The beat's kicks land on the song's kicks, so their peaks add up, and the final
  limiter would pull the whole section down 1–2 dB, vocal included. Instead, the beat alone is
  limited (at most 3 dB) wherever the section would peak above the song's own peaks there.
- **Same production.** The prompt writer asks for one kit and sound palette across every section
  beat. Only the feel changes from section to section. The fill groove is a stripped-back
  version of the same palette.

Checked on real cached Stable Audio generations over two clips:
- the steps in loudness where a beat comes in or hands back went from as much as −2.1 / +1.3 dB to
  within about ±1 dB (worst −1.2 dB),
- every beat starts exactly on a bar line,
- no clicks at the edges,
- beats sound like the song to within 2–4 dB across the spectrum (they were up to 13 dB too bright),
  and like each other to within 2–4.5 dB.

The report's *Blending* line says what was done for each video.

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

**Which style is it?** [style_detect.py](dancetrack/style_detect.py) gives each style a *movement
profile*: the typical value and spread of features measured from the pose track (how arm- or
leg-led the dance is, how often the hands frame the face, torso tilt, how low the hips go, energy,
how many hits and how hard, and how fast the forearms rotate). The dance is scored against every profile, and the closest wins; the
song's AI-listening genre (e.g. breakbeat, electro, house, disco) can tip a close call but never outweighs
the movement. The summary shows the style, how sure it is, the features that decided it and the
runner-up. It's hand-calibrated rather than trained on labelled dance data, so treat close calls
(a low percentage) with care.

**Trained second opinion.** [style_model.py](dancetrack/style_model.py) is a classifier trained
on [AIST++](https://google.github.io/aistplusplus_dataset/): 985 dances by 21 professional dancers
in breaking, popping, hip-hop, house, waacking and krump, as 3D keypoints. Each dance is filmed by a
virtual camera from three angles and run through the app's own motion analysis, so the model learns
from the same 50 features an upload gives. It's **79% right on 12-second stretches by dancers it
never saw** (krump and waacking 92%, breaking 83%; house is its weak spot, often taken for hip-hop).
The summary shows whether it agrees with the profiles. It doesn't decide, for two measured reasons:
AIST++ has no vogue (and the vogue profile, used as a stand-in, also matched about 40% of the
pro krump, waacking and hip-hop dances), and studio motion capture doesn't fully carry over to phone
video (it calls a real waacking clip krump). Training it on phone clips, vogue included, is the next
step. Retrain with `python scripts/train_style_model.py` after downloading
[keypoints3d.zip](https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip)
(834 MB) into `cache/aist/`. AIST++ is for research use; check its terms before any commercial use.

**Waacking** is told apart from vogue (both are arm-led and frame the face) by its whips: the
forearms spin round fast, about 7 radians per second on average over a waacking clip against 4-5
for vogue. Its profile is calibrated on one clip, [Waacking.ogv](https://commons.wikimedia.org/wiki/File:Waacking.ogv)
(JA'KNOWS, CC BY 3.0), so more waacking footage would make it more reliable. Its beat is 1970s disco
and funk: four-on-the-floor, slap bass, string and brass stabs, claps.

**Where is it danced?** Each style also has a *movement signature* in [styles.py](dancetrack/styles.py).
The app scores 2-second windows of the dance against the detected style's signature, and the
windows that stand out become style sections, chosen behind the scenes inside the **Parts to edit**
(the summary lists them as *Style beats*). Each section's style is then detected on
its own, so its beat follows what's danced there: the style's beat leads, with the song's genre and
instruments blended in.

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
