# DanceTrack Editor

**Score a dance from the dance itself.** Drop in a dance video and DanceTrack Editor reads the
choreography: its style, every hit and every freeze. Then **Stable Audio 3** builds the
music around it. It puts sound effects on the hits, switches the music to the dance's style where
that style is danced, and cuts the music on the freezes. Everything stays locked to your song's
tempo, bar lines and key. You get a mastered track, the video, **stems, a one-shot kit and MIDI**
to finish the track in Ableton, Logic or FL.

Built for the Music Hackspace London hackathon (5–6 Dec 2026), Stability AI track.

<!-- Live demo: add the Hugging Face Space link here once it's deployed (see "Deploying" below). -->

---

## Why a producer would use it

When you score for dance, the music has to answer the body. A crew's show mix, a competition
edit or a choreography video needs an impact on the drop, a scratch on the turn, silence on the
freeze and music in the dance's own style. Doing that by hand means scrubbing video
frame by frame and marking hits. Then you have to find or make sounds that fit the song's key,
tempo and production.

DanceTrack Editor does the spotting and the first draft, and leaves the creative decisions to you:

- **The dance is the brief.** Hits, freezes and styles are read from the dancer's body by pose
  tracking. You don't describe them.
- **Everything lands in time.** Sounds and beats are locked to the song's tempo, bar lines and key,
  and come in on the one.
- **The sounds come from the dance's culture.** Breaking gets breakbeats and a record stop on a
  freeze, waacking gets disco string stabs, and popping gets electro zaps. Each one is fitted to
  your song's genre.
- **The draft is fully editable.** Every sound is a clip in the **Studio** that you can move, trim,
  re-prompt or replace. Then you export it to your DAW.
- **You can get cleared music when you need it.** If the routine was made to a song you can't use,
  **New track from the dance** writes an original track on the same tempo and beats, so every hit
  still lands.
- **You can sketch with your voice.** Hum a melody or beatbox a rhythm, then say what it should
  become ("warm Rhodes", "dusty boom-bap kit"). Stable Audio 3 keeps your timing and melody.

---

## What it does

### 1. Reads the dance and the song

| It finds | How |
|---|---|
| **Hits**: every sharp stop in the movement | Pose tracking (33 body points). Each hit gets a strength and a move type: drop, jump landing, turn, arm strike or snap, hands framing the face, stomp, body hit |
| **Freezes**: a hit held still for 1.5 beats or more | Stillness measured relative to that dancer's own range of movement |
| **Dance style**: vogue, hip-hop, krump, breaking, popping, house, waacking | A classifier trained on real dance video. It works from the movement alone and gives one style for the whole clip, which you can change |
| **The song**: tempo, beat grid, bar lines, key, energy, drum groove | librosa analysis. AI listening ([CLAP](https://huggingface.co/laion/clap-htsat-unfused)) guesses the genre, mood and instruments |
| **The song's parts**: vocals, drums, bass, other | [Demucs](https://github.com/facebookresearch/demucs) source separation, cached after the first run |

The timeline shows the hits, freezes (hatched) and style sections before you generate anything.

### 2. Builds the music with Stable Audio 3

| Part | What you hear |
|---|---|
| **Hit sounds** | A palette of up to three one-shots per video (heavy, medium, light) from the style's sound vocabulary, fitted to the song's genre and, for pitched sounds, tuned to its key. Only the strongest moves get a sound, spaced so they land: **Minimal**, **Balanced** or **Busy** |
| **Style beats** | Where a style is danced, the song switches to it, the way a crew's show edit does. By default the song's **vocal carries on over a new instrumental in the dance's genre**, in the song's key and tempo, then hands back to the original on a bar line |
| **Quiet fills** | A stripped-back groove for stretches where the music drops out but the dancer keeps moving |
| **Freeze edits** | **When the dancer freezes**: *Music plays on*, *Music cuts out* (the hit lands, then silence), or *Tape stop* (the music winds down like a turntable losing power). The music comes back in time when the dancer moves, and the hit sounds still play into the silence |
| **New track from the dance** | An original track for the whole video, written in the dance's style, on the song's tempo and bar lines. It drops back (up to 9 dB) where the song had breaks. The song is only measured on your machine: it is never uploaded and isn't in the result |
| **Inpainting** (optional) | Regenerates a section *inside the song itself* in the new style. Royalty-free or your own tracks only (see *Known limits*) |

Style beats have three modes:

| Mode | In a style section |
|---|---|
| `remix` (default) | The song's vocal over a full instrumental in the dance's style |
| `switch` | The vocal goes too, for a full switch to the dance's music |
| `drums` | The song plays on, and only its drums are swapped for a beat that plays **the song's own groove** (kick pattern, snare placement, hi-hat subdivision, swing, all measured from the song) |

The sound vocabulary for each style:

| Style | Example sounds |
|---|---|
| Hip-hop | vinyl scratch on a turn, boom-bap snare crack on an arm strike, 808 boom on a drop, record stop on a freeze |
| Breaking | breakbeat kicks and funk snares, a scratch into a record stop on a freeze |
| Waacking | disco string stabs and brass hits on the arm whips; 1970s disco and funk beat |
| Popping | robotic electro zaps |
| Vogue | sharp ballroom claps; ballroom house beat |

### 3. Puts the movement straight into the audio (audio-to-audio)

A text prompt can only describe a rhythm. The **Rhythm guide** gives Stable Audio 3 the rhythm
itself as audio, so the beats it generates hit where the guide hits:

- **Beats follow → The dancer's hits.** The choreography becomes the rhythm of the beat.
- **Beats follow → Your recorded rhythm.** Beatbox, clap or tap a bar or two. It's fitted to the
  song's tempo and looped from the bar line.
- **How tightly** sets the balance. Tight keeps more of the guide's rhythm, and loose gives Stable
  Audio more freedom. **Hear the guide** plays exactly what Stable Audio will hear, free, before you
  spend credits.

**Voice sketch** (in the Studio's **✨ Create** panel) works the same way for any idea. Sing, hum or
whistle a tune, or beatbox, clap or tap a rhythm. Then type what it should become, for example
*"warm Rhodes electric piano playing this melody"*, *"funky slap bass line"* or *"punchy boom-bap
drum kit, dusty and swung"*. The take is trimmed, fitted to the song's tempo and sent with the
song's key. The result keeps your timing (and melody) with the new sound.

### 4. Mixes it like an engineer would

- **Keeps the vocal and removes the clash.** For each style section the auto-mixer measures every
  stem of the song against the new beat: frequency overlap, whether the drum hits line up, and how
  present the stem is. The lead vocal stays at full level, and the new beat gets a gentle 2.5 kHz
  dip so the words cut through. The original drums go down by 4–24 dB depending on the clash, and
  the bass goes down 1–3 dB to make room for the new kick. The report gives the reason for every
  decision. Prefer your own levels? Switch to **Manual levels**.
- **Makes generated audio sound like part of the song.** Beats are EQ'd towards the song's own
  drum sound and cut off where the song's audio stops (often ~16 kHz on phone-recorded, AAC-encoded
  audio). They come in on a bar line and crossfade with equal-power curves, and they're
  level-matched so nothing jumps. Measured on real generations: the level steps at the changes went
  from up to ±2 dB to within about ±1 dB, and beats went from up to 13 dB too bright to within
  2–4 dB of the song's spectrum.
- **Leaves untouched parts untouched.** Outside **Parts to edit**, the audio stays bit-for-bit
  identical to the original.
- **Masters for the room.** **Stage** (−11 LUFS), **Battle / club** (−9 LUFS) or **Reference**
  (−14 LUFS), each through a look-ahead true-peak limiter at −1 dBTP so it plays cleanly through a
  PA. Generated audio gets a 30 Hz high-pass and light 2:1 glue compression. Beats are stretched
  with Rubber Band to keep transients sharp.

### 5. Studio: work on the draft like a session

Every generated sound, beat and fill is a clip on a timeline, over the original song split into
vocals, drums, bass and other. You can:

- move, split, trim, copy and paste clips;
- draw volume lines and fades, and mute or solo tracks;
- snap to the dance hits, the beat, or ½ and ¼ beats;
- swap a sound, or rewrite its prompt and get a new take from Stable Audio.

In **✨ Create**, you prompt Stable Audio 3 for something new: a **one-shot hit**, a **loop or
beat** (stretched to the song's tempo), a **sound or texture** (a riser, crowd, vocal chop or
swell) or a **voice sketch**. Then you drag it onto the timeline. The preview mix updates after
every edit.

---

## What you take home

| Output | What it is |
|---|---|
| **Edited track** | 24-bit WAV, mastered to the target you chose |
| **Video** | The dance with the new soundtrack (320 kbps AAC) |
| **Generated layer only** | Just the new sounds as a WAV, same timing and level, for its own fader on a sound desk |
| **MIDI** | The dance's rhythm and arrangement, to play with your own sounds (below) |
| **Export for DAW** (zip) | One WAV per track, each starting at 0:00 and unmastered, at its mix level, so dropping them all in at bar 1 rebuilds the mix. Also the one-shot kit for a sampler, with each file named by its MIDI note, plus `hits.mid`, a reference mix, and a README with the tempo, key and **every prompt used**, so you can generate more in the same style |

The MIDI file (**Download MIDI** in the Studio includes your edits):

| MIDI track | What's on it |
|---|---|
| Dancer hits | Every move the dancer hits, exactly when it lands, on a General MIDI drum map (drops on the kick, arm strikes on the snare, turns on a crash). Velocity is how hard the move hits, and each note is named after its move |
| Dancer hits (on the grid) | The same, snapped to the song's 16th notes |
| Sound effects (Kit) | The sound effects as placed: one note per kit sound from C3, with velocity from the clip's volume |
| Style beats / Fills / Your sounds | One note per clip, as long as the clip, to trigger your own loops on the same arrangement |

It carries the tempo, 4/4, and a marker at each style section. 0:00 is the start of the video, so
it lines up with the exported audio. The MIDI holds the dance's rhythm and the placed sounds, not
the notes of the generated music (Stable Audio generates audio).

---

## Walkthrough

1. **Upload a video.** For best results use one dancer, full body in frame and a steady camera.
   The analysis starts on its own. The timeline shows the hits, freezes and style sections, and the
   summary names the style and how sure the app is about it.
2. **Check the Dance style.** If it's wrong, pick the right one and the music follows. Add **Music
   notes** if you have a direction (*"dark and cinematic, heavy 808s"*).
3. **Choose the Soundtrack.** *Edit my song* restyles and accents your song. *New track from the
   dance* writes an original track on its tempo and beats.
4. **Choose Parts to edit**, for example `0:15-0:45, 1:20-1:50`, or **Edit whole video**.
5. **Optional: set the Rhythm guide** to the dancer's hits or your own recorded rhythm.
6. **Generate draft.** Listen, and read the report: it explains every sound and mix decision.
7. **Open the Studio** to adjust, re-prompt and add sounds.
8. **Export** the mastered track and video, the MIDI, or the full DAW package.

Under **Generation settings** and **Mix & master** you can set which hits get a sound and how
many, how loud they are, what happens on freezes, the stem levels and the loudness target.

---

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your key in STABILITY_API_KEY
python main.py              # open http://127.0.0.1:7860
```

You don't need to install ffmpeg separately: `imageio-ffmpeg` bundles it. The pose model downloads
to `models/` the first time you analyse a video.

**No key, or saving credits?** Choose **Sound source → Offline demo sounds**. The whole pipeline
runs with synthesised drums, so you can try every feature for free.

**Cost.** Each new Stable Audio generation is 8 credits ($0.08). The app shows an estimate before
you generate and the actual spend afterwards. Every request is cached, so re-running with the same
settings and **Seed** is free. Change the seed to re-roll the sounds.

**Command line** (no UI):

```powershell
python -m dancetrack.cli dance.mp4 --offline                     # style detected from the dance
python -m dancetrack.cli dance.mp4 --sections "0:42-1:05" --prompt "dark, cinematic"
python -m dancetrack.cli dance.mp4 --style breaking --offline    # override the detection
```

---

## Known limits

- **Style detection is good but not perfect.** On dancers it never trained on, it gets 75% right
  (every style 71–82%). On a harder set of 78 real-world clips it averages 61%. **Vogue is the weak
  spot**: it got 0 of 27 vogue clips right, because there's very little varied vogue footage to
  train on. Below 60% confidence the app says it's unsure, and you can override the style at any
  time.
- **Copyrighted songs.** Stability refuses copyrighted audio for inpainting (refused requests cost
  nothing). The app remembers the refusal for that song and switches to **New track from the
  dance**. Being accepted isn't a rights check: you still need the rights to any song you upload.
- **One dancer works best.** With several people in frame, the pose tracker can jump between them.
  The app detects those jumps and ignores the fake hits they cause, but a single, clearly visible
  dancer gives the cleanest hits.
- **Stem separation is slow the first time.** On a CPU it takes about as long as the song, then
  it's cached.
- **Voice sketches aren't retuned.** If a sung tune seems to be in a different key from the song,
  the app warns you instead of changing it.

## Demo tips

- Pre-generate your demo once before presenting. After that it's served from the cache, so it plays
  instantly and costs nothing.
- For the strongest before and after, use a royalty-free track with **inpainting** on, and play the
  original and the edit one after the other.
- With a song that isn't royalty-free, pick **New track from the dance** and play the original next
  to the new track: the hits land on both.

---

## Under the hood

For developers and anyone who wants the details.

<details>
<summary><b>Pipeline and code map</b></summary>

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
| Pose tracking, hit and freeze detection, movement features | [dancetrack/motion.py](dancetrack/motion.py) |
| Tempo, beats, onsets, quiet stretches, beat-matching generated loops | [dancetrack/music.py](dancetrack/music.py) |
| Dance styles: movement signatures, sound vocabulary, the music each style is danced to | [dancetrack/styles.py](dancetrack/styles.py) |
| Recognising the dance style | [dancetrack/style_detect.py](dancetrack/style_detect.py), [dancetrack/style_model.py](dancetrack/style_model.py) |
| AI listening: genre / mood / instrument tags (CLAP) | [dancetrack/listening.py](dancetrack/listening.py) |
| Measured context: key, parts, energy, drum groove; what each move is | [dancetrack/context.py](dancetrack/context.py) |
| Prompt writing, per video | [dancetrack/prompt_writer.py](dancetrack/prompt_writer.py) |
| The prompt formula | [dancetrack/prompt_formula.py](dancetrack/prompt_formula.py) |
| Which moves get a sound | [dancetrack/accents.py](dancetrack/accents.py) |
| Section parsing and auto-suggested style sections | [dancetrack/sections.py](dancetrack/sections.py) |
| Rhythm guide (audio-to-audio from the dancer's hits or a recording) | [dancetrack/rhythm_guide.py](dancetrack/rhythm_guide.py) |
| Voice sketch | [dancetrack/voice_sketch.py](dancetrack/voice_sketch.py) |
| Stable Audio 3 API client (async submit/poll, disk cache) | [dancetrack/stable_audio.py](dancetrack/stable_audio.py) |
| Generation backends (Stability API, offline synth) | [dancetrack/backends.py](dancetrack/backends.py) |
| Source separation (Demucs htdemucs, cached stems) | [dancetrack/stems.py](dancetrack/stems.py) |
| Auto-mixer | [dancetrack/automix.py](dancetrack/automix.py) |
| One-shot trimming, per-stem levels, layering | [dancetrack/mixer.py](dancetrack/mixer.py) |
| Blending: tone and bandwidth matching, tuning to the key | [dancetrack/blend.py](dancetrack/blend.py) |
| Mastering: LUFS loudness, true-peak limiter | [dancetrack/mastering.py](dancetrack/mastering.py) |
| Studio timeline and Create panel | [dancetrack/studio.py](dancetrack/studio.py), [dancetrack/studio_ui.js](dancetrack/studio_ui.js) |
| MIDI and DAW export | [dancetrack/daw_export.py](dancetrack/daw_export.py) |
| Orchestration: `analyze()` and `generate()` | [dancetrack/pipeline.py](dancetrack/pipeline.py) |
| Gradio UI | [main.py](main.py) |

</details>

<details>
<summary><b>How the prompts are written</b></summary>

There are no canned prompts. Every Stable Audio prompt is written for the video in front of it,
from what the app measures:

- **The song.** Tempo, key, loudness, brightness, how busy the drums are, the level of each
  separated part (including whether there's a lead vocal), and CLAP's genre, mood and instrument
  guesses with a probability for each.
- **The dancer.** Each move that gets a sound, with how hard it hits, how fast the dancer came into
  it and how long they hold it. Each style section gets its energy, how staccato or flowing it is,
  which part of the body leads, and how much is floorwork.

Both prompt writers (the built-in one, and Claude when an Anthropic key is set) fill in the same
parts, and [prompt_formula.py](dancetrack/prompt_formula.py) assembles them in the order
[Stability's Stable Audio 3 prompt guide](https://stability.ai/guides/stable-audio-3-prompt-guide)
recommends:

```
TrackType: <Music | Instrument | SFX>, a <genre> <subject> with a <influence> influence,
<instruments>, <rhythm>, <mood>, <arrangement>, <production>, in <key>, <tempo> BPM
```

| Part | What goes in it |
|---|---|
| `TrackType` | `Music` for a full track, `Instrument` for a drums-only beat or fill, `SFX` for a one-shot |
| Genre | One genre: the song's when CLAP is fairly sure (0.3 or more), else the dance style's |
| Influence | At most one: whichever of the song's and the dance's genres isn't leading, or an era with no song |
| Instruments | At most six, most important first, no duplicates |
| Rhythm | Over a song, its measured groove (*"four-on-the-floor kick, snare on two and four"*); with no song, how the section is danced |
| Mood | The dancer's energy and the song's mood |
| Arrangement | How busy the drums are, *"building"* where it builds; for a one-shot, its envelope (*"clean attack, dry, very fast decay"*) |
| Production | Over a song, its brightness; with no song, the style's recording character (*"warm analog 1970s recording"*) |
| Key, tempo | Measured from the song. The key goes only on tonal parts; the tempo always goes last |

The formula deliberately leaves out stacked genres, long instrument lists, repetition and negations.
*"No vocals"* can pull vocals in, so it becomes *"instrumental"*. Prompts stay under 400
characters. A prompt you type in the Studio is kept as written, apart from adding the `TrackType`
tag and the tempo (and key) if they're missing.

Examples. Vogue over choreo1's song (remix mode):

```
TrackType: Music, a ballroom house instrumental, hard house kick, stuttering ballroom crash hits,
sharp claps, deep bass, dramatic synth stabs, syncopated hits and hard stops, hard-hitting, fierce
and dramatic, built around the groove with sparse chord stabs, building, punchy, polished club mix,
in D minor, 130 BPM
```

Waacking over an afrobeats song (drums mode, and a one-shot):

```
TrackType: Instrument, a disco drums and percussion track with an afrobeats influence, hand
claps, tambourine, syncopated percussion, straight groove, hard-hitting, epic, busy and driving,
warm, full mix, 113 BPM

TrackType: SFX, a quick disco string swoop up into a hit, disco style, a single isolated
one-shot, clean attack, dry, very fast decay, clean, punchy studio sound
```

</details>

<details>
<summary><b>Where Stable Audio 3 is used</b></summary>

1. **Sound palette (text-to-audio).** Up to three short generations, reused on every move assigned
   to them with slight pitch variations. Each clip is checked before use. If its highs keep ringing
   after the hit or it sounds harsh, it's regenerated once with another seed. Then it's cut to a
   tight one-shot (0.9 / 0.5 / 0.3 s) and set to a loudness relative to the song.
2. **Style sections (text-to-audio).** A full instrumental in the dance's style (remix and switch
   modes), or a drums-only part playing the song's groove (drums mode). In drums mode, if Stable
   Audio adds bass or chords anyway, Demucs splits the beat and only its drums are used. Sections
   danced in the same style share one generation, so they share one kit. The exact tempo of the
   song and of the beat is measured by fitting a line through their tracked beats. The beat is
   time-stretched to match, then aligned by cross-correlation so its kicks and snares land with the
   song's. With no music, it locks to a beat grid fitted to the dancer's hits.
3. **Quiet fills and music beds (text-to-audio).** A stripped-back version of the same drums for
   quiet stretches. A video with no music gets one continuous track in the dance style's music, with
   the style's drums on top where the style is danced.
4. **Rhythm guide and voice sketch (audio-to-audio).** The dancer's hits, a recorded rhythm or a
   sung idea goes in as audio, so the result keeps its timing (and melody).
5. **Inpainting (optional).** Regenerates a section inside the song itself. Stability refuses
   copyrighted audio (HTTP 422). The refusal is remembered by the song's content in
   `cache/stable_audio/refused/`, so the song isn't uploaded again, and next time **Soundtrack**
   starts on *New track from the dance*.

Every request is cached in `cache/stable_audio/`, keyed by its exact parameters.

</details>

<details>
<summary><b>Choosing hits, detecting freezes, handling several dancers</b></summary>

**Not every move gets a sound.** A dancer produces a detectable hit every few hundred
milliseconds (a 23-second vogue clip has about 60), and a sound on each one turns into noise.
[accents.py](dancetrack/accents.py) picks the moments an audience would point at. Moves are taken
strongest first, with a minimum gap counted in beats. The bar is higher inside style sections,
where the beat already carries the rhythm. A hit within ~35 ms before or 60 ms after a beat is
nudged onto it, and the big impact sound is limited to one every two bars. *Minimal*, *Balanced*
and *Busy* give about 5, 9 and 20 sounds on that clip.

**Freezes** ([motion.py](dancetrack/motion.py), `find_freezes`). A freeze is a hit the dancer stops
dead on and holds for at least 1.5 beats. "Still" is relative to the dancer, because tracker jitter
never reaches zero. Holds longer than 8 beats mid-video don't count (that's someone standing
around), unless they run to the end as a final pose. Holds where the tracker switched person are
skipped.

**Several people in frame.** MediaPipe tracks one person and sometimes jumps between dancers, which
would look like impossibly fast movement. The track is split wherever the hips jump more than ~0.6
torso lengths in a frame, single-frame glitches are filtered, and hits that rely on frames with no
pose are dropped.

**Measuring the song's groove** ([context.py](dancetrack/context.py), `drum_groove`). The separated
drum part is laid over the beat grid to read the kick (four-on-the-floor, syncopated, one and
three), the snare (two and four, half-time, syncopated), the hi-hats (16ths, 8ths, off-beat) and the
swing. Checked on synthesised house, disco, swung boom-bap, half-time trap and dembow patterns (all
five read correctly) and on real songs.

</details>

<details>
<summary><b>Style detection: training data and accuracy</b></summary>

The style is decided from the moves alone, because the app may restyle the music to fit the dance.
[style_model.py](dancetrack/style_model.py) is a classifier trained on real video. Every clip is run
through the app's own pose tracker and motion analysis, so it learns from exactly the features an
upload gives: arm vs leg share, hands near the face, torso tilt, hip height, energy, hits, forearm
spin, footwork, bounce and isolations. The training data:

- the [AIST Dance Video Database](https://aistdancedb.ongaaccel.jp): breaking, popping, hip-hop,
  house, waacking and krump by 21 professional dancers (1,123 videos, up to 3 camera angles per
  routine);
- openly licensed real clips (Wikimedia Commons, Mixkit) that add vogue, a real waacking clip and
  phone-style footage. Each is checked with the tracked skeleton drawn on, and left out
  ([eval/exclude.txt](eval/exclude.txt)) when the tracker follows someone other than the dancer.

| Held out | Right | Notes |
|---|---|---|
| 78 real clips (clips likely to show the same dancers held out together) | 61% averaged over styles | breaking 20 of 21, popping 11 of 13, hip-hop 4 of 16, **vogue 0 of 27** |
| AIST dancers it never saw | 75% | every style 71–82%; hip-hop is most often confused with breaking and house |

The hand-made movement profiles it replaced scored 35% and 25% on the same tests. They're kept in
[style_detect.py](dancetrack/style_detect.py) to put a decision into words, and decide only if no
trained model is installed. More vogue clips by different dancers (`eval/clips/vogue/`, then retrain)
would fix the weak spot.

**Waacking vs vogue.** Both are arm-led and frame the face. Waacking is told apart by its whips: the
forearms spin at about 7 rad/s on average against 4–5 for vogue. The real waacking clip is
[Waacking.ogv](https://commons.wikimedia.org/wiki/File:Waacking.ogv) (JA'KNOWS, CC BY 3.0).

**Where the style is danced most clearly.** Each style has a movement signature in
[styles.py](dancetrack/styles.py). 2-second windows are scored against the video's style, and the
windows that stand out become style sections. Every section uses the one style detected for the
whole video (or the one you pick), so it works best on a short clip of a single style.

**Retraining.** Run `python scripts/fetch_aist_videos.py` (downloads and tracks the AIST videos,
keeping only the pose tracks), then `python scripts/train_style_model.py`. We have used the AIST
Dance Video Database (https://aistdancedb.ongaaccel.jp). It is free for research once you've filled
in its application form. Any product or service built on it needs a commercial licence from AIST,
and its videos must not be redistributed.

</details>

<details>
<summary><b>Deploying (publicly available)</b></summary>

It runs on a Hugging Face Space (Gradio SDK, CPU). Hosting a Gradio Space needs a Hugging Face PRO
subscription (only static Spaces are free). One script creates or updates the Space:

```powershell
hf auth login                                            # once, with a write token
python scripts/deploy_space.py <you>/dancetrack-editor   # add --set-key to copy STABILITY_API_KEY from .env
```

It uploads only what the app needs (about 5 MB), never `.env`, `cache/`, `eval/` or the demo clips,
and adds the Space header (Python 3.13, Gradio 6.33). It uses the Hub API, so there's no git push and
no Git LFS to set up. `packages.txt` installs the Linux libraries OpenCV needs, and `requirements.txt`
pulls CPU-only PyTorch. On CPU, stem separation takes roughly the song's length, so short clips work
best.

Instead of `--set-key`, you can add `STABILITY_API_KEY` as a secret in the Space settings. Every
visitor's generations spend from that key, and hackathon keys are limited, so keep an eye on usage.
Without the secret, the Space runs in offline mode only.

</details>
