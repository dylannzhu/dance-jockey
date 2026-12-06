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
| The prompt formula: part order, one genre, no negations | [dancetrack/prompt_formula.py](dancetrack/prompt_formula.py) |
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

There are no canned prompts. Every Stable Audio prompt is written for the video in front of it,
from what the app measures, and laid out in the order Stability's prompt guide recommends (see
*The prompt formula* below):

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
how the dancer moves there, and a fill groove.

Sound effects come from the dance's own culture. Each style has a sound vocabulary
([styles.py](dancetrack/styles.py)) with a one-shot for each kind of move, and a separate sound for
freezes (a hit held for 0.6 s or more):

| Style | Example sounds |
|---|---|
| Hip-hop | vinyl scratch on a turn, boom-bap snare crack on an arm strike, 808 boom on a drop, record stop on a freeze |
| Breaking | breakbeat kicks and funk snares, a scratch into a record stop on a freeze |
| Waacking | disco string stabs and brass hits on the arm whips |
| Popping | robotic electro zaps |
| Vogue | sharp ballroom claps |

The writer starts from that vocabulary and fits each sound to the song's genre, and to its key
when the sound is tonal. A hip-hop routine to a hip-hop song gets hip-hop hits that sit in that
production. Every prompt can be rewritten and re-generated clip by clip in the **Studio** tab.

### MIDI for producers

Every generated track comes with a MIDI file (under the result, and **Download MIDI** in the Studio
to include your edits), to remix the dance with your own sounds:

| MIDI track | What's on it |
|---|---|
| Dancer hits | every move the dancer hits, exactly when it lands, on a General MIDI drum map (drops on the kick, arm strikes on the snare, turns on a crash); velocity = how hard it hits; each note named with its move |
| Dancer hits (on the grid) | the same, snapped to the song's 16th notes |
| Sound effects (Kit) | the sound effects as placed (one note per kit sound from C3, velocity from the clip's volume) |
| Style beats / Fills / Your sounds (clips) | one note per clip, as long as the clip, to trigger your own loops on the same arrangement |

It carries the tempo, 4/4 and a marker at each style section; 0:00 is the start of the video, so it
lines up with the exported audio. **Export for DAW** adds the stems and the kit's samples.

### Style sections: the song switches to the dance's style

Where a style is danced, the song turns into that style, the way a crew's show edit does it: a
hip-hop song becomes a ballroom track while they vogue, then hands back to the original. Over a
song there are three section modes (`GenerateSettings.section_mode`):

| Mode | What happens in a style section |
|---|---|
| `remix` (default) | The song's vocal carries on over a full instrumental in the dance's style, in the song's key and tempo. The song's own drums, bass and chords are muted there. This is how ballroom remixes of pop songs work: same vocal, new genre underneath |
| `switch` | The same, and the vocal goes too, for a full switch to the dance's music |
| `drums` | The song plays on and only its drums are swapped, for drums that follow its groove (below) |

A remix is a full instrumental (`TrackType: Music`) in the section's dance style: its genre, its
instruments and its production, at the song's tempo and in its key so the kept vocal sits on it.
When the vocal stays, it's built around the groove with sparse chords, so the vocal has room. It
keeps its own sound (it isn't shaped towards the song's drums), comes in on a bar line, hands back
at the end of a bar, and is levelled to the song so nothing jumps. Example, vogue to choreo1's song:

```
TrackType: Music, a ballroom house instrumental, hard house kick, stuttering ballroom crash hits,
sharp claps, deep bass, dramatic synth stabs, syncopated hits and hard stops, hard-hitting, fierce
and dramatic, built around the groove with sparse chord stabs, building, punchy, polished club mix,
in D minor, 130 BPM
```

If the song can't be split into parts, a remix replaces the whole song in its sections, vocal
included. A video with no music is scored instead (see *Quiet fills* below).

#### `drums` mode: beats that follow the song's groove

In `drums` mode, and for the quiet fills, a beat is drums only, so the song's own bass, chords and
vocal carry on, and it plays **the song's own groove**. The app measures where the song's drums
hit, from the separated drum part laid over its beat grid
([context.py](dancetrack/context.py), `drum_groove`):

- **Kick:** on every beat (four-on-the-floor), syncopated, or on one and three.
- **Snare or clap:** on two and four, half-time, or syncopated percussion between the beats.
- **Hi-hats:** sixteenths, eighths, or off-beat only.
- **Feel:** swung or straight, from how late the off-beat notes land.

Those words become the beat's rhythm. Its mix follows the song's brightness, and its extra
percussion is whatever the AI listening hears in the song, such as congas or claps. The dance
comes in as the influence, plus one or two of its signature touches (Vogue's snapping claps,
waacking's tambourine), and the dancer's energy sets the mood. Example, breaking to a breakbeat
song:

```
TrackType: Instrument, a funk breakbeat drums and percussion track with a latin pop influence,
congas, hand claps, chopped b-boy drum break, crisp snare with ghost notes, syncopated kick, snare
on two and four, syncopated percussion, steady eighth-note hi-hats, straight groove, ...
```

The song's genre comes from AI listening (CLAP). It only leads the prompt when CLAP is fairly
sure (0.3 or more). Its guesses are often unsure and lean towards a few labels whatever the song,
so otherwise the dance's genre stays the base and the song's genre is the influence. The measured
groove is used either way. With no song, the dance leads: its genre, its kit and the dancer's feel.

The groove reading was checked on synthesised house, disco, boom-bap (swung), trap (half-time)
and dembow patterns, where it reads all five correctly, and on real songs.

### The prompt formula

Both prompt writers (built-in, and Claude when an Anthropic key is set) fill in the same parts,
and [prompt_formula.py](dancetrack/prompt_formula.py) puts them together in one fixed order, taken
from [Stability's Stable Audio 3 prompt guide](https://stability.ai/guides/stable-audio-3-prompt-guide):

```
TrackType: <Music | Instrument | SFX>, a <genre> <subject> with a <influence> influence,
<instruments>, <rhythm>, <mood>, <arrangement>, <production>, in <key>, <tempo> BPM
```

| Part | What goes in it |
|---|---|
| `TrackType` | `Music` for a full track (a remix section, or the music bed under a silent video), `Instrument` for a drums-only beat or fill, `SFX` for a one-shot |
| Genre | One genre: the song's when the AI listening is sure of it, else the dance style's (*"boom bap hip-hop"*, *"disco"*) |
| Influence | At most one: whichever of the song's and the dance's genres isn't leading, or an era (*"1970s funk"*) with no song. Left out when it's the same genre |
| Instruments | At most six, most important first, each once (*"hand claps"* and *"crisp claps"* count as the same thing) |
| Rhythm | Over a song, the song's measured groove (*"four-on-the-floor kick, snare on two and four"*); with no song, how the section is danced (*"syncopated hits and hard stops"*) |
| Mood | The dancer's energy and the song's mood (*"hard-hitting, epic"*) |
| Arrangement | How busy the song's drums are there, and *"building"* where it builds; *"sparse and stripped-back"* for a fill; for a one-shot, how it starts and ends (*"clean attack, dry, very fast decay"*) |
| Production | Over a song, its brightness (*"warm, full mix"*); with no song, the style's recording character (*"warm analog 1970s recording"*) |
| Key, tempo | Measured from the song. The key only goes on tonal parts; the tempo always goes last, as *"N BPM"* |

What it leaves out on purpose:
- stacked genres,
- long instrument lists,
- anything said twice,
- negations. *"No vocals"* can pull in vocals, so it becomes *"instrumental"*, and other *"no ..."*
  phrases are dropped.

Prompts stay under 400 characters. A prompt typed in the Studio is kept as written; it gets the
`TrackType` tag, the tempo (and the key on a full track) if it lacks them, and loses its *"no ..."*
phrases.

Examples from a waacking routine to an afrobeats song:

```
TrackType: Instrument, a disco drums and percussion track with an afrobeats influence, hand
claps, tambourine, syncopated percussion, straight groove, hard-hitting, epic, busy and driving,
warm, full mix, 113 BPM

TrackType: SFX, a quick disco string swoop up into a hit, disco style, a single isolated
one-shot, clean attack, dry, very fast decay, clean, punchy studio sound
```

### Where Stable Audio 3 is used

1. **Sound palette (text-to-audio).** Up to three short generations, one per sound in the palette
   (heavy, medium or light), reused on every move assigned to it with slight pitch variations.
   Each clip is checked before use: if its high frequencies keep ringing after the hit (a
   cymbal-like wash) or it's harsh, it's generated once more with another seed. It's then cut to a
   tight one-shot (0.9 / 0.5 / 0.3 s) and set to a loudness relative to the song.
2. **Style sections (text-to-audio).** For each style section, by default a full instrumental in
   the dance's style that the song switches to, with the song's vocal kept on top (see *Style
   sections* above). In `drums` mode, a drums-and-percussion part that plays the song's own groove
   instead: the song's bass line, chords, melody and vocal keep playing under it and only its drums
   give way; when Stable Audio adds a bass line or chords anyway (half of our test generations
   did), Demucs splits the beat and only its drums are used. Sections danced in the same style
   share one generation, so they share one kit, and a style that comes back costs nothing more.
   The song's and the generated beat's exact tempos are measured by fitting a line
   through their tracked beats (librosa's own tempo value is rounded enough to drift ~100 ms within a
   few bars). The beat is time-stretched to match, then slid against the song's rhythm
   (cross-correlation) so its kicks and snares land with the song's. With no music, it locks to a beat
   grid fitted to the dancer's hits. The original track is lowered under it.
3. **Quiet fills (text-to-audio).** A stripped-back version of the same drums for stretches where
   the music drops out but the dancer keeps moving, so the style sections still stand out. A video
   with no music gets one continuous generated track in the dance style's music (*"TrackType:
   Music"*), and the style's drums drop in on top of it where the style is danced.
4. **Inpainting (optional).** Regenerates the section *inside the song itself* in the new style.
   Stability refuses copyrighted audio (HTTP 422), so this only works with royalty-free or your own
   tracks. If it's refused, the app falls back to separately generated music and says so in a
   warning at the top of the report. The refusal is remembered for that song (by its content, in
   `cache/stable_audio/refused/`), so it isn't uploaded again, and the estimate shown before
   generating warns that inpainting won't work with it. Refused requests cost no credits. Being
   accepted isn't a rights check: you still need the rights to the song.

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

### Freezes stop the music

In a crew's show mix, the music cuts out when the dancers hit a freeze and slams back in when they
move. **When the dancer freezes** does that edit automatically, so the dancer's body controls the
track itself and not only the sounds on top of it:
- *Music plays on* (default) leaves the song alone.
- *Music cuts out* lets the hit land, then drops the music 40 ms later.
- *Tape stop* winds the music down from the hit, slower and lower, like a turntable losing power.

The music keeps running underneath while it's silent, so it comes back exactly where the dance is.
Only the music stops: the song and the generated beats. Sound effects still play, so a hit lands
into the silence. Studio previews and exports keep the cuts.

A freeze is a hit the dancer stops dead on and holds for at least 1.5 beats
(`find_freezes` in [motion.py](dancetrack/motion.py)):
- **Stillness is relative to the dancer.** Pose-tracker jitter never lets the measured speed reach
  zero, so "still" means slower than a quarter of the dancer's fast moves, or slower than they move
  a quarter of the time, whichever is higher.
- **Shorter holds don't count.** They're usually poses the dancer moves through, and cutting the
  music on each would chop the song up.
- **A hold longer than 8 beats isn't a freeze mid-video,** unless it runs to the end of the video
  as a final pose. It's someone standing around.
- **Tracker switches are skipped.** If the tracker switches person during a hold, it may be
  following a bystander standing still, so that hold is skipped.

Freezes show as hatched bands on the timeline, and the plan lists them before you generate.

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
- The new beat is drums only, so the bass line stays (1–3 dB lower to make room for the new
  kick), and the chords and melody stay as they are.

Sound effects duck everything except the vocal. The report lists every decision with its reason.
You can switch to **Manual levels** for vocals, drums, bass and other.

The mixer only ever adds the *difference* a level change makes, so audio outside the sections, and
everything outside **Parts to edit**, stays bit-for-bit identical to the original.

### Making generated audio sound like part of the song

Stable Audio renders bright, full-band, studio-clean audio, and each generation sounds like its own
record. Laid straight onto a phone-recorded song, it stands out. Each generated part is fitted to
the song, and every part is fitted to the same target, so they also match each other:

- **Same sound.** Beats and fills stand in for the song's drums, so they're EQ'd towards the
  long-term spectrum of the song's own drums (third-octave bands, linear-phase so nothing smears),
  and cut off where the song's own audio stops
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
- **Same production.** Sections danced in the same style play one generation, so they share one
  kit. The fill is a stripped-back version of the same drums.

Checked on real cached Stable Audio generations over two clips:
- the steps in loudness where a beat comes in or hands back went from as much as −2.1 / +1.3 dB to
  within about ±1 dB (worst −1.2 dB),
- every beat starts exactly on a bar line,
- no clicks at the edges,
- beats sound like the song to within 2–4 dB across the spectrum (they were up to 13 dB too bright),
  and like each other to within 2–4.5 dB.

The report's *Blending* line says what was done for each video.

### Stage-ready output

- Stable Audio is asked for lossless WAV, and every prompt names its production character
  (*"warm analog 1970s recording"*, *"clean, punchy studio sound"*) alongside the per-video
  description.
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

**Which style is it?** Decided from the moves alone. The music plays no part, because the app may
restyle the music to fit the dance. [style_model.py](dancetrack/style_model.py) is a classifier
trained on real video, every clip run through the app's own pose tracker and motion analysis, so it
learns from exactly the features an upload gives (arm vs leg share, hands near the face, torso tilt,
hip height, energy, hits, forearm spin, footwork, bounce, isolations):

- the [AIST Dance Video Database](https://aistdancedb.ongaaccel.jp): breaking, popping, hip-hop,
  house, waacking and krump by 21 professional dancers, filmed by real cameras (1,123 videos: up to 3 camera angles per routine);
- openly licensed real clips (Wikimedia Commons, Mixkit) that add vogue, a real waacking clip and
  phone-style footage. Each is checked with the tracked skeleton drawn on, and left out
  ([eval/exclude.txt](eval/exclude.txt)) when the tracker follows someone other than the dancer.

The summary shows the style, how sure it is, the movement that sets it apart, and the runner-up.
[style_detect.py](dancetrack/style_detect.py) also keeps hand-made *movement profiles* per style:
they put a decision into words, and decide only if no trained model is installed.

Retrain with `python scripts/fetch_aist_videos.py` (downloads and tracks the AIST videos, keeping
only the pose tracks) then `python scripts/train_style_model.py`. We have used the AIST Dance Video
Database (https://aistdancedb.ongaaccel.jp). It is free for research once you've filled in its
application form; any product or service built on it needs a commercial licence from AIST, and
its videos must not be redistributed.

**Waacking** is told apart from vogue (both are arm-led and frame the face) by its whips: the
forearms spin round fast, about 7 radians per second on average over a waacking clip against 4-5
for vogue. The trained model learns waacking from 159 AIST videos and one real clip,
[Waacking.ogv](https://commons.wikimedia.org/wiki/File:Waacking.ogv) (JA'KNOWS, CC BY 3.0), which also
calibrates its profile; more waacking footage would make both more reliable. Its beat is 1970s disco
and funk: four-on-the-floor, slap bass, string and brass stabs, claps.

**How accurate is it?** Measured only on dances the model never trained on:

| Held out | Right | Notes |
|---|---|---|
| 78 real clips (clips likely to show the same dancers held out together) | 61% averaged over styles | breaking 20 of 21, popping 11 of 13, hip-hop 4 of 16, **vogue 0 of 27** (taken for waacking, breaking or krump) |
| AIST dancers it never saw | 75% | every style 71-82%; hip-hop is most often confused (with breaking and house) |

The hand-made profiles it replaced scored 35% averaged over styles on the first 35 of these clips, and
25% on AIST. Vogue is the weak spot: AIST has none, and every real vogue clip comes from a handful of
battle videos, so the model hasn't seen enough different vogue dancers to recognise a new one. More
vogue clips by different dancers (`eval/clips/vogue/`, then retrain) is what would fix it. Below 60%
confidence the app says it's unsure and asks you to check the **Dance style** pick.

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

It runs on a Hugging Face Space (Gradio SDK, CPU). Hosting a Gradio Space needs a Hugging Face PRO
subscription (only static Spaces are free). One script creates or updates the Space:

```powershell
hf auth login                                            # once, with a write token
python scripts/deploy_space.py <you>/dancetrack-editor   # add --set-key to copy STABILITY_API_KEY from .env
```

It uploads only what the app needs (about 5 MB), never `.env`, `cache/`, `eval/` or the demo clips,
and adds the Space header (Python 3.13, Gradio 6.33). It uses the Hub API, so there's no git push and
no Git LFS to set up. `packages.txt` installs the Linux libraries OpenCV needs, and `requirements.txt`
pulls CPU-only PyTorch. The free tier is CPU only: stem separation takes roughly the song's length, so
short clips work best.

Instead of `--set-key`, you can add `STABILITY_API_KEY` as a secret in the Space settings. Every visitor's generations spend from that key, and
hackathon keys are limited, so keep an eye on usage. Without the secret, the Space runs in offline mode only.
