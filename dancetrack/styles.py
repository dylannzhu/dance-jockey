"""Dance styles: what each style looks like (to suggest where it's danced) and a note on its
musical culture (context for the prompt writer). There are no prompt templates here: prompts
are written per video from what's measured in it (see context.py and prompt_writer.py).

Signature keys are features from motion.window_features():
  arm_ratio / leg_ratio  share of movement in the arms vs. legs
  hands_head             hands framing the face (vogue hands)
  tilt / low_hips        torso tilted / hips low (floorwork, dips)
  energy / calm          overall movement speed (or its opposite)
  hit_rate / sharpness   how many hits, and how hard they are
  arm_spin               how fast the forearms rotate (waacking whips)

`drums` is the style's drums and percussion on their own. Over a song, a style beat is only that:
the song keeps its own bass, chords and melody, so nothing the beat adds can clash with them.

`sounds` is the style's sound vocabulary: for each kind of move (as context.describe_hit names
them, plus "freeze" for a held pose), a one-shot idiomatic to the dance's culture. A hip-hop
dancer's turn gets a vinyl scratch and a freeze a record stop; a waacker's arm whip a disco string
stab. The prompt writers start from it and fit it to the song (its genre and key).
"""

from __future__ import annotations

from dataclasses import dataclass, field

ROLES = ("impact", "accent", "tick")  # strong, medium, light hits

# How each weight of generated sound is requested, cut and levelled.
#   duration: seconds asked of Stable Audio; max_len: one-shots are cut to this (no ringing tails);
#   offset_db: loudness relative to the song; role: hit class used for the sound check and the timeline
SOUND_WEIGHTS: dict[str, dict] = {
    "heavy": {"duration": 2.0, "max_len": 0.9, "offset_db": 0.0, "role": "impact"},
    "medium": {"duration": 1.5, "max_len": 0.5, "offset_db": -2.0, "role": "accent"},
    "light": {"duration": 1.0, "max_len": 0.3, "offset_db": -5.0, "role": "tick"},
}
WEIGHT_FOR_ROLE = {v["role"]: k for k, v in SOUND_WEIGHTS.items()}


@dataclass(frozen=True)
class Style:
    key: str
    name: str
    culture: str  # what this dance is usually danced to; context for the prompt writer, not a prompt
    signature: dict[str, float]
    # The parts of a Stable Audio prompt for this style's music (see prompt_formula.py):
    genre: str = ""  # one genre: "disco"
    influence: str = ""  # an era or scene it leans on, used when there's no song to take one from
    mood: str = ""  # "glamorous and joyful"
    production: str = ""  # production character: "warm analog 1970s recording"
    music: str = ""  # the main instruments of a full track in this style, most important first
    drums: str = ""  # its drums and percussion alone: what a style beat over a song is made of
    sounds: dict[str, str] = field(default_factory=dict, hash=False, compare=False)  # move -> idiomatic one-shot


PRESETS: dict[str, Style] = {
    s.key: s
    for s in [
        Style(
            key="vogue",
            name="Vogue / Ballroom",
            culture="ballroom scene: house and ballroom beats, sharp claps, dramatic dips and duckwalks",
            signature={"arm_ratio": 1.0, "hands_head": 1.2, "hit_rate": 0.6, "low_hips": 0.4},
            genre="ballroom house",
            mood="fierce and dramatic",
            production="punchy, polished club mix",
            music="hard house kick, stuttering ballroom crash hits, sharp claps, deep bass, dramatic synth stabs",
            drums="hard house kick, sharp snapping claps, rolling snares, crash accents on the drops",
            sounds={
                "drop": "deep ballroom boom with a big sharp clap on top",
                "hands frame the face": "sharp ballroom hand clap",
                "arm snap": "crisp finger snap",
                "arm strike": "snappy ballroom clap snare",
                "arm hit": "sharp ballroom clap",
                "turn": "quick whoosh into a sharp clap",
                "jump landing": "punchy house kick",
                "stomp": "punchy house kick",
                "body hit": "punchy house kick with a clap",
                "footwork hit": "tight house rimshot",
                "hit": "sharp ballroom clap hit",
                "freeze": "short dramatic synth stab with a short tail",
            },
        ),
        Style(
            key="hiphop",
            name="Hip-hop",
            culture="hip-hop: boom bap and modern hip-hop drums, head-nodding groove",
            signature={"energy": 0.6, "hit_rate": 0.8, "leg_ratio": 0.3},
            genre="boom bap hip-hop",
            mood="confident and head-nodding",
            production="dusty, warm sample-based mix",
            music="dusty punchy kick, cracking snare, swung hi-hats, deep bass line, jazzy sampled keys",
            drums="dusty punchy kick, cracking snare, swung hi-hats, rimshots",
            sounds={
                "drop": "808 sub boom with a falling pitch",
                "jump landing": "punchy boom bap kick with 808 sub",
                "stomp": "heavy boom bap kick drum",
                "body hit": "hard 808 kick punch",
                "turn": "short vinyl record scratch",
                "arm strike": "crisp boom bap snare crack",
                "arm hit": "dusty boom bap snare hit",
                "arm snap": "tight rimshot click",
                "hands frame the face": "crisp finger snap",
                "footwork hit": "short muted kick tap",
                "leg hit": "punchy boom bap kick",
                "hit": "punchy boom bap drum hit",
                "freeze": "turntable record stop, vinyl slowing down",
            },
        ),
        Style(
            key="krump",
            name="Krump",
            culture="krump: hard, aggressive beats, heavy distorted 808s, chest pops and stomps",
            signature={"energy": 1.2, "arm_ratio": 0.5, "sharpness": 0.6},
            genre="aggressive hip-hop",
            influence="trap",
            mood="aggressive and intense",
            production="hard, saturated, loud mix",
            music="distorted punchy kick, heavy distorted 808 bass, slamming snare, dark synth stabs",
            drums="distorted punchy kick, slamming snare, layered claps, stomping toms",
            sounds={
                "drop": "massive distorted 808 boom",
                "jump landing": "heavy distorted kick stomp",
                "stomp": "heavy distorted kick stomp",
                "body hit": "hard distorted 808 chest-pop punch",
                "arm strike": "aggressive hard snare crack",
                "arm hit": "hard clap snare",
                "arm snap": "tight dry knock",
                "turn": "dark reversed whoosh into a hit",
                "hit": "hard distorted drum hit",
                "freeze": "dark sub boom with a short tail",
            },
        ),
        Style(
            key="breaking",
            name="Breaking",
            culture="breaking: funk and soul breakbeats, drum breaks, b-boy cyphers",
            signature={"tilt": 1.2, "low_hips": 1.0, "leg_ratio": 0.4},
            genre="funk breakbeat",
            influence="1970s funk",
            mood="raw and energetic",
            production="raw, punchy vinyl-sampled sound",
            music="chopped b-boy drum break, funky bass guitar, wah guitar, brass stabs",
            drums="chopped b-boy drum break, crisp snare with ghost notes, open hi-hats, punchy kick",
            sounds={
                "drop": "breakbeat kick with a low boom",
                "turn": "short vinyl record scratch",
                "freeze": "vinyl scratch into a record stop",
                "footwork hit": "tight funky snare ghost note",
                "jump landing": "punchy breakbeat kick",
                "stomp": "punchy breakbeat kick",
                "arm strike": "crisp funk snare crack",
                "arm hit": "chopped funk snare hit",
                "arm snap": "funky rimshot",
                "hands frame the face": "funk hand clap",
                "body hit": "breakbeat kick and snare hit",
                "hit": "chopped funk drum hit",
            },
        ),
        Style(
            key="popping",
            name="Popping / Animation",
            culture="popping: electro-funk, robotic synths, tight claps, precise hits",
            signature={"hit_rate": 1.2, "calm": 0.6, "sharpness": 0.5},
            genre="electro-funk",
            influence="1980s boogie",
            mood="tight, robotic and playful",
            production="crisp analog drum machine sound",
            music="808 drum machine, rubbery synth bass, robotic synth leads, bright synth chords",
            drums="tight 808 drum machine kick, crisp claps, robotic percussion, clicky hi-hats",
            sounds={
                "body hit": "punchy electro pop hit, short analog synth thump",
                "arm strike": "robotic electro snare zap",
                "arm hit": "short robotic electro zap",
                "arm snap": "tight electro click",
                "hands frame the face": "tight electro clap",
                "turn": "short robotic servo whir into a click",
                "drop": "low analog synth boom dropping in pitch",
                "jump landing": "punchy electro kick",
                "stomp": "punchy electro kick",
                "footwork hit": "short synth blip",
                "hit": "tight electro synth hit",
                "freeze": "robotic power-down sound",
            },
        ),
        Style(
            key="house",
            name="House",
            culture="house dance: four-on-the-floor house grooves, footwork-driven",
            signature={"leg_ratio": 1.2, "energy": 0.6},
            genre="house",
            mood="uplifting and hypnotic",
            production="clean, punchy club mix",
            music="four-on-the-floor kick, shuffling hi-hats, deep bass, warm piano chords",
            drums="four-on-the-floor kick, shuffling hi-hats, shaker, claps on two and four",
            sounds={
                "footwork hit": "tight house rimshot",
                "stomp": "deep four-on-the-floor house kick",
                "jump landing": "deep house kick",
                "leg hit": "punchy house kick",
                "drop": "deep house sub boom",
                "turn": "short shaker swish into a clap",
                "arm strike": "crisp house clap",
                "arm hit": "crisp house clap",
                "arm snap": "finger snap",
                "hands frame the face": "crisp house clap",
                "body hit": "punchy house kick",
                "hit": "punchy house percussion hit",
                "freeze": "short filtered house chord stab",
            },
        ),
        Style(
            key="waacking",
            name="Waacking",
            culture="waacking: born in 1970s LA disco clubs; disco, funk and soul, lush strings and brass stabs, "
                    "four-on-the-floor, arm whips and poses on the accents",
            signature={"arm_spin": 1.3, "arm_ratio": 0.8, "energy": 0.5, "hands_head": 0.3},
            genre="disco",
            influence="1970s funk",
            mood="glamorous and joyful",
            production="warm analog 1970s recording",
            music="four-on-the-floor kick, funky slap bass, lush disco strings, brass stabs, hand claps",
            drums="four-on-the-floor kick, open hi-hats, hand claps, tambourine, congas",
            sounds={
                "arm snap": "short disco string stab",
                "arm strike": "short funky brass hit",
                "arm hit": "funky brass stab",
                "hands frame the face": "disco hand clap",
                "turn": "quick disco string swoop up into a hit",
                "drop": "deep disco kick with a bass drop",
                "jump landing": "four-on-the-floor disco kick",
                "stomp": "four-on-the-floor disco kick",
                "body hit": "punchy disco kick and clap",
                "footwork hit": "muted funk guitar chank",
                "hit": "disco orchestra hit",
                "freeze": "short disco string stab with a short tail",
            },
        ),
    ]
}

CUSTOM_KEY = "custom"


def style_choices() -> list[tuple[str, str]]:
    return [(s.name, s.key) for s in PRESETS.values()] + [("Custom (describe it below)", CUSTOM_KEY)]


def get_style(key: str, extra_prompt: str = "") -> Style:
    """Return a preset, or build one from the user's own description for 'custom'."""
    if key in PRESETS:
        return PRESETS[key]
    desc = extra_prompt.strip() or "energetic dance"
    return Style(key=CUSTOM_KEY, name=desc[:40], culture=desc,
                 signature={"energy": 0.6, "hit_rate": 0.8, "sharpness": 0.4}, genre=desc[:60],
                 drums="punchy kick, crisp snare, hi-hats, percussion")


def role_for_strength(strength: float) -> str:
    if strength >= 0.7:
        return "impact"
    if strength >= 0.4:
        return "accent"
    return "tick"
