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
"""

from __future__ import annotations

from dataclasses import dataclass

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
    music: str = ""  # the beat this style is danced to, as a short Stable Audio descriptor


PRESETS: dict[str, Style] = {
    s.key: s
    for s in [
        Style(
            key="vogue",
            name="Vogue / Ballroom",
            culture="ballroom scene: house and ballroom beats, sharp claps, dramatic dips and duckwalks",
            signature={"arm_ratio": 1.0, "hands_head": 1.2, "hit_rate": 0.6, "low_hips": 0.4},
            music="vogue ballroom house beat, sharp claps, dramatic drops",
        ),
        Style(
            key="hiphop",
            name="Hip-hop",
            culture="hip-hop: boom bap and modern hip-hop drums, head-nodding groove",
            signature={"energy": 0.6, "hit_rate": 0.8, "leg_ratio": 0.3},
            music="hip-hop beat, punchy boom bap drums, head-nodding groove",
        ),
        Style(
            key="krump",
            name="Krump",
            culture="krump: hard, aggressive beats, heavy distorted 808s, chest pops and stomps",
            signature={"energy": 1.2, "arm_ratio": 0.5, "sharpness": 0.6},
            music="hard aggressive krump beat, heavy distorted 808s, stomping drums",
        ),
        Style(
            key="breaking",
            name="Breaking",
            culture="breaking: funk and soul breakbeats, drum breaks, b-boy cyphers",
            signature={"tilt": 1.2, "low_hips": 1.0, "leg_ratio": 0.4},
            music="funk breakbeat, b-boy drum break, chopped funky drums",
        ),
        Style(
            key="popping",
            name="Popping / Animation",
            culture="popping: electro-funk, robotic synths, tight claps, precise hits",
            signature={"hit_rate": 1.2, "calm": 0.6, "sharpness": 0.5},
            music="electro-funk beat, robotic synths, tight claps, precise hits",
        ),
        Style(
            key="house",
            name="House",
            culture="house dance: four-on-the-floor house grooves, footwork-driven",
            signature={"leg_ratio": 1.2, "energy": 0.6},
            music="four-on-the-floor house groove, shuffling hi-hats, deep bass",
        ),
        Style(
            key="waacking",
            name="Waacking",
            culture="waacking: born in 1970s LA disco clubs; disco, funk and soul, lush strings and brass stabs, "
                    "four-on-the-floor, arm whips and poses on the accents",
            signature={"arm_spin": 1.3, "arm_ratio": 0.8, "energy": 0.5, "hands_head": 0.3},
            music="1970s disco funk groove, four-on-the-floor kick, funky slap bass, disco string stabs, brass hits, "
                  "hand claps",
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
                 signature={"energy": 0.6, "hit_rate": 0.8, "sharpness": 0.4})


def role_for_strength(strength: float) -> str:
    if strength >= 0.7:
        return "impact"
    if strength >= 0.4:
        return "accent"
    return "tick"
