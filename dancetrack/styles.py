"""Dance style presets: the Stable Audio prompts for each style, plus a movement
signature used to suggest where in the video that style is being danced.

Signature keys are features from motion.window_features():
  arm_ratio / leg_ratio  share of movement in the arms vs. legs
  hands_head             hands framing the face (vogue hands)
  tilt / low_hips        torso tilted / hips low (floorwork, dips)
  energy / calm          overall movement speed (or its opposite)
  hit_rate / sharpness   how many hits, and how hard they are
"""

from __future__ import annotations

from dataclasses import dataclass

ROLES = ("impact", "accent", "tick")  # strong, medium, light hits
ROLE_DURATIONS = {"impact": 2.0, "accent": 1.5, "tick": 1.0}  # seconds requested from Stable Audio
_ONE_SHOT = "single isolated one-shot sample, no music, clean attack, silence after"


@dataclass(frozen=True)
class Style:
    key: str
    name: str
    sfx: dict[str, str]  # role -> sound description
    beat: str  # description of a backing beat for this style
    signature: dict[str, float]

    def sfx_prompt(self, role: str, extra: str = "") -> str:
        parts = [self.sfx[role], extra.strip(), _ONE_SHOT]
        return ", ".join(p for p in parts if p)

    def beat_prompt(self, bpm: float, extra: str = "") -> str:
        parts = [self.beat, extra.strip(), f"{bpm:.0f} BPM", "instrumental, steady tempo, loopable"]
        return ", ".join(p for p in parts if p)


PRESETS: dict[str, Style] = {
    s.key: s
    for s in [
        Style(
            key="vogue",
            name="Vogue / Ballroom",
            sfx={
                "impact": "Ballroom vogue dip impact, huge crash cymbal layered with a deep booming kick",
                "accent": "Sharp ballroom clap layered with a bright crash, vogue accent hit",
                "tick": "Crisp finger snap, short and dry",
            },
            beat=(
                "Vogue ballroom house beat, driving four-on-the-floor kick, repeated crash on the offbeat, "
                "snappy claps, chopped vocal shouts, energetic"
            ),
            signature={"arm_ratio": 1.0, "hands_head": 1.2, "hit_rate": 0.6, "low_hips": 0.4},
        ),
        Style(
            key="hiphop",
            name="Hip-hop",
            sfx={
                "impact": "Punchy boom bap kick and snare hit",
                "accent": "Short vinyl scratch stab",
                "tick": "Tight rimshot click, dry",
            },
            beat="Boom bap hip hop drum beat, dusty kick and snare, swung hi-hats, head-nodding groove",
            signature={"energy": 0.6, "hit_rate": 0.8, "leg_ratio": 0.3},
        ),
        Style(
            key="krump",
            name="Krump",
            sfx={
                "impact": "Massive distorted 808 slam with a sub drop",
                "accent": "Aggressive metallic clang impact",
                "tick": "Hard trap hi-hat hit",
            },
            beat="Hard aggressive krump beat, distorted 808 bass, pounding drums, dark and intense",
            signature={"energy": 1.2, "arm_ratio": 0.5, "sharpness": 0.6},
        ),
        Style(
            key="breaking",
            name="Breaking",
            sfx={
                "impact": "Vintage funk drum break hit, kick and crash together",
                "accent": "Short funky brass stab",
                "tick": "Crisp funk snare ghost note",
            },
            beat="Classic funk breakbeat for b-boy breaking, punchy drum break, funky bassline, horn stabs",
            signature={"tilt": 1.2, "low_hips": 1.0, "leg_ratio": 0.4},
        ),
        Style(
            key="popping",
            name="Popping / Animation",
            sfx={
                "impact": "Robotic electro zap impact, synthetic and punchy",
                "accent": "Short glitchy digital blip",
                "tick": "Tiny mechanical click",
            },
            beat="Electro funk beat for popping, robotic synth bass, tight 808 claps, vocoder accents",
            signature={"hit_rate": 1.2, "calm": 0.6, "sharpness": 0.5},
        ),
        Style(
            key="house",
            name="House",
            sfx={
                "impact": "Deep house kick with an open hi-hat",
                "accent": "Bright house clap with a short reverb",
                "tick": "Crisp shaker hit",
            },
            beat="Groovy deep house beat, four-on-the-floor kick, shuffled hi-hats, warm bassline",
            signature={"leg_ratio": 1.2, "energy": 0.6},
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
    return Style(
        key=CUSTOM_KEY,
        name=desc[:40],
        sfx={
            "impact": f"Big {desc} impact hit",
            "accent": f"Short {desc} accent hit",
            "tick": f"Light {desc} percussion tick",
        },
        beat=f"{desc} beat",
        signature={"energy": 0.6, "hit_rate": 0.8, "sharpness": 0.4},
    )


def prompt_extra(style: Style, extra_prompt: str) -> str:
    """Extra prompt text to append; custom styles already contain it."""
    return "" if style.key == CUSTOM_KEY else extra_prompt


def role_for_strength(strength: float) -> str:
    if strength >= 0.7:
        return "impact"
    if strength >= 0.4:
        return "accent"
    return "tick"
