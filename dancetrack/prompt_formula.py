"""One formula for every Stable Audio prompt.

Stability's Stable Audio 3 prompt guide: say what kind of audio it is (the `TrackType` tag: a full
track, an isolated instrument part or a sound effect), then "start with the genre, name the main
instruments and rhythmic elements, then describe the mood, arrangement, and production character",
with the tempo as "<n> BPM". Specific beats vague: "Slow dub techno, deep sub bass, tape hiss,
118 BPM" over "electronic music".

What makes a prompt come out generic, in practice: several genres stacked together, a long list
of instruments, the same thing said twice, and negations ("no vocals"), which can pull in the very
thing they name. So a prompt here has one genre, at most one influence, at most six instruments,
nothing repeated, and nothing phrased as "no ...". Both prompt writers (built-in and Claude) fill
in a PromptParts; `compose` turns it into the text, always in the same order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TRACK_TYPES = ("Music", "Instrument", "SFX")
MAX_INSTRUMENTS = 6
MAX_CHARS = 400
_NEGATION = re.compile(r"^\s*(no|non|without|not|never|avoid|zero)\b", re.IGNORECASE)
_STOP = {"and", "with", "the", "a", "an", "of", "music", "beat", "beats", "style", "production", "record", "track"}


@dataclass
class PromptParts:
    track_type: str  # "Music" (a full track), "Instrument" (an isolated part) or "SFX" (a one-shot)
    subject: str  # what it is: "drums and percussion track", "instrumental", "hand clap one-shot"
    genre: str = ""  # one genre: "disco", "boom bap hip-hop"
    influence: str = ""  # at most one influence: the song's genre, or an era ("1970s funk")
    instruments: list[str] = field(default_factory=list)  # the main instruments and sounds, most important first
    rhythm: str = ""  # the rhythmic feel: "syncopated hits and hard stops"
    mood: str = ""  # mood and energy: "hard-hitting and confident"
    arrangement: str = ""  # "sparse and stripped-back", "building"; for a one-shot, how it starts and ends
    notes: str = ""  # the user's own music notes, if any
    production: str = ""  # production character: "warm analog 1970s recording"
    key: str = ""  # "D minor", for tonal parts
    bpm: float | None = None


def positive(text: str) -> str:
    """Drop comma-separated phrases that say what not to make ("no vocals", "without reverb").
    A dropped "no vocals" becomes "instrumental", which says the same thing the model understands."""
    kept, vocal = [], False
    for seg in (s.strip() for s in text.split(",")):
        if not seg:
            continue
        if _NEGATION.match(seg):
            vocal = vocal or "vocal" in seg.lower()
            continue
        kept.append(seg)
    if vocal and not any("instrumental" in k.lower() for k in kept):
        kept.append("instrumental")
    return ", ".join(kept)


def _article(phrase: str) -> str:
    low = phrase.lower()
    if low.startswith(("uk", "uni", "use", "eu", "one")):  # said "you-", "yoo-", "wun": "a UK garage influence"
        return "a"
    return "an" if low[:1] in "aeiou" else "a"


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def same_genre(a: str, b: str) -> bool:
    """'boom bap hip hop' and 'boom bap hip-hop' (or 'hip hop') are the same genre for an influence."""
    return bool(_words(a) & _words(b))


def _noun(phrase: str) -> str:
    """The thing an instrument phrase names, for spotting repeats: 'crisp hand claps' -> 'clap'."""
    words = re.findall(r"[a-z0-9-]+", phrase.lower())
    last = words[-1] if words else ""
    return last[:-1] if last.endswith("s") and not last.endswith("ss") else last


_KIT = {"kick", "snare", "clap", "hi-hat", "hat", "cymbal", "tom", "rimshot", "shaker", "tambourine", "conga"}


def _dedupe(items: list[str]) -> list[str]:
    """Each instrument once. Two phrases for the same drum-kit piece ("hand claps", "crisp claps") are
    a repeat; two guitars or basses ("funky bass guitar", "wah guitar") are different instruments."""
    out, seen = [], set()
    for item in (positive(i) for i in items):
        noun = _noun(item)
        mark = noun if noun in _KIT else item.lower()
        if item and mark not in seen:
            out.append(item)
            seen.add(mark)
    return out[:MAX_INSTRUMENTS]


def compose(p: PromptParts) -> str:
    """The prompt, in the guide's order: type, genre (and influence), instruments, rhythm, mood,
    arrangement, production, key, tempo."""
    track_type = p.track_type if p.track_type in TRACK_TYPES else "Music"
    genre, subject = positive(p.genre).strip(), positive(p.subject).strip()
    influence = positive(p.influence).strip()
    if track_type == "SFX":  # a one-shot: the sound itself leads, the genre is its context
        what = f"{_article(subject)} {subject}" if subject else "a one-shot"
        if genre:
            what += f", {genre} style"
    else:
        what = " ".join(x for x in (genre, subject) if x) or "instrumental"
        what = f"{_article(what)} {what}"
        if influence and not same_genre(influence, genre):
            what += f" with {_article(influence)} {influence} influence"
    parts = [f"TrackType: {track_type}", what, *_dedupe(p.instruments),
             positive(p.rhythm), positive(p.mood), positive(p.arrangement), positive(p.notes), positive(p.production)]
    text = ", ".join(x.strip() for x in parts if x and x.strip())
    # Key and tempo always survive the length cap: a long description is cut, never the timing or tuning.
    tail = (f", in {p.key}" if p.key else "") + (f", {p.bpm:.0f} BPM" if p.bpm else "")
    return text[: MAX_CHARS - len(tail)].rstrip(", ") + tail


def tidy_free_text(prompt: str, track_type: str, bpm: float | None = None, key: str | None = None) -> str:
    """A prompt someone typed (in the studio): kept as written, with the guide's parts it lacks
    added. The TrackType tag in front, any "no ..." phrases dropped, the tempo at the end."""
    text = positive(" ".join(prompt.split()))
    if not re.match(r"\s*TrackType\s*:", text, re.IGNORECASE):
        text = f"TrackType: {track_type}, {text}" if text else f"TrackType: {track_type}"
    if key and track_type == "Music" and key.lower() not in text.lower():
        text += f", in {key}"
    if bpm and not re.search(r"\d+(\.\d+)?\s*BPM", text, re.IGNORECASE):
        text += f", {bpm:.0f} BPM"
    return text[:MAX_CHARS]
