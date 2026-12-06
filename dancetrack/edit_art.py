"""Artwork for the Edit page: the film-set screen around the dance video and the four little props
that stand in for the Stable Audio settings (disco ball, DJ booth, mixing desk, editing laptop).

Only markup lives here. edit_page.js wires the props to the real Gradio inputs, so the values and
events that reach Python are the same as before.
"""

INK = "#141014"
CREAM = "#f2ebdf"
PINK = "#d15aa7"
GREEN = "#5ad184"
YELLOW = "#f6d25a"
BLUE = "#7fb2ff"
LILAC = "#b9a4ff"


def _disco_tiles() -> str:
    palette = ["#eae6f3", "#c9d6f0", "#f6c4e2", "#ffffff", "#b6bfd9", "#d6f3e3", "#a8b2cc"]
    tile, rows, cols = 14, 11, 18
    rects = []
    for r in range(rows):
        for c in range(cols):
            x, y = 40 + c * tile, 48 + r * tile
            rects.append(f'<rect x="{x}" y="{y}" width="13" height="13" rx="1.5" fill="{palette[(r * 3 + c) % 7]}"/>')
    return "".join(rects)


def _sparkle(x: float, y: float, s: float, cls: str = "") -> str:
    # The position sits on a wrapper: a CSS animation's transform would replace the path's own.
    return (f'<g transform="translate({x} {y}) scale({s})"><path class="dj-twinkle {cls}" '
            f'd="M0-10C1-3 3-1 10 0 3 1 1 3 0 10-1 3-3 1-10 0-3-1-1-3 0-10Z" fill="{CREAM}" stroke="{INK}" stroke-width="1.6"/></g>')


DISCO_ART = f"""
<div class="dj-art" aria-hidden="true">
<svg viewBox="0 0 220 230" class="dj-disco-svg">
  <defs>
    <clipPath id="dj-ball-clip"><circle cx="110" cy="118" r="68"/></clipPath>
    <radialGradient id="dj-ball-shade" cx="35%" cy="30%" r="80%">
      <stop offset="0" stop-color="#fff" stop-opacity=".75"/>
      <stop offset=".35" stop-color="#fff" stop-opacity="0"/>
      <stop offset="1" stop-color="{INK}" stop-opacity=".45"/>
    </radialGradient>
  </defs>
  <line x1="110" y1="0" x2="110" y2="42" stroke="{INK}" stroke-width="3"/>
  <rect x="99" y="38" width="22" height="13" rx="3" fill="#cfc8bc" stroke="{INK}" stroke-width="2.5"/>
  <g clip-path="url(#dj-ball-clip)">
    <rect x="30" y="40" width="160" height="160" fill="{INK}"/>
    <g class="dj-tiles">{_disco_tiles()}</g>
    <circle cx="110" cy="118" r="68" fill="url(#dj-ball-shade)"/>
  </g>
  <circle cx="110" cy="118" r="68" fill="none" stroke="{INK}" stroke-width="3"/>
  <g class="dj-face">
    <ellipse cx="90" cy="122" rx="5" ry="7" fill="{INK}"/>
    <ellipse cx="130" cy="122" rx="5" ry="7" fill="{INK}"/>
    <circle cx="92" cy="119" r="1.8" fill="#fff"/><circle cx="132" cy="119" r="1.8" fill="#fff"/>
    <ellipse cx="78" cy="136" rx="8" ry="4.5" fill="{PINK}" opacity=".8"/>
    <ellipse cx="142" cy="136" rx="8" ry="4.5" fill="{PINK}" opacity=".8"/>
    <path d="M101 136q9 9 18 0" fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
  </g>
  {_sparkle(36, 64, 1.1, "t1")}{_sparkle(188, 92, 0.9, "t2")}{_sparkle(178, 196, 1.2, "t3")}{_sparkle(28, 176, 0.8, "t4")}
</svg>
<span class="dj-art-tag">dance style</span>
</div>
"""

_NOTE = f'<path d="M0 0v14a4 4 0 1 1-2.5-3.7V-4l10-2v4z" fill="{INK}"/>'


def _note(x: float, y: float, cls: str, fill: str = INK) -> str:
    """A floating note; positioned by a wrapper so its float animation doesn't move it to the corner."""
    return f'<g transform="translate({x} {y})"><g class="dj-note {cls}">{_NOTE.replace(INK, fill)}</g></g>'

DJ_ART = f"""
<div class="dj-art" aria-hidden="true">
<svg viewBox="0 0 260 220" class="dj-deck-svg">
  <g class="dj-notes">
    {_note(40, 40, "n1")}
    {_note(214, 30, "n2")}
    {_note(196, 76, "n3")}
  </g>
  <g class="dj-bob">
    <path d="M86 150c0-30 20-44 44-44s44 14 44 44z" fill="{GREEN}" stroke="{INK}" stroke-width="3"/>
    <circle cx="130" cy="78" r="40" fill="{CREAM}" stroke="{INK}" stroke-width="3"/>
    <path d="M90 74a40 40 0 0 1 80 0" fill="none" stroke="{INK}" stroke-width="7" stroke-linecap="round"/>
    <path d="M90 74a40 40 0 0 1 80 0" fill="none" stroke="{PINK}" stroke-width="3" stroke-linecap="round"/>
    <rect x="80" y="66" width="18" height="28" rx="8" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
    <rect x="162" y="66" width="18" height="28" rx="8" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
    <path d="M110 80q6-7 12 0M138 80q6-7 12 0" fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
    <ellipse cx="108" cy="94" rx="7" ry="4" fill="{PINK}" opacity=".75"/>
    <ellipse cx="152" cy="94" rx="7" ry="4" fill="{PINK}" opacity=".75"/>
    <path d="M122 96q8 8 16 0z" fill="{INK}"/>
  </g>
  <path d="M100 140l-22 8M160 140l22 8" stroke="{INK}" stroke-width="8" stroke-linecap="round"/>
  <path d="M18 146h224l-8 22H26z" fill="#3a3340" stroke="{INK}" stroke-width="3" stroke-linejoin="round"/>
  <g transform="translate(78 152) scale(1 .3)"><g class="dj-spin">
    <circle r="36" fill="{INK}"/><circle r="26" fill="none" stroke="#3b3540" stroke-width="2"/>
    <circle r="11" fill="{YELLOW}"/><rect x="-2" y="-36" width="4" height="14" fill="{CREAM}"/>
  </g></g>
  <g transform="translate(182 152) scale(1 .3)"><g class="dj-spin">
    <circle r="36" fill="{INK}"/><circle r="26" fill="none" stroke="#3b3540" stroke-width="2"/>
    <circle r="11" fill="{BLUE}"/><rect x="-2" y="-36" width="4" height="14" fill="{CREAM}"/>
  </g></g>
  <rect x="26" y="166" width="208" height="46" rx="6" fill="{INK}"/>
  <circle class="dj-woof" cx="70" cy="189" r="15" fill="#2b2530" stroke="{CREAM}" stroke-width="2"/>
  <circle class="dj-woof" cx="190" cy="189" r="15" fill="#2b2530" stroke="{CREAM}" stroke-width="2"/>
  <circle cx="70" cy="189" r="5" fill="{CREAM}"/><circle cx="190" cy="189" r="5" fill="{CREAM}"/>
  <g class="dj-leds"><rect x="104" y="180" width="8" height="18" rx="2" fill="{GREEN}"/><rect x="116" y="180" width="8" height="18" rx="2" fill="{YELLOW}"/>
  <rect x="128" y="180" width="8" height="18" rx="2" fill="{PINK}"/><rect x="140" y="180" width="8" height="18" rx="2" fill="{BLUE}"/></g>
</svg>
<span class="dj-art-tag">music notes</span>
</div>
"""

_FADERS = "".join(
    f'<rect x="{40 + i * 22}" y="70" width="4" height="58" rx="2" fill="{INK}"/>'
    f'<rect class="dj-fader f{i % 3}" x="{33 + i * 22}" y="{84 + (i * 13) % 34}" width="18" height="10" rx="3" '
    f'fill="{[CREAM, PINK, GREEN, YELLOW, BLUE, LILAC][i]}" stroke="{INK}" stroke-width="2"/>'
    for i in range(6)
)
_KNOBS = "".join(
    f'<circle cx="{43 + i * 22}" cy="50" r="7" fill="#3a3340" stroke="{INK}" stroke-width="2"/>'
    f'<line x1="{43 + i * 22}" y1="50" x2="{43 + i * 22 + (3 if i % 2 else -3)}" y2="44" stroke="{CREAM}" stroke-width="2" stroke-linecap="round"/>'
    for i in range(6)
)
_VU = "".join(
    f'<rect class="dj-vu v{i % 4}" x="{184 + i * 9}" y="40" width="6" height="34" rx="1.5" fill="{[GREEN, GREEN, YELLOW, PINK][i % 4]}"/>'
    for i in range(5)
)

MIXER_ART = f"""
<div class="dj-art" aria-hidden="true">
<svg viewBox="0 0 260 200" class="dj-mixer-svg">
  <path d="M20 150L36 28h188l16 122z" fill="#2b2530" stroke="{INK}" stroke-width="3" stroke-linejoin="round"/>
  <path d="M20 150h220v26a6 6 0 0 1-6 6H26a6 6 0 0 1-6-6z" fill="{INK}"/>
  {_KNOBS}{_FADERS}
  <rect x="178" y="34" width="52" height="46" rx="5" fill="{INK}"/>
  <g class="dj-vus">{_VU}</g>
  <rect x="182" y="92" width="44" height="32" rx="8" fill="{PINK}" stroke="{INK}" stroke-width="2.5"/>
  <circle cx="196" cy="106" r="3" fill="{INK}"/><circle cx="212" cy="106" r="3" fill="{INK}"/>
  <path d="M198 114q6 5 12 0" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>
  <circle cx="44" cy="166" r="4" fill="{GREEN}"/><circle cx="58" cy="166" r="4" fill="{YELLOW}"/>
  <circle cx="72" cy="166" r="4" class="dj-blink" fill="{PINK}"/>
</svg>
<span class="dj-art-tag">hit sensitivity</span>
</div>
"""

# Rings from the outside (0) to the bullseye (1).
_RINGS = "".join(
    f'<circle cx="0" cy="0" r="{r}" fill="{c}" stroke="{INK}" stroke-width="2"/>'
    for r, c in zip(range(92, 0, -10), [CREAM, PINK, CREAM, PINK, CREAM, GREEN, CREAM, GREEN, YELLOW, YELLOW])
)

TARGET_HTML = f"""
<div class="dj-reveal dj-target-wrap">
  <div class="dj-target-head"><span>hit sensitivity</span><b class="dj-target-val">0.50</b></div>
  <div class="dj-target" role="slider" tabindex="0" aria-label="Hit sensitivity: the bullseye finds more, softer hits"
       aria-valuemin="0" aria-valuemax="1" aria-valuenow="0.5">
    <svg viewBox="-100 -100 200 200">
      {_RINGS}
      <line x1="-96" y1="0" x2="96" y2="0" stroke="{INK}" stroke-width="1" opacity=".25"/>
      <line x1="0" y1="-96" x2="0" y2="96" stroke="{INK}" stroke-width="1" opacity=".25"/>
      <text x="-90" y="-80" class="dj-target-lbl">0</text><text x="5" y="-4" class="dj-target-lbl">1</text>
      <g class="dj-dart"><circle r="9" fill="{INK}" stroke="{CREAM}" stroke-width="3"/><circle r="3" fill="{CREAM}"/></g>
    </svg>
  </div>
  <p class="dj-target-hint">Bullseye: more, softer hits. Outside: only the biggest.</p>
</div>
"""

LAPTOP_HTML = """
<div class="dj-laptop-art">
  <div class="dj-lid"><div class="dj-lcd">
    <div class="dj-app-bar"><i></i><i></i><i></i><span>parts to edit</span></div>
    <div class="dj-app-body">
      <div class="dj-app-preview" aria-hidden="true"><span class="dj-app-figure"></span></div>
      <div class="dj-app-list" aria-live="polite">Whole video</div>
    </div>
    <div class="dj-cut" aria-label="Parts of the video to edit">
      <div class="dj-cut-ruler"><span>0:00</span><span class="dj-cut-end">--:--</span></div>
      <div class="dj-cut-track"><div class="dj-cut-whole">whole video</div><div class="dj-cut-head"></div></div>
      <div class="dj-cut-off">Load a video to cut it into parts</div>
    </div>
    <div class="dj-cut-tools">
      <button type="button" class="dj-cut-add" aria-label="Add a part to edit">+ part</button>
      <span class="dj-cut-tip">drag on the strip to mark a part</span>
    </div>
  </div></div>
  <div class="dj-base"><span></span></div>
</div>
"""

SCREEN_TOP = """
<div class="dj-rig" aria-hidden="true">
  <span class="dj-clamp"></span><span class="dj-clamp"></span>
  <span class="dj-tally">rec</span>
</div>
"""

SCREEN_STAND = f"""
<div class="dj-stand" aria-hidden="true">
  <svg viewBox="0 0 400 150" preserveAspectRatio="xMidYMin meet">
    <rect x="193" y="0" width="14" height="96" fill="#2a2430" stroke="{INK}" stroke-width="2.5"/>
    <rect x="186" y="40" width="28" height="12" rx="3" fill="{YELLOW}" stroke="{INK}" stroke-width="2.5"/>
    <path d="M200 92L120 146M200 92L280 146M200 92v54" stroke="{INK}" stroke-width="7" stroke-linecap="round"/>
    <path d="M200 92L120 146M200 92L280 146M200 92v54" stroke="#3a3340" stroke-width="3" stroke-linecap="round"/>
    <rect x="94" y="134" width="40" height="16" rx="7" fill="{GREEN}" stroke="{INK}" stroke-width="2.5"/>
    <path d="M300 148l14-34 52 0 0 34z" fill="{INK}"/>
    <path d="M314 114l50-14 4 12-50 14z" fill="{CREAM}" stroke="{INK}" stroke-width="2"/>
    <path d="M326 110l8 10M342 106l8 10M358 102l6 9" stroke="{INK}" stroke-width="4"/>
    <text x="320" y="140" class="dj-clap-txt">TAKE 1</text>
    <path d="M30 148l10-10m0 10l-10-10" stroke="{CREAM}" stroke-width="3"/>
  </svg>
</div>
<div class="dj-lamp" aria-hidden="true">
  <svg viewBox="0 0 120 300">
    <path d="M60 120v176M60 296l-40-8M60 296l40-8" stroke="{INK}" stroke-width="6" stroke-linecap="round"/>
    <g transform="rotate(-24 60 100)">
      <rect x="22" y="70" width="76" height="58" rx="10" fill="#2b2530" stroke="{INK}" stroke-width="3"/>
      <rect x="96" y="76" width="12" height="46" rx="3" fill="{CREAM}" stroke="{INK}" stroke-width="3"/>
      <path d="M30 70v-12h20v12M70 70v-12h20v12" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
    </g>
  </svg>
  <span class="dj-beam"></span>
</div>
"""

# ---------- the record in the corner: it is the "Generate draft" button's face ----------
_RING = "generate draft ✦ " * 3
_GROOVES = "".join(f'<circle r="{r}" fill="none" stroke="#2f2934" stroke-width="1.2"/>' for r in range(30, 64, 5))

VINYL_HTML = f"""
<div class="dj-vinyl" aria-hidden="true">
  <svg viewBox="0 0 180 180">
    <defs><path id="dj-ring-path" d="M90 90m-72 0a72 72 0 1 1 144 0a72 72 0 1 1-144 0"/></defs>
    <g class="dj-vinyl-ring"><text class="dj-ring-txt"><textPath href="#dj-ring-path" textLength="450">{_RING}</textPath></text></g>
    <g class="dj-vinyl-disc" transform="translate(90 90) scale(.86)"><g class="dj-vinyl-spin">
      <circle r="66" fill="{INK}"/>{_GROOVES}
      <path d="M0-62A62 62 0 0 1 44-44L0 0z" fill="#fff" opacity=".1"/>
      <path d="M0 62A62 62 0 0 1-44 44L0 0z" fill="#fff" opacity=".07"/>
      <circle r="24" fill="{PINK}" stroke="{INK}" stroke-width="2"/>
      <path d="M0-20l2.4 6 6.2.4-4.8 4 1.6 6-5.4-3.4-5.4 3.4 1.6-6-4.8-4 6.2-.4z" fill="{YELLOW}" transform="translate(0 -1) scale(.55)"/>
    </g>
    <path class="dj-vinyl-play" d="M-5-8L9 0-5 8z" fill="{CREAM}" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>
    </g>
  </svg>
</div>
"""

MIX_HINT = '<p class="dj-spin-hint">all set? <b>spin the record</b> in the corner to make your drop <span aria-hidden="true">↘</span></p>'

# ---------- the loading screen while Stable Audio makes the drop ----------
LOADER_HTML = f"""
<div class="dj-loader" role="status" aria-live="polite" hidden>
  <div class="dj-load-sparkles" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i></div>
  <div class="dj-load-inner">
    <svg class="dj-load-art" viewBox="0 0 320 230" aria-hidden="true">
      {_note(70, 40, "n1", CREAM)}
      {_note(250, 30, "n2", GREEN)}
      {_note(220, 78, "n3", PINK)}
      <rect x="30" y="92" width="260" height="128" rx="16" fill="#2b2530" stroke="{CREAM}" stroke-width="3"/>
      <circle cx="268" cy="200" r="6" fill="{GREEN}" class="dj-blink"/>
      <g transform="translate(140 156)">
        <g class="dj-load-spin">
          <circle r="56" fill="#0b0a0c" stroke="{CREAM}" stroke-width="2.5"/>
          {_GROOVES.replace('r="6', 'r="5')}
          <path d="M0-54A54 54 0 0 1 38-38L0 0z" fill="#fff" opacity=".14"/>
        </g>
        <circle r="22" fill="{PINK}" stroke="{CREAM}" stroke-width="2.5"/>
        <path d="M-12-2q4-5 8 0M4-2q4-5 8 0" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>
        <ellipse cx="-12" cy="6" rx="4" ry="2.4" fill="{CREAM}" opacity=".6"/><ellipse cx="12" cy="6" rx="4" ry="2.4" fill="{CREAM}" opacity=".6"/>
        <path d="M-4 7q4 5 8 0" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>
      </g>
      <g class="dj-load-arm">
        <circle cx="262" cy="112" r="10" fill="#4a4350" stroke="{CREAM}" stroke-width="2.5"/>
        <path d="M262 112L226 172" stroke="{CREAM}" stroke-width="5" stroke-linecap="round"/>
        <rect x="214" y="166" width="18" height="12" rx="3" fill="{YELLOW}" stroke="{CREAM}" stroke-width="2" transform="rotate(30 223 172)"/>
      </g>
    </svg>
    <div class="dj-eq" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
    <h2 class="dj-load-title">cooking up your drop<span class="dj-dots" aria-hidden="true"><i>.</i><i>.</i><i>.</i></span></h2>
    <p class="dj-load-quip">warming up the decks</p>
    <div class="dj-load-bar"><span></span></div>
    <p class="dj-load-step"><span class="dj-load-desc">getting ready</span><span class="dj-load-time">0:00</span></p>
  </div>
</div>
"""

# ---------- the drop: the result on a theatre screen, a speaker either side ----------
THEATRE_TOP = """
<div class="dj-marquee">
  <div class="dj-valance" aria-hidden="true"></div>
  <div class="dj-sign"><span class="dj-sign-small">now showing</span><h2 class="dj-sign-big">the drop</h2>
  <span class="dj-sign-small">your dance, re-scored</span></div>
</div>
"""

_SEATS = "".join(
    f'<path d="M{x} 120v-34a14 14 0 0 1 14-14h40a14 14 0 0 1 14 14v34z" fill="#2a2430" stroke="{INK}" stroke-width="3"/>'
    f'<path d="M{x + 6} 84h56" stroke="{PINK}" stroke-width="3" stroke-linecap="round" opacity=".7"/>'
    for x in (26, 102, 178, 254, 330)
)

THEATRE_FLOOR = f"""
<div class="dj-curtain l" aria-hidden="true"></div><div class="dj-curtain r" aria-hidden="true"></div>
<div class="dj-floor" aria-hidden="true">
  <div class="dj-lip"></div>
  <svg viewBox="0 30 440 94" preserveAspectRatio="xMidYMin meet">
    <g class="dj-heads">
      <circle cx="136" cy="70" r="15" fill="{INK}"/><path d="M124 60l-4-10 10 6M148 60l4-10-10 6" fill="{INK}"/>
      <circle cx="288" cy="66" r="16" fill="{INK}"/><circle cx="288" cy="48" r="7" fill="{INK}"/>
    </g>
    {_SEATS}
    <g transform="translate(380 66)">
      <path d="M-14 0l4 40h20l4-40z" fill="{CREAM}" stroke="{INK}" stroke-width="2.5"/>
      <path d="M-8 0l2 40M0 0v40M8 0l-2 40" stroke="#e0435f" stroke-width="3"/>
      <circle cx="-9" cy="-3" r="6" fill="#fff4c9" stroke="{INK}" stroke-width="2"/><circle cx="1" cy="-7" r="6" fill="#fff4c9" stroke="{INK}" stroke-width="2"/>
      <circle cx="10" cy="-2" r="6" fill="#fff4c9" stroke="{INK}" stroke-width="2"/>
    </g>
  </svg>
</div>
"""


def speaker(tag: str, side: str, accent: str) -> str:
    """A cute speaker cabinet; hovering it shows the track it plays."""
    sign = -1 if side == "l" else 1
    wx = 100 + sign * 76
    waves = "".join(
        f'<path class="dj-wave w{i}" d="M{wx + sign * i * 14} {130 - 22 - i * 8}q{sign * 14} {22 + i * 8} 0 {44 + i * 16}" '
        f'fill="none" stroke="{INK}" stroke-width="4" stroke-linecap="round"/>'
        for i in range(3)
    )
    return f"""
<div class="dj-art" aria-hidden="true">
<svg viewBox="0 0 200 250" class="dj-speaker-svg">
  <g class="dj-waves">{waves}</g>
  {_note(100 - sign * 50, 18, "n1")}
  <g class="dj-cab">
    <rect x="44" y="20" width="112" height="204" rx="16" fill="#3a3340" stroke="{INK}" stroke-width="3"/>
    <rect x="52" y="28" width="96" height="188" rx="10" fill="#2b2530"/>
    <circle cx="100" cy="60" r="17" fill="{INK}" stroke="{CREAM}" stroke-width="2"/>
    <circle class="dj-woof" cx="100" cy="60" r="7" fill="{accent}"/>
    <ellipse cx="84" cy="96" rx="4" ry="5.5" fill="{CREAM}"/><ellipse cx="116" cy="96" rx="4" ry="5.5" fill="{CREAM}"/>
    <ellipse cx="74" cy="106" rx="6" ry="3.5" fill="{PINK}" opacity=".85"/><ellipse cx="126" cy="106" rx="6" ry="3.5" fill="{PINK}" opacity=".85"/>
    <path d="M93 104q7 7 14 0" fill="none" stroke="{CREAM}" stroke-width="3" stroke-linecap="round"/>
    <g class="dj-woof"><circle cx="100" cy="162" r="40" fill="{INK}" stroke="{CREAM}" stroke-width="2.5"/>
      <circle cx="100" cy="162" r="27" fill="#2b2530" stroke="#4a4350" stroke-width="2"/>
      <circle cx="100" cy="162" r="11" fill="{accent}" stroke="{INK}" stroke-width="2"/></g>
    <rect x="58" y="222" width="22" height="10" rx="3" fill="{INK}"/><rect x="120" y="222" width="22" height="10" rx="3" fill="{INK}"/>
  </g>
</svg>
<span class="dj-art-tag">{tag}</span>
</div>
"""


SPEAKER_EDIT = speaker("edited track", "l", YELLOW)
SPEAKER_GEN = speaker("generated layer", "r", GREEN)

GIFT_HTML = f"""
<div class="dj-gift-art">
  <svg viewBox="0 0 220 140" aria-hidden="true" class="dj-gift-svg">
    <g class="dj-gift-heart"><path d="M184 30c-6-10-20-4-14 6l14 14 14-14c6-10-8-16-14-6z" fill="{PINK}" stroke="{INK}" stroke-width="2.5"/></g>
    {_note(34, 30, "n2")}
    <path d="M110 40c-14-22-38-12-26 0zM110 40c14-22 38-12 26 0z" fill="{GREEN}" stroke="{INK}" stroke-width="3" stroke-linejoin="round"/>
    <rect x="48" y="58" width="124" height="74" rx="6" fill="{CREAM}" stroke="{INK}" stroke-width="3"/>
    <rect x="40" y="40" width="140" height="22" rx="5" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
    <rect x="102" y="40" width="16" height="92" fill="{GREEN}" stroke="{INK}" stroke-width="3"/>
    <ellipse cx="74" cy="94" rx="4" ry="5.5" fill="{INK}"/><ellipse cx="146" cy="94" rx="4" ry="5.5" fill="{INK}"/>
    <ellipse cx="66" cy="106" rx="6" ry="3.5" fill="{PINK}" opacity=".8"/><ellipse cx="154" cy="106" rx="6" ry="3.5" fill="{PINK}" opacity=".8"/>
    <path d="M80 108q5 6 10 0M130 108q5 6 10 0" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>
  </svg>
  <p class="dj-gift-thanks">thank you for spinning with us!</p>
  <p class="dj-gift-sub">Take the MIDI home: the dancer's hits and every sound, ready to remix in your DAW.</p>
</div>
"""

ENCORE_HTML = f"""
<button type="button" class="dj-encore" aria-label="Want an encore? Start again with a new video">
  <svg viewBox="0 0 200 190" aria-hidden="true" class="dj-encore-svg">
    {_sparkle(36, 44, 1.1, "t1")}{_sparkle(166, 36, 0.9, "t2")}{_sparkle(172, 128, 1, "t3")}
    <g class="dj-encore-heart"><path d="M40 120c-5-8-16-3-11 5l11 11 11-11c5-8-6-13-11-5z" fill="{PINK}" stroke="{INK}" stroke-width="2.5"/></g>
    <g class="dj-mic">
      <path d="M100 132v36M76 176h48" stroke="{INK}" stroke-width="6" stroke-linecap="round"/>
      <rect x="84" y="88" width="32" height="50" rx="12" fill="{PINK}" stroke="{INK}" stroke-width="3"/>
      <rect x="84" y="100" width="32" height="8" fill="{GREEN}" stroke="{INK}" stroke-width="2.5"/>
      <circle cx="100" cy="58" r="36" fill="#d9d2c6" stroke="{INK}" stroke-width="3"/>
      <path d="M72 48h56M68 60h64M72 72h56M100 22v72" stroke="#b5ad9f" stroke-width="2"/>
      <ellipse cx="88" cy="56" rx="4" ry="5.5" fill="{INK}"/><ellipse cx="112" cy="56" rx="4" ry="5.5" fill="{INK}"/>
      <ellipse cx="80" cy="68" rx="6" ry="3.5" fill="{PINK}" opacity=".85"/><ellipse cx="120" cy="68" rx="6" ry="3.5" fill="{PINK}" opacity=".85"/>
      <path d="M93 68q7 9 14 0z" fill="{INK}"/>
    </g>
  </svg>
  <span class="dj-art-tag">want an encore?</span>
  <span class="dj-encore-sub">start again with a new video</span>
</button>
"""

BRAND_HTML = LOADER_HTML + """
<div class="dj-brand"><span class="dj-brand-title">dance jockey</span><span class="dj-brand-sub">a new type of DJ</span></div>
<nav class="dj-reel-nav" aria-label="Scroll the edit page">
  <button type="button" class="dj-reel-up" aria-label="Previous part of the page"><svg viewBox="0 0 24 24" width="22" height="22"><path d="M6 15l6-6 6 6" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
  <button type="button" class="dj-reel-down" aria-label="Next part of the page"><svg viewBox="0 0 24 24" width="22" height="22"><path d="M6 9l6 6 6-6" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
</nav>
"""


def heading(title: str, sub: str) -> str:
    return f'<div class="dj-head"><h2>{title}</h2><p>{sub}</p></div>'
