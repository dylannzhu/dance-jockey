"""Gradio theme and CSS for the app, in the palette #222831 / #393E46 / #948979 / #DFD0B8."""

import inspect

import gradio as gr

# Colour palette: near-black studio, hairline borders, a khaki primary and a pink / blue / violet glow.
# (The old names are kept: the timeline plot imports them.)
INK = "#09090B"  # page background, inputs
SLATE = "#111113"  # panels
TAUPE = "#71717A"  # decoration, secondary marks
SAND = "#ECECEE"  # text
ACCENT = "#C9C19F"  # primary actions, focus, playhead
# Tints between them, where a role needs one:
RAISED = "#1A1A1E"  # hover on panels
LINE = "#26262B"  # hairline borders
LINE2 = "#3A3A42"  # stronger borders
SUBTLE = "#A1A1AA"  # small secondary text
ACCENT_HOVER = "#DAD3B4"
PINK = "#F0479A"
BLUE = "#4D9FFF"
VIOLET = "#9B6BFF"
CYAN = "#3EC6E0"
MONO = '"JetBrains Mono", ui-monospace, monospace'


_THEME_KEYS = set(inspect.signature(gr.themes.Base.set).parameters)


def _both(**values):
    """Apply each theme value to light and dark mode alike."""
    out = {}
    for key, value in values.items():
        out[key] = value
        if f"{key}_dark" in _THEME_KEYS:
            out[f"{key}_dark"] = value
    return out


theme = gr.themes.Base(
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    **_both(
        body_background_fill=INK,
        body_text_color=SAND,
        body_text_color_subdued=SUBTLE,
        body_text_size="14px",
        background_fill_primary=SLATE,
        background_fill_secondary=INK,
        block_background_fill=SLATE,
        block_border_color=LINE,
        block_border_width="1px",
        block_radius="6px",
        block_shadow="none",
        block_padding="16px",
        block_label_background_fill="transparent",
        block_label_border_width="0px",
        block_label_shadow="none",
        block_label_text_color=SAND,
        block_label_text_size="12px",
        block_label_text_weight="700",
        block_title_text_color=SAND,
        block_title_text_size="12px",
        block_title_text_weight="700",
        block_info_text_color=SUBTLE,
        block_info_text_size="12px",
        panel_background_fill=SLATE,
        panel_border_color=LINE,
        border_color_primary=LINE,
        border_color_accent=ACCENT,
        border_color_accent_subdued=LINE,
        color_accent=ACCENT,
        color_accent_soft=RAISED,
        accordion_text_color=SAND,
        input_background_fill=INK,
        input_background_fill_focus=INK,
        input_background_fill_hover=INK,
        input_border_color=LINE,
        input_border_color_hover=LINE2,
        input_border_color_focus=ACCENT,
        input_placeholder_color="#5E5E66",
        input_shadow="none",
        input_shadow_focus=f"0 0 0 3px {ACCENT}22",
        input_radius="4px",
        slider_color=ACCENT,
        loader_color=ACCENT,
        checkbox_background_color=INK,
        checkbox_background_color_selected=ACCENT,
        checkbox_border_color=LINE,
        checkbox_border_color_selected=ACCENT,
        checkbox_border_color_focus=ACCENT,
        checkbox_label_background_fill=INK,
        checkbox_label_background_fill_hover=RAISED,
        checkbox_label_background_fill_selected=RAISED,
        checkbox_label_border_color=LINE,
        checkbox_label_border_color_selected=ACCENT,
        checkbox_label_border_width="1px",
        checkbox_label_text_color=SAND,
        checkbox_label_text_color_selected=SAND,
        checkbox_label_shadow="none",
        button_border_width="1px",
        button_transition="all 0.18s ease",
        button_large_radius="4px",
        button_medium_radius="4px",
        button_small_radius="4px",
        button_large_padding="14px 28px",
        button_large_text_weight="600",
        button_primary_background_fill=ACCENT,
        button_primary_background_fill_hover=ACCENT_HOVER,
        button_primary_text_color=INK,
        button_primary_text_color_hover=INK,
        button_primary_border_color=ACCENT,
        button_primary_border_color_hover=ACCENT_HOVER,
        button_primary_shadow="none",
        button_primary_shadow_hover=f"0 0 28px {ACCENT}33",
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_hover=RAISED,
        button_secondary_border_color=LINE2,
        button_secondary_border_color_hover=SUBTLE,
        button_secondary_text_color=SAND,
        button_secondary_text_color_hover=SAND,
        button_secondary_shadow="none",
        table_even_background_fill=SLATE,
        table_odd_background_fill=INK,
        table_border_color=LINE,
        code_background_fill=RAISED,
        link_text_color=ACCENT,
        link_text_color_hover=ACCENT_HOVER,
        error_background_fill="#1F1215",
        error_border_color="#5A2A35",
        error_text_color="#F59AB8",
        shadow_drop="none",
        shadow_drop_lg="0 24px 70px rgba(0, 0, 0, 0.6)",
    )
)

css = f"""
/* ---------- page ---------- */
body, gradio-app {{
    background:
        radial-gradient(1100px 380px at 85% -160px, {VIOLET}14, transparent 70%),
        radial-gradient(900px 360px at 10% -180px, {PINK}10, transparent 70%),
        {INK} !important;
}}
.gradio-container {{
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 0 24px 56px !important;
}}
.gradio-container, .gradio-container * {{
    font-feature-settings: "cv11", "ss01";
}}
::selection {{ background: {ACCENT}; color: {INK}; }}

/* ---------- header: a starry band with a title tile and the glowing orb ---------- */
#header, #header.block {{
    position: relative;
    overflow: hidden;
    margin: 20px 0 22px !important;
    padding: 30px 32px !important;
    text-align: left;
    border: 1px solid {LINE} !important;
    border-radius: 8px !important;
    background:
        radial-gradient(1px 1px at 12% 30%, #ffffff55, transparent 60%),
        radial-gradient(1px 1px at 27% 72%, #ffffff40, transparent 60%),
        radial-gradient(1px 1px at 41% 18%, #ffffff50, transparent 60%),
        radial-gradient(1px 1px at 58% 64%, #ffffff35, transparent 60%),
        radial-gradient(1px 1px at 66% 26%, #ffffff45, transparent 60%),
        radial-gradient(1px 1px at 79% 80%, #ffffff30, transparent 60%),
        radial-gradient(1px 1px at 91% 40%, #ffffff40, transparent 60%),
        radial-gradient(600px 220px at 30% 0%, #4B3A6A55, transparent 70%),
        radial-gradient(500px 240px at 75% 100%, #5A3B4A44, transparent 70%),
        linear-gradient(180deg, #141218, {SLATE}) !important;
    box-shadow: none !important;
}}
#header .dt-top {{
    display: flex;
    align-items: center;
    gap: 16px;
}}
#header .dt-tile {{
    flex: 0 0 auto;
    display: grid;
    place-items: center;
    width: 46px;
    height: 46px;
    border-radius: 6px;
    background: linear-gradient(135deg, #C9B8E8, #9E8BC9);
    box-shadow: 0 0 0 1px #ffffff1a inset;
}}
#header .dt-bars {{
    display: inline-flex;
    align-items: flex-end;
    gap: 3px;
    height: 20px;
}}
#header .dt-bars i {{
    display: block;
    width: 3px;
    border-radius: 1px;
    background: #1B1726;
    animation: dt-eq 1.1s ease-in-out infinite;
}}
#header .dt-bars i:nth-child(1) {{ animation-delay: -0.2s; }}
#header .dt-bars i:nth-child(2) {{ animation-delay: -0.6s; }}
#header .dt-bars i:nth-child(3) {{ animation-delay: -0.9s; }}
#header .dt-bars i:nth-child(4) {{ animation-delay: -0.4s; }}
@keyframes dt-eq {{
    0%, 100% {{ height: 30%; }}
    50% {{ height: 100%; }}
}}
#header h1 {{
    margin: 0;
    font-size: clamp(26px, 3.2vw, 34px);
    line-height: 1.1;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {SAND};
}}
#header h1 span {{ color: {SUBTLE}; font-weight: 400; }}
#header .dt-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-left: auto;
    padding: 6px 12px;
    border: 1px solid {LINE2};
    border-radius: 4px;
    color: {SAND};
    font-family: {MONO};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    background: {INK}cc;
}}
#header .dt-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: conic-gradient({PINK}, {BLUE}, {VIOLET}, {PINK});
    animation: dt-pulse 1.8s ease-out infinite;
}}
@keyframes dt-pulse {{
    0% {{ box-shadow: 0 0 0 0 {PINK}99; }}
    70% {{ box-shadow: 0 0 0 8px {PINK}00; }}
    100% {{ box-shadow: 0 0 0 0 {PINK}00; }}
}}
#header p {{
    max-width: 640px;
    margin: 16px 0 0;
    color: {SUBTLE};
    font-size: 15px;
    line-height: 1.6;
}}
#header .dt-orb {{
    position: absolute;
    right: 210px;
    top: 50%;
    width: 150px;
    height: 150px;
    margin-top: -75px;
    border-radius: 50%;
    background:
        radial-gradient(circle at 35% 30%, {CYAN}cc, transparent 45%),
        radial-gradient(circle at 70% 65%, {PINK}, transparent 55%),
        radial-gradient(circle at 30% 75%, {VIOLET}, transparent 55%),
        radial-gradient(circle at 60% 35%, {BLUE}, transparent 60%),
        {PINK};
    filter: blur(0.5px) saturate(1.15);
    box-shadow: 0 0 0 3px {PINK}66, 0 0 60px {PINK}44, 0 0 120px {VIOLET}33;
    opacity: 0.55;
    animation: dt-spin 24s linear infinite;
    pointer-events: none;
}}
@keyframes dt-spin {{ to {{ transform: rotate(360deg); }} }}
@media (max-width: 900px) {{ #header .dt-orb {{ display: none; }} }}
@media (prefers-reduced-motion: reduce) {{
    #header .dt-dot, #header .dt-bars i, #header .dt-orb {{ animation: none; }}
    #header .dt-bars i {{ height: 70%; }}
}}

/* ---------- main tabs: a segmented control ---------- */
.tab-wrapper {{
    margin-bottom: 20px !important;
}}
.tab-container:not(.visually-hidden) {{
    gap: 0 !important;
    height: auto !important;
}}
.tab-container:not(.visually-hidden) > button[role="tab"] {{
    flex: 0 0 auto;
    min-width: 132px;
    max-width: none !important;
    justify-content: center;
    padding: 10px 22px !important;
    font-size: 15px;
    font-weight: 500;
    color: {SUBTLE};
    border: 1px solid {LINE2} !important;
    border-radius: 0 !important;
    background: transparent !important;
    transition: color 0.18s ease, background 0.18s ease;
}}
.tab-container:not(.visually-hidden) > button[role="tab"]:first-of-type {{ border-radius: 4px 0 0 4px !important; }}
.tab-container:not(.visually-hidden) > button[role="tab"]:last-of-type {{ border-radius: 0 4px 4px 0 !important; border-left: none !important; }}
.tab-container:not(.visually-hidden) > button[role="tab"]:hover {{
    color: {SAND};
}}
.tab-container:not(.visually-hidden) > button[role="tab"].selected,
.tab-container:not(.visually-hidden) > button[role="tab"][aria-selected="true"] {{
    color: {SAND};
    background: {RAISED} !important;
}}
.tab-container:not(.visually-hidden) > button[role="tab"]::after {{
    display: none !important;
}}
.tab-container::after {{
    display: none !important;
}}

/* ---------- blocks: dark cards with mono, uppercase labels ---------- */
.block {{
    transition: border-color 0.18s ease;
}}
.block:focus-within {{
    border-color: {LINE2} !important;
}}
[data-testid="block-label"], .block > label > span:first-child, [data-testid="block-info"]:not(.info) {{
    font-family: {MONO} !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
}}
[data-testid="block-label"] {{
    border: 1px solid {LINE2} !important;
    border-radius: 4px !important;
    background: {INK} !important;
    padding: 3px 8px !important;
}}
[data-testid="block-label"] svg {{ color: {SUBTLE}; }}
.block .info, span[data-testid="block-info"] ~ * {{
    text-transform: none;
    letter-spacing: 0;
    font-family: var(--font);
}}
.label-wrap {{
    font-family: {MONO} !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: {SAND} !important;
}}
.label-wrap:hover, .label-wrap.open {{
    color: {ACCENT} !important;
}}
input[type="number"], .tabular, .studio-time {{
    font-variant-numeric: tabular-nums;
    font-family: {MONO};
}}
textarea, input[type="text"] {{
    font-size: 15px !important;
}}
.prose h3, .prose h2 {{
    letter-spacing: -0.01em;
    font-weight: 600;
}}
.prose code {{
    font-family: var(--font-mono);
    font-size: 0.9em;
    border: 1px solid {LINE2};
    border-radius: 3px;
    padding: 1px 5px;
    background: {INK};
}}
.prose blockquote {{
    border-left: 2px solid;
    border-image: linear-gradient({PINK}, {BLUE}) 1;
    color: {SAND};
    margin-left: 0;
    padding-left: 14px;
}}
.prose strong {{
    color: {SAND};
}}
.prose table th {{
    font-family: {MONO};
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: {SUBTLE};
}}

/* ---------- buttons ---------- */
.action-btn {{
    font-weight: 600 !important;
    font-size: 16px !important;
    min-height: 54px;
    margin: 10px 0 4px;
    border-radius: 4px !important;
}}
.action-btn:active {{
    transform: translateY(1px);
}}
button.secondary {{
    font-weight: 500;
}}

/* ---------- studio intro ---------- */
.studio-intro {{
    color: {SUBTLE};
    max-width: 860px;
    margin-bottom: 10px;
    padding-left: 14px;
    border-left: 2px solid;
    border-image: linear-gradient({PINK}, {BLUE}, {VIOLET}) 1;
}}
.studio-intro p {{
    font-size: 14px;
    line-height: 1.65;
}}

/* ---------- misc ---------- */
::-webkit-scrollbar {{ width: 8px; height: 8px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: {LINE2}; border-radius: 0; border: 2px solid {INK}; }}
::-webkit-scrollbar-thumb:hover {{ background: {TAUPE}; }}
footer {{
    opacity: 0.3;
}}
"""

HEADER_HTML = """
<div class="dt-orb"></div>
<div class="dt-top">
  <div class="dt-tile"><span class="dt-bars"><i></i><i></i><i></i><i></i></span></div>
  <h1>DanceTrack <span>Editor</span></h1>
  <div class="dt-badge"><span class="dt-dot"></span>Stable Audio 3</div>
</div>
<p>Drop in a dance video. AI reads the moves and the style, then Stable Audio re-scores the track so every hit lands.</p>
"""
