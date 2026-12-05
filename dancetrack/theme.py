"""Gradio theme and CSS for the app, in the palette #222831 / #393E46 / #948979 / #DFD0B8."""

import inspect

import gradio as gr

# Colour palette (the old names are kept: the timeline plot imports them)
INK = "#222831"  # page background, inputs
SLATE = "#393E46"  # panels
TAUPE = "#948979"  # decoration, borders on hover, secondary marks
SAND = "#DFD0B8"  # text, and the accent: primary actions, focus, playhead
ACCENT = SAND
# Tints between the four, where a role needs one:
RAISED = "#434852"  # hover on panels
LINE = "#4A5059"  # hairline borders
SUBTLE = "#B5AB98"  # small secondary text (taupe lifted towards sand, so it stays readable on the panels)
ACCENT_HOVER = "#EADFCC"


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
    radius_size=gr.themes.sizes.radius_lg,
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
        block_radius="14px",
        block_shadow="none",
        block_padding="16px",
        block_label_background_fill="transparent",
        block_label_border_width="0px",
        block_label_shadow="none",
        block_label_text_color=SUBTLE,
        block_label_text_size="11px",
        block_label_text_weight="600",
        block_title_text_color=SUBTLE,
        block_title_text_size="11px",
        block_title_text_weight="600",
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
        input_border_color_hover=TAUPE,
        input_border_color_focus=ACCENT,
        input_placeholder_color="#7A7468",
        input_shadow="none",
        input_shadow_focus=f"0 0 0 3px {ACCENT}22",
        input_radius="10px",
        slider_color=ACCENT,
        loader_color=ACCENT,
        checkbox_background_color=INK,
        checkbox_background_color_selected=TAUPE,
        checkbox_border_color=LINE,
        checkbox_border_color_selected=TAUPE,
        checkbox_border_color_focus=ACCENT,
        checkbox_label_background_fill=INK,
        checkbox_label_background_fill_hover=RAISED,
        checkbox_label_background_fill_selected=RAISED,
        checkbox_label_border_color=LINE,
        checkbox_label_border_color_selected=SAND,
        checkbox_label_border_width="1px",
        checkbox_label_text_color=SAND,
        checkbox_label_text_color_selected=SAND,
        checkbox_label_shadow="none",
        button_border_width="1px",
        button_transition="all 0.18s ease",
        button_large_radius="999px",
        button_medium_radius="999px",
        button_small_radius="999px",
        button_large_padding="14px 28px",
        button_large_text_weight="600",
        button_primary_background_fill=ACCENT,
        button_primary_background_fill_hover=ACCENT_HOVER,
        button_primary_text_color=INK,
        button_primary_text_color_hover=INK,
        button_primary_border_color=ACCENT,
        button_primary_border_color_hover=ACCENT_HOVER,
        button_primary_shadow="none",
        button_primary_shadow_hover=f"0 0 24px {ACCENT}40",
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_hover=RAISED,
        button_secondary_border_color=LINE,
        button_secondary_border_color_hover=TAUPE,
        button_secondary_text_color=SAND,
        button_secondary_text_color_hover=SAND,
        button_secondary_shadow="none",
        table_even_background_fill=SLATE,
        table_odd_background_fill=INK,
        table_border_color=LINE,
        code_background_fill=RAISED,
        link_text_color=ACCENT,
        link_text_color_hover=SAND,
        error_background_fill="#3A2C2E",
        error_border_color="#6B4547",
        error_text_color="#E9AFA6",
        shadow_drop="none",
        shadow_drop_lg="0 20px 60px rgba(0, 0, 0, 0.35)",
    )
)

css = f"""
/* ---------- page ---------- */
body, gradio-app {{
    background:
        radial-gradient(900px 420px at 50% -120px, {ACCENT}12, transparent 70%),
        {INK} !important;
}}
.gradio-container {{
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 0 20px 48px !important;
}}
.gradio-container, .gradio-container * {{
    font-feature-settings: "cv11", "ss01";
}}
::selection {{ background: {ACCENT}; color: {INK}; }}

/* ---------- header ---------- */
#header, #header.block {{
    padding: 56px 0 36px !important;
    text-align: left;
    border: none !important;
    background: none !important;
    box-shadow: none !important;
}}
#header .dt-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px 5px 10px;
    border: 1px solid {LINE};
    border-radius: 999px;
    color: {SUBTLE};
    font-size: 12px;
    letter-spacing: 0.02em;
    background: {SLATE};
}}
#header .dt-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {ACCENT};
    box-shadow: 0 0 0 0 {ACCENT}AA;
    animation: dt-pulse 1.8s ease-out infinite;
}}
@keyframes dt-pulse {{
    0% {{ box-shadow: 0 0 0 0 {ACCENT}99; }}
    70% {{ box-shadow: 0 0 0 8px {ACCENT}00; }}
    100% {{ box-shadow: 0 0 0 0 {ACCENT}00; }}
}}
#header h1 {{
    margin: 22px 0 12px;
    font-size: clamp(40px, 6vw, 68px);
    line-height: 0.95;
    font-weight: 700;
    letter-spacing: -0.045em;
    color: {SAND};
}}
#header h1 span {{ color: {TAUPE}; font-weight: 400; }}
#header h1 em {{ font-style: normal; color: {ACCENT}; }}
#header p {{
    max-width: 620px;
    margin: 0;
    color: {SUBTLE};
    font-size: 16px;
    line-height: 1.55;
}}
#header .dt-bars {{
    display: inline-flex;
    align-items: flex-end;
    gap: 3px;
    height: 0.62em;
    margin-left: 0.18em;
    vertical-align: baseline;
}}
#header .dt-bars i {{
    display: block;
    width: 0.09em;
    border-radius: 2px;
    background: {ACCENT};
    animation: dt-eq 1.1s ease-in-out infinite;
}}
#header .dt-bars i:nth-child(1) {{ animation-delay: -0.2s; }}
#header .dt-bars i:nth-child(2) {{ animation-delay: -0.6s; }}
#header .dt-bars i:nth-child(3) {{ animation-delay: -0.9s; }}
#header .dt-bars i:nth-child(4) {{ animation-delay: -0.4s; }}
@keyframes dt-eq {{
    0%, 100% {{ height: 25%; }}
    50% {{ height: 100%; }}
}}
@media (prefers-reduced-motion: reduce) {{
    #header .dt-dot, #header .dt-bars i {{ animation: none; }}
    #header .dt-bars i {{ height: 70%; }}
}}

/* ---------- main tabs: Edit and Studio each take half the line ---------- */
.tab-wrapper {{
    margin-bottom: 24px !important;
}}
.tab-container:not(.visually-hidden) > button[role="tab"] {{
    flex: 1 1 0;
    max-width: none !important;
    justify-content: center;
    font-size: 14px;
    font-weight: 600;
    letter-spacing: 0.01em;
    color: {SUBTLE};
    border: none !important;
    background: none !important;
    transition: color 0.18s ease;
}}
.tab-container:not(.visually-hidden) > button[role="tab"]:hover {{
    color: {SAND};
}}
.tab-container:not(.visually-hidden) > button[role="tab"].selected,
.tab-container:not(.visually-hidden) > button[role="tab"][aria-selected="true"] {{
    color: {SAND};
}}
.tab-container:not(.visually-hidden) > button[role="tab"].selected::after,
.tab-container:not(.visually-hidden) > button[role="tab"][aria-selected="true"]::after {{
    background: {ACCENT} !important;
    height: 2px !important;
}}
.tab-container::after {{
    background-color: {LINE} !important;
}}

/* ---------- blocks ---------- */
.block {{
    transition: border-color 0.18s ease;
}}
.block:focus-within {{
    border-color: {TAUPE} !important;
}}
[data-testid="block-label"], [data-testid="block-info"], .block > label > span:first-child {{
    text-transform: uppercase;
    letter-spacing: 0.09em;
}}
[data-testid="block-info"] + div, .block .info, span[data-testid="block-info"] ~ * {{
    text-transform: none;
}}
.label-wrap {{
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: {SUBTLE} !important;
}}
.label-wrap:hover, .label-wrap.open {{
    color: {SAND} !important;
}}
input[type="number"], .tabular, .studio-time {{
    font-variant-numeric: tabular-nums;
}}
.prose h3, .prose h2 {{
    letter-spacing: -0.02em;
}}
.prose code {{
    font-family: var(--font-mono);
    font-size: 0.9em;
}}
.prose blockquote {{
    border-left: 2px solid {ACCENT};
    color: {SAND};
    margin-left: 0;
    padding-left: 14px;
}}
.prose strong {{
    color: {SAND};
}}

/* ---------- buttons ---------- */
.action-btn {{
    font-weight: 600 !important;
    letter-spacing: 0.01em;
    font-size: 15px !important;
    min-height: 52px;
    margin: 8px 0 4px;
}}
.action-btn:hover {{
    transform: translateY(-1px);
}}
.action-btn:active {{
    transform: translateY(0);
}}
button.secondary {{
    font-weight: 500;
}}

/* ---------- studio intro ---------- */
.studio-intro {{
    color: {SUBTLE};
    max-width: 760px;
    margin-bottom: 8px;
}}
.studio-intro p {{
    font-size: 14px;
    line-height: 1.6;
}}

/* ---------- misc ---------- */
::-webkit-scrollbar {{ width: 10px; height: 10px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: {SLATE}; border-radius: 10px; border: 2px solid {INK}; }}
::-webkit-scrollbar-thumb:hover {{ background: {TAUPE}; }}
footer {{
    opacity: 0.35;
}}
"""

HEADER_HTML = f"""
<div class="dt-badge"><span class="dt-dot"></span>Powered by Stable Audio 3</div>
<h1>DanceTrack<span class="dt-bars"><i></i><i></i><i></i><i></i></span><br><span>Editor</span></h1>
<p>Drop in a dance video. AI reads the moves and the style, then Stable Audio re-scores the track so every hit lands.</p>
"""
