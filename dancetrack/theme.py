"""Gradio theme and CSS for the app: dark cards on the landing card's pink, Space Grotesk and Instrument Serif."""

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
# The landing card's pink, its complement, and the two typefaces (an editorial serif, a geometric grotesk).
PAGE = "#d15aa7"
PAGE_ALT = "#5ad184"
PAGE_INK = "#141014"
CREAM = "#f2ebdf"
GROTESK = '"Space Grotesk", "Inter", ui-sans-serif, system-ui, sans-serif'
SERIF = '"Instrument Serif", "Iowan Old Style", Georgia, serif'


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
    font=[gr.themes.GoogleFont("Space Grotesk"), "ui-sans-serif", "system-ui", "sans-serif"],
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
        button_primary_background_fill=PAGE_INK,
        button_primary_background_fill_hover=PAGE_ALT,
        button_primary_text_color=CREAM,
        button_primary_text_color_hover=PAGE_INK,
        button_primary_border_color=PAGE_INK,
        button_primary_border_color_hover=PAGE_INK,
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
/* ---------- page: the landing card's pink ---------- */
body, gradio-app {{
    background: {PAGE} !important;
}}
.gradio-container {{
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 0 28px 56px !important;
}}
::selection {{ background: {ACCENT}; color: {INK}; }}

/* ---------- blocks: dark cards with mono, uppercase labels ---------- */
.block {{
    transition: border-color 0.18s ease;
}}
.block:focus-within {{
    border-color: {LINE2} !important;
}}
[data-testid="block-label"], .block > label > span:first-child, [data-testid="block-info"]:not(.info) {{
    font-family: {GROTESK} !important;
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
    font-family: {SERIF} !important;
    font-style: italic;
    font-size: 26px !important;
    font-weight: 400 !important;
    letter-spacing: -0.01em;
    color: {SAND} !important;
}}
.label-wrap:hover, .label-wrap.open {{
    color: {ACCENT} !important;
}}
input[type="number"], .tabular, .studio-time {{
    font-variant-numeric: tabular-nums;
    font-family: {GROTESK};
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
    font-family: {GROTESK};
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
    color: {PAGE_INK};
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
    opacity: 0.55;
}}
footer, footer a, footer button {{ color: {PAGE_INK} !important; }}
"""
