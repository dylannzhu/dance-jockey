"""Gradio theme and CSS for the app (dark ink / slate / taupe / sand palette)."""

import inspect

import gradio as gr

# Colour palette
INK = "#222831"  # page background
SLATE = "#393E46"  # panels and inputs
TAUPE = "#948979"  # borders, secondary text
SAND = "#DFD0B8"  # text and accents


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
    font=[gr.themes.GoogleFont("Poppins"), "ui-sans-serif", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    **_both(
        body_background_fill=INK,
        body_text_color=SAND,
        body_text_color_subdued=TAUPE,
        background_fill_primary=SLATE,
        background_fill_secondary=INK,
        block_background_fill=SLATE,
        block_border_color=TAUPE,
        block_border_width="1px",
        block_label_background_fill=INK,
        block_label_text_color=SAND,
        block_title_text_color=SAND,
        block_info_text_color=TAUPE,
        border_color_primary=TAUPE,
        border_color_accent=SAND,
        input_background_fill=INK,
        input_border_color=TAUPE,
        input_border_color_focus=SAND,
        input_placeholder_color=TAUPE,
        color_accent=SAND,
        color_accent_soft=TAUPE,
        slider_color=SAND,
        checkbox_background_color_selected=SAND,
        button_primary_background_fill=SAND,
        button_primary_background_fill_hover=TAUPE,
        button_primary_text_color=INK,
        button_primary_text_color_hover=INK,
        button_primary_border_color=SAND,
        button_secondary_background_fill=SLATE,
        button_secondary_background_fill_hover=TAUPE,
        button_secondary_text_color=SAND,
        link_text_color=SAND,
        link_text_color_hover=TAUPE,
        shadow_drop="0 4px 14px rgba(0, 0, 0, 0.35)",
    )
)

css = f"""
.gradio-container {{
    max-width: 1100px !important;
    margin: 0 auto !important;
}}
#header {{
    text-align: center;
    padding: 1.5rem 0 1rem;
    border-bottom: 2px solid {TAUPE};
    margin-bottom: 1rem;
}}
#header h1 {{
    color: {SAND};
    font-size: 2.4rem;
    letter-spacing: 0.06em;
    margin-bottom: 0.25rem;
}}
#header p {{
    color: {TAUPE};
    font-size: 1rem;
}}
.action-btn {{
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    transition: transform 0.15s ease;
}}
.action-btn:hover {{
    transform: translateY(-1px);
}}
footer {{
    opacity: 0.5;
}}
"""
