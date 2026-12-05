"""DanceTrack Editor: re-score a dance video with Stable Audio 3.

Run:  python main.py   then open http://127.0.0.1:7860
"""

from __future__ import annotations

import gradio as gr

from dancetrack.config import OUTPUT_DIR, stability_api_key
from dancetrack.media import MediaError
from dancetrack.motion import NoDancerError
from dancetrack.pipeline import GenerateSettings, analyze, generate, hits_table, resuggest, summary_markdown
from dancetrack.plotting import timeline_figure
from dancetrack.sections import format_sections, parse_sections
from dancetrack.stable_audio import StableAudioError
from dancetrack.styles import style_choices
from dancetrack.theme import css, theme

HAS_KEY = stability_api_key() is not None


def build_settings(analysis, style, extra, sections_text, sfx_mode, sfx_level, section_beat, base_level,
                   fill_quiet, inpaint, backend, seed) -> GenerateSettings:
    try:
        sections = parse_sections(sections_text, analysis.duration)
    except ValueError as e:
        raise gr.Error(str(e)) from None
    return GenerateSettings(
        style_key=style,
        extra_prompt=extra or "",
        sections=sections,
        sfx_mode=sfx_mode,
        sfx_level_db=float(sfx_level),
        section_beat=bool(section_beat),
        base_level_in_section_db=float(base_level),
        fill_quiet=bool(fill_quiet),
        inpaint=bool(inpaint),
        backend=backend,
        seed=int(seed or 0),
    )


def on_analyze(video, style, extra, sensitivity, *gen_args, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a dance video first.")
    try:
        analysis = analyze(video, style, extra or "", sensitivity, progress=lambda f, d: progress(f, desc=d))
    except (NoDancerError, MediaError) as e:
        raise gr.Error(str(e)) from None
    sections_text = format_sections(analysis.suggestions)
    settings = build_settings(analysis, style, extra, sections_text, *gen_args)
    return analysis, timeline_figure(analysis), summary_markdown(analysis, settings), sections_text, hits_table(analysis)


def on_redetect(analysis, style, extra, *gen_args):
    if analysis is None:
        raise gr.Error("Analyze a video first.")
    sections_text = format_sections(resuggest(analysis, style, extra or ""))
    settings = build_settings(analysis, style, extra, sections_text, *gen_args)
    return sections_text, timeline_figure(analysis, settings.sections), summary_markdown(analysis, settings)


def on_settings_change(analysis, style, extra, sections_text, *gen_args):
    """Refresh the timeline and the cost estimate when sections or settings are edited."""
    if analysis is None:
        return gr.skip(), gr.skip()
    try:
        settings = build_settings(analysis, style, extra, sections_text, *gen_args)
    except gr.Error as e:
        gr.Warning(str(e))
        return gr.skip(), gr.skip()
    return timeline_figure(analysis, settings.sections), summary_markdown(analysis, settings)


def on_generate(analysis, style, extra, sections_text, *gen_args, progress=gr.Progress()):
    if analysis is None:
        raise gr.Error("Analyze a video first.")
    settings = build_settings(analysis, style, extra, sections_text, *gen_args)
    try:
        result = generate(analysis, settings, progress=lambda f, d: progress(f, desc=d))
    except (StableAudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    fig = timeline_figure(analysis, settings.sections, result.events)
    return str(result.video_path), str(result.audio_path), fig, result.report


with gr.Blocks(title="DanceTrack Editor") as demo:
    gr.Markdown(
        "# 💃 DanceTrack Editor\n"
        "Upload a dance video, pick a style, and Stable Audio 3 re-scores the track to hit every move.",
        elem_id="header",
    )
    analysis_state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=2):
            video_in = gr.Video(label="1 · Dance video", sources=["upload"])
            style = gr.Dropdown(choices=style_choices(), value="vogue", label="2 · Style to bring in")
            extra = gr.Textbox(
                label="Style prompt (optional)",
                placeholder="e.g. dark and cinematic, with vocal 'ha' chants",
                info="Added to every Stable Audio prompt. For 'Custom' this describes the whole style.",
            )
            sensitivity = gr.Slider(0, 1, value=0.5, step=0.05, label="Hit sensitivity",
                                    info="Higher finds more, softer hits.")
            analyze_btn = gr.Button("Analyze dance", variant="primary", elem_classes="action-btn")
        with gr.Column(scale=3):
            timeline = gr.Plot(label="Timeline")
            summary = gr.Markdown()

    with gr.Row():
        sections_box = gr.Textbox(
            label="3 · Style sections",
            placeholder="0:42-1:05, 1:30-1:45",
            info="Where the new style kicks in. Auto-suggested from the movement; edit freely.",
            scale=4,
        )
        redetect_btn = gr.Button("Re-detect for this style", scale=1)

    with gr.Accordion("Generation settings", open=True):
        with gr.Row():
            backend = gr.Radio(
                [("Stable Audio 3 API", "stability"), ("Offline demo sounds (no credits)", "offline")],
                value="stability" if HAS_KEY else "offline",
                label="Sound source",
            )
            seed = gr.Number(value=1, precision=0, label="Seed", info="Change it to re-roll the sounds.")
        with gr.Row():
            sfx_mode = gr.Radio(
                [("Fill gaps + sections", "gaps"), ("Every hit", "all"), ("Sections only", "sections"), ("No SFX", "off")],
                value="gaps",
                label="Which hits get sound effects",
            )
            sfx_level = gr.Slider(-18, 6, value=-3, step=1, label="SFX level (dB)")
        with gr.Row():
            section_beat = gr.Checkbox(value=True, label="Generate a style beat for each section")
            base_level = gr.Slider(-30, 0, value=-9, step=1, label="Original track inside sections (dB)")
        with gr.Row():
            fill_quiet = gr.Checkbox(value=True, label="Fill quiet parts where the dancer keeps moving")
            inpaint = gr.Checkbox(
                value=False,
                label="Restyle sections by inpainting the song (royalty-free tracks only)",
            )

    generate_btn = gr.Button("Generate soundtrack", variant="primary", elem_classes="action-btn")

    with gr.Row():
        video_out = gr.Video(label="Result")
        audio_out = gr.Audio(label="Edited track", type="filepath")
    report = gr.Markdown()

    with gr.Accordion("Detected hits", open=False):
        hits_df = gr.Dataframe(headers=["Time", "Strength", "Body part", "Music", "On beat"], interactive=False)

    gen_args = [sfx_mode, sfx_level, section_beat, base_level, fill_quiet, inpaint, backend, seed]

    analyze_btn.click(
        on_analyze,
        inputs=[video_in, style, extra, sensitivity, *gen_args],
        outputs=[analysis_state, timeline, summary, sections_box, hits_df],
    )
    redetect_btn.click(
        on_redetect,
        inputs=[analysis_state, style, extra, *gen_args],
        outputs=[sections_box, timeline, summary],
    )
    gr.on(
        [sections_box.submit, sections_box.blur, sfx_mode.change, section_beat.change, fill_quiet.change, inpaint.change],
        on_settings_change,
        inputs=[analysis_state, style, extra, sections_box, *gen_args],
        outputs=[timeline, summary],
    )
    generate_btn.click(
        on_generate,
        inputs=[analysis_state, style, extra, sections_box, *gen_args],
        outputs=[video_out, audio_out, timeline, report],
    )


if __name__ == "__main__":
    demo.launch(theme=theme, css=css, allowed_paths=[str(OUTPUT_DIR)])
