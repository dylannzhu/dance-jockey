"""DanceTrack Editor: re-score a dance video with Stable Audio 3.

Run:  python main.py   then open http://127.0.0.1:7860
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr

from dancetrack.config import OUTPUT_DIR, stability_api_key
from dancetrack.media import MediaError
from dancetrack.motion import NoDancerError
from dancetrack.pipeline import GenerateSettings, analyze, generate, hits_table, resuggest, summary_markdown
from dancetrack.plotting import timeline_figure
from dancetrack.sections import format_sections, intersect_sections, parse_sections
from dancetrack.stable_audio import StableAudioError
from dancetrack import studio
from dancetrack.styles import style_choices
from dancetrack.theme import css, theme

HAS_KEY = stability_api_key() is not None
_UI = Path(__file__).parent / "dancetrack"
STUDIO_JS = (_UI / "studio_ui.js").read_text(encoding="utf-8")
STUDIO_CSS = (_UI / "studio_ui.css").read_text(encoding="utf-8")


def build_settings(analysis, style, extra, sections_text, edit_text, sfx_mode, sfx_level, section_beat, base_level,
                   fill_quiet, inpaint, backend, seed, separate_stems=True, stem_mode="auto",
                   vocals_db=0, drums_db=-12, bass_db=-6, other_db=-4, master_target="stage",
                   sfx_amount="balanced", prompt_writer="auto") -> GenerateSettings:
    try:
        edit_regions = parse_sections(edit_text, analysis.duration)
    except ValueError as e:
        raise gr.Error(f"Parts to edit: {e}") from None
    try:
        sections = parse_sections(sections_text, analysis.duration)
    except ValueError as e:
        raise gr.Error(f"Style sections: {e}") from None
    return GenerateSettings(
        style_key=style,
        extra_prompt=extra or "",
        sections=sections,
        edit_regions=edit_regions,
        sfx_mode=sfx_mode,
        sfx_amount=sfx_amount,
        prompt_writer=prompt_writer,
        sfx_level_db=float(sfx_level),
        section_beat=bool(section_beat),
        base_level_in_section_db=float(base_level),
        fill_quiet=bool(fill_quiet),
        inpaint=bool(inpaint),
        backend=backend,
        seed=int(seed or 0),
        separate_stems=bool(separate_stems),
        stem_mode=stem_mode,
        stem_levels_db={"vocals": float(vocals_db), "drums": float(drums_db), "bass": float(bass_db), "other": float(other_db)},
        master_target=None if master_target == "off" else master_target,
    )


def on_analyze(video, style, extra, sensitivity, *gen_args, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a dance video first.")
    try:
        analysis = analyze(video, style, extra or "", sensitivity, progress=lambda f, d: progress(f, desc=d))
    except (NoDancerError, MediaError) as e:
        raise gr.Error(str(e)) from None
    settings = build_settings(analysis, style, extra, "", *gen_args)
    settings.sections = suggestions_in_regions(analysis.suggestions, settings)
    fig = timeline_figure(analysis, settings.sections, edit_regions=settings.edit_regions)
    return analysis, fig, summary_markdown(analysis, settings), format_sections(settings.sections), hits_table(analysis)


def on_redetect(analysis, style, extra, *gen_args):
    if analysis is None:
        raise gr.Error("Analyze a video first.")
    settings = build_settings(analysis, style, extra, "", *gen_args)
    settings.sections = suggestions_in_regions(resuggest(analysis, style, extra or ""), settings)
    fig = timeline_figure(analysis, settings.sections, edit_regions=settings.edit_regions)
    return format_sections(settings.sections), fig, summary_markdown(analysis, settings)


def suggestions_in_regions(suggestions, settings):
    """Auto-suggested style sections, trimmed to the parts the user wants edited."""
    if not settings.edit_regions:
        return suggestions
    return intersect_sections(suggestions, settings.edit_regions, min_len=0.5)


def on_settings_change(analysis, style, extra, sections_text, *gen_args):
    """Refresh the timeline and the cost estimate when sections or settings are edited."""
    if analysis is None:
        return gr.skip(), gr.skip()
    try:
        settings = build_settings(analysis, style, extra, sections_text, *gen_args)
    except gr.Error as e:
        gr.Warning(str(e))
        return gr.skip(), gr.skip()
    fig = timeline_figure(analysis, settings.sections, edit_regions=settings.edit_regions)
    return fig, summary_markdown(analysis, settings)


def on_generate(analysis, style, extra, sections_text, *gen_args, progress=gr.Progress()):
    if analysis is None:
        raise gr.Error("Analyze a video first.")
    settings = build_settings(analysis, style, extra, sections_text, *gen_args)
    try:
        result = generate(analysis, settings, progress=lambda f, d: progress(f, desc=d))
    except (StableAudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    fig = timeline_figure(analysis, settings.sections, result.events, edit_regions=settings.edit_regions)
    generated = str(result.generated_path) if result.generated_path else None
    session = studio.create_session(result.studio)
    report = result.report + "\n\n> 🎛️ **Open the Studio tab** to edit every sound, beat and fill clip by clip."
    studio_value = json.dumps(studio.state(session))
    return str(result.video_path), str(result.audio_path), generated, fig, report, studio_value, session.id


def studio_edit(payload: dict) -> dict:
    """Called from the studio timeline in the browser with {"sid", "op"}: apply one edit, return the new state."""
    try:
        payload = payload or {}
        return studio.apply_edit(payload.get("sid", ""), payload.get("op") or {})
    except studio.StudioError as e:
        return {"error": str(e)}


def on_studio_export(sid, progress=gr.Progress()):
    if not sid:
        raise gr.Error("Generate a soundtrack first, then edit it in the studio.")
    progress(0.1, desc="Mixing and mastering")
    try:
        out = studio.export(studio.get_session(sid))
    except (studio.StudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    return out["video"], out["audio"], out["generated"], out["report"]


with gr.Blocks(title="DanceTrack Editor") as demo:
    gr.Markdown(
        "# 💃 DanceTrack Editor\n"
        "Upload a dance video, pick a style, and Stable Audio 3 re-scores the track to hit every move.",
        elem_id="header",
    )
    studio_sid = gr.State(None)
    with gr.Tabs():
        with gr.Tab("✏️ Edit", id="edit"):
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
                edit_box = gr.Textbox(
                    label="3 · Parts to edit",
                    placeholder="Leave empty to edit the whole video, or e.g. 0:15-0:45, 1:20-1:50",
                    info="Only these parts of the audio are changed. Everything outside them stays exactly as the original.",
                    scale=4,
                )
                whole_btn = gr.Button("Edit whole video", scale=1)

            with gr.Row():
                sections_box = gr.Textbox(
                    label="4 · Style sections",
                    placeholder="0:42-1:05, 1:30-1:45",
                    info="Where the new style kicks in, inside the parts to edit. Auto-suggested from the movement; edit freely.",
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
                    seed = gr.Number(value=1, precision=0, label="Seed",
                                     info="Change it for new sounds (and, with Claude, fresh prompt ideas).")
                    prompt_writer = gr.Radio(
                        [("Claude (falls back to built-in without a key)", "auto"), ("Built-in", "builtin")],
                        value="auto",
                        label="Who writes the Stable Audio prompts",
                        info="Prompts are written for each video from the song (key, genre, parts) and the dancer's moves.",
                    )
                with gr.Row():
                    sfx_mode = gr.Radio(
                        [("Fill gaps + sections", "gaps"), ("Every hit", "all"), ("Sections only", "sections"), ("No SFX", "off")],
                        value="gaps",
                        label="Which hits get sound effects",
                    )
                    sfx_amount = gr.Radio(
                        [("Minimal", "minimal"), ("Balanced", "balanced"), ("Busy", "busy")],
                        value="balanced",
                        label="How many sound effects",
                        info="Only the strongest moves get one, spaced out so they land. Not every move needs a sound.",
                    )
                    sfx_level = gr.Slider(-18, 6, value=-4, step=1, label="SFX level (dB vs the music)")
                with gr.Row():
                    section_beat = gr.Checkbox(value=True, label="Generate a style beat for each section")
                    base_level = gr.Slider(-30, 0, value=-9, step=1, label="Original track inside sections (dB)",
                                           info="Used when stem separation is off: the whole song goes down by this much.")
                with gr.Row():
                    fill_quiet = gr.Checkbox(value=True, label="Fill quiet parts where the dancer keeps moving")
                    inpaint = gr.Checkbox(
                        value=False,
                        label="Restyle sections by inpainting the song (royalty-free tracks only)",
                    )

            with gr.Accordion("Mix & master", open=True):
                with gr.Row():
                    separate_stems = gr.Checkbox(
                        value=True,
                        label="Separate the original song with AI (vocals / drums / bass / other)",
                        info="Lets each part of the song have its own level, e.g. keep the vocal up while the old drums drop "
                             "under the new beat. Takes a little while on first run, then it's cached.",
                    )
                    stem_mode = gr.Radio(
                        [("Auto: AI decides from what clashes", "auto"), ("Manual levels", "manual")],
                        value="auto",
                        label="Original song levels inside sections",
                    )
                with gr.Row(visible=False) as manual_row:
                    vocals_db = gr.Slider(-40, 6, value=0, step=1, label="Vocals (dB)")
                    drums_db = gr.Slider(-40, 6, value=-12, step=1, label="Drums (dB)")
                    bass_db = gr.Slider(-40, 6, value=-6, step=1, label="Bass (dB)")
                    other_db = gr.Slider(-40, 6, value=-4, step=1, label="Other / melody (dB)")
                master_target = gr.Radio(
                    [("Stage (-11 LUFS)", "stage"), ("Battle / club (-9 LUFS)", "loud"), ("Reference (-14 LUFS)", "reference"),
                     ("Keep original level", "off")],
                    value="stage",
                    label="Master the full track for",
                    info="Loudness-matched and limited to -1 dBTP so it plays cleanly through a PA. "
                         "When only some parts are edited, the rest stays untouched and only peaks are made safe.",
                )
            stem_mode.change(lambda m: gr.update(visible=m == "manual"), inputs=stem_mode, outputs=manual_row)

            generate_btn = gr.Button("Generate soundtrack", variant="primary", elem_classes="action-btn")

            with gr.Row():
                video_out = gr.Video(label="Result")
                with gr.Column():
                    audio_out = gr.Audio(label="Edited track (24-bit WAV)", type="filepath")
                    generated_out = gr.Audio(label="Generated audio only (for the sound desk)", type="filepath")
            report = gr.Markdown()

            with gr.Accordion("Detected hits", open=False):
                hits_df = gr.Dataframe(headers=["Time", "Strength", "Body part", "Music", "On beat"], interactive=False)


        with gr.Tab("🎛️ Studio", id="studio"):
            gr.Markdown(
                "Every generated sound, beat and fill as a clip on a timeline, over the original song split into its parts. "
                "Move clips on the beat, re-level, mute or solo tracks, swap sounds, rewrite a prompt and get a new take "
                "from Stable Audio: the preview mix updates after each edit. **Export** renders the mastered track and video.",
                elem_classes="studio-intro",
            )
            studio_view = gr.HTML(
                value="",
                html_template='<div class="st-root" tabindex="0"></div>',
                css_template=STUDIO_CSS,
                js_on_load=STUDIO_JS,
                server_functions=[studio_edit],
                padding=False,
                container=False,
            )
            export_btn = gr.Button("Export mix & video", variant="primary", elem_classes="action-btn")
            with gr.Row():
                studio_video = gr.Video(label="Studio export")
                with gr.Column():
                    studio_audio = gr.Audio(label="Mastered track (24-bit WAV)", type="filepath")
                    studio_generated = gr.Audio(label="Generated audio only", type="filepath")
            studio_report = gr.Markdown()

    gen_args = [edit_box, sfx_mode, sfx_level, section_beat, base_level, fill_quiet, inpaint, backend, seed,
                separate_stems, stem_mode, vocals_db, drums_db, bass_db, other_db, master_target, sfx_amount, prompt_writer]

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
        [sections_box.submit, sections_box.blur, edit_box.submit, edit_box.blur, sfx_mode.change, sfx_amount.change, section_beat.change, fill_quiet.change, inpaint.change],
        on_settings_change,
        inputs=[analysis_state, style, extra, sections_box, *gen_args],
        outputs=[timeline, summary],
    )
    whole_btn.click(lambda: "", outputs=edit_box).then(
        on_settings_change,
        inputs=[analysis_state, style, extra, sections_box, *gen_args],
        outputs=[timeline, summary],
    )
    generate_btn.click(
        on_generate,
        inputs=[analysis_state, style, extra, sections_box, *gen_args],
        outputs=[video_out, audio_out, generated_out, timeline, report, studio_view, studio_sid],
    )
    export_btn.click(
        on_studio_export,
        inputs=[studio_sid],
        outputs=[studio_video, studio_audio, studio_generated, studio_report],
    )


if __name__ == "__main__":
    demo.launch(theme=theme, css=css, allowed_paths=[str(OUTPUT_DIR)])
