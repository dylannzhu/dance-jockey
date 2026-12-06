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
from dancetrack.pipeline import GenerateSettings, analyze, generate, hits_table, set_style, summary_markdown
from dancetrack.plotting import timeline_figure
from dancetrack.sections import intersect_sections, parse_sections
from dancetrack.stable_audio import StableAudioError
from dancetrack.styles import PRESETS
from dancetrack import studio
from dancetrack.theme import HEADER_HTML, css, theme

HAS_KEY = stability_api_key() is not None
_UI = Path(__file__).parent / "dancetrack"
STUDIO_JS = (_UI / "studio_ui.js").read_text(encoding="utf-8")
STUDIO_CSS = (_UI / "studio_ui.css").read_text(encoding="utf-8")
LANDING_JS = (_UI / "landing.js").read_text(encoding="utf-8")
LANDING_CSS = (_UI / "landing.css").read_text(encoding="utf-8")
# The landing page plays the Toxic Brotherhood clips behind the welcome card, one after another.
REEL_DIR = Path(__file__).parent / "presentation"
REEL = [f"/gradio_api/file={p.resolve().as_posix()}" for p in sorted(REEL_DIR.glob("brhd*.mp4"))]
LANDING_HTML = f"<div data-videos='{json.dumps(REEL)}' hidden></div>"
FONTS_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1'
    '&family=Space+Grotesk:wght@400;500;600&display=swap">'
)


def build_settings(analysis, extra, edit_text, sfx_mode, sfx_level, section_beat, base_level,
                   fill_quiet, inpaint, backend, seed, separate_stems=True, stem_mode="auto",
                   vocals_db=0, drums_db=-12, bass_db=-6, other_db=-4, master_target="stage",
                   sfx_amount="balanced") -> GenerateSettings:
    try:
        edit_regions = parse_sections(edit_text, analysis.duration)
    except ValueError as e:
        raise gr.Error(f"Parts to edit: {e}") from None
    return GenerateSettings(
        extra_prompt=extra or "",
        # Style sections are chosen behind the scenes: where the detected style is danced most
        # clearly, inside the parts to edit. They get the generated style beats.
        sections=suggestions_in_regions(analysis.suggestions, edit_regions),
        edit_regions=edit_regions,
        sfx_mode=sfx_mode,
        sfx_amount=sfx_amount,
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


def run_analysis(video, extra, sensitivity, style_pick, progress):
    try:
        analysis = analyze(video, extra or "", sensitivity, progress=lambda f, d: progress(f, desc=d))
    except (NoDancerError, MediaError) as e:
        raise gr.Error(str(e)) from None
    return set_style(analysis, style_pick) if style_pick in PRESETS else analysis


def style_choices(analysis=None):
    """The style dropdown's options; "Auto" names what the AI detected once a video is analysed."""
    detected = getattr(analysis, "detected_style", None) if analysis is not None else None
    if detected is None:
        auto = "Auto: detect from the dance"
    elif detected.unsure():
        auto = f"Auto: {detected.name}? (unsure, please check)"
    else:
        auto = f"Auto: {detected.name} ({detected.confidence:.0%})"
    return [(auto, "auto"), *[(st.name, key) for key, st in PRESETS.items()]]


def on_analyze(video, extra, sensitivity, style_pick, *gen_args, progress=gr.Progress()):
    """Analyse the dance as soon as a video is uploaded (and again when the hit sensitivity changes)."""
    if not video:
        return None, None, "", None, gr.update(choices=style_choices(), value="auto")
    analysis = run_analysis(video, extra, sensitivity, style_pick, progress)
    settings = build_settings(analysis, extra, *gen_args)
    fig = timeline_figure(analysis, settings.sections, edit_regions=settings.edit_regions)
    return (analysis, fig, summary_markdown(analysis, settings), hits_table(analysis),
            gr.update(choices=style_choices(analysis), value=style_pick))


def on_style_pick(analysis, style_pick, extra, *gen_args):
    """The user corrected (or reset) the dance style: re-place the style sections and update the plan."""
    if analysis is None:
        return gr.skip(), gr.skip(), gr.skip()
    set_style(analysis, style_pick)
    fig, text = on_settings_change(analysis, extra, *gen_args)
    return analysis, fig, text


def suggestions_in_regions(suggestions, edit_regions):
    """Auto-suggested style sections, trimmed to the parts the user wants edited."""
    if not edit_regions:
        return suggestions
    return intersect_sections(suggestions, edit_regions, min_len=0.5)


def on_settings_change(analysis, extra, *gen_args):
    """Refresh the timeline and the cost estimate when the settings change."""
    if analysis is None:
        return gr.skip(), gr.skip()
    try:
        settings = build_settings(analysis, extra, *gen_args)
    except gr.Error as e:
        gr.Warning(str(e))
        return gr.skip(), gr.skip()
    fig = timeline_figure(analysis, settings.sections, edit_regions=settings.edit_regions)
    return fig, summary_markdown(analysis, settings)


def on_generate(analysis, video, sensitivity, style_pick, extra, *gen_args, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a dance video first.")
    if analysis is None or Path(analysis.video_path) != Path(video):  # still analysing, or a new video
        analysis = run_analysis(video, extra, sensitivity, style_pick, progress)
    settings = build_settings(analysis, extra, *gen_args)
    try:
        result = generate(analysis, settings, progress=lambda f, d: progress(f, desc=d))
    except (StableAudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    for warning in result.warnings:  # e.g. Stability AI refused the song for inpainting
        gr.Warning(warning.replace("**", ""), duration=None)  # stays up until closed
    fig = timeline_figure(analysis, settings.sections, result.events, edit_regions=settings.edit_regions)
    generated = str(result.generated_path) if result.generated_path else None
    session = studio.create_session(result.studio)
    report = result.report + "\n\n> 🎛️ **Open the Studio tab** to edit every sound, beat and fill clip by clip."
    studio_value = json.dumps(studio.state(session))
    return (analysis, summary_markdown(analysis, settings), hits_table(analysis), str(result.video_path),
            str(result.audio_path), generated, fig, report, studio_value, session.id)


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
    gr.HTML(LANDING_HTML, js_on_load=LANDING_JS, elem_id="dt-landing-host", padding=False, container=False)
    gr.HTML(HEADER_HTML, elem_id="header", padding=False, container=False)
    studio_sid = gr.State(None)
    with gr.Tabs():
        with gr.Tab("Edit", id="edit"):
            analysis_state = gr.State(None)

            with gr.Row():
                with gr.Column(scale=2):
                    video_in = gr.Video(label="1 · Dance video", sources=["upload"], elem_id="dt-video-in")
                    extra = gr.Textbox(
                        label="Music notes (optional)",
                        placeholder="e.g. dark and cinematic, heavy 808s",
                        info="Added to every Stable Audio prompt. The dance style itself is detected from the video.",
                    )
                    style_pick = gr.Dropdown(
                        style_choices(), value="auto", label="Dance style",
                        info="Detected by AI from the movement. Wrong style? Change it here: the music follows your choice.",
                    )
                    sensitivity = gr.Slider(0, 1, value=0.5, step=0.05, label="Hit sensitivity",
                                            info="Higher finds more, softer hits.")
                with gr.Column(scale=3):
                    timeline = gr.Plot(label="Timeline")
                    summary = gr.Markdown()

            with gr.Row():
                edit_box = gr.Textbox(
                    label="2 · Parts to edit",
                    placeholder="Leave empty to edit the whole video, or e.g. 0:15-0:45, 1:20-1:50",
                    info="Only these parts of the audio are changed. Everything outside them stays exactly as the original.",
                    scale=4,
                )
                whole_btn = gr.Button("Edit whole video", scale=1)

            with gr.Accordion("Generation settings", open=True):
                with gr.Row():
                    backend = gr.Radio(
                        [("Stable Audio 3 API", "stability"), ("Offline demo sounds (no credits)", "offline")],
                        value="stability" if HAS_KEY else "offline",
                        label="Sound source",
                    )
                    seed = gr.Number(value=1, precision=0, label="Seed",
                                     info="Change it to re-roll the sounds.")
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


        with gr.Tab("Studio", id="studio"):
            gr.Markdown(
                "Every generated sound, beat and fill as a clip on a timeline, over the original song split into its parts. "
                "Move, split, trim, copy and paste clips, drag each clip's volume line and fades, mute or solo tracks, swap sounds, "
                "rewrite a prompt and get a new take from Stable Audio: the preview mix updates after each edit. Right-click "
                "a clip for every option. In **✨ Create**, prompt Stable Audio 3 for any new sound and drag it straight onto the "
                "timeline. **Export** renders the mastered track and video.",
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
                separate_stems, stem_mode, vocals_db, drums_db, bass_db, other_db, master_target, sfx_amount]

    # The dance is analysed as soon as it's uploaded; there's no separate button for it.
    analyze_io = dict(inputs=[video_in, extra, sensitivity, style_pick, *gen_args],
                      outputs=[analysis_state, timeline, summary, hits_df, style_pick])
    video_in.upload(lambda: "auto", outputs=style_pick).then(on_analyze, **analyze_io)  # a new dance: detect again
    sensitivity.release(on_analyze, **analyze_io)  # same dance: keep the style the user picked
    video_in.clear(lambda: (None, None, "", None, gr.update(choices=style_choices(), value="auto")),
                   outputs=[analysis_state, timeline, summary, hits_df, style_pick])
    style_pick.input(
        on_style_pick,
        inputs=[analysis_state, style_pick, extra, *gen_args],
        outputs=[analysis_state, timeline, summary],
    )
    gr.on(
        [edit_box.submit, edit_box.blur, sfx_mode.change, sfx_amount.change, section_beat.change, fill_quiet.change, inpaint.change],
        on_settings_change,
        inputs=[analysis_state, extra, *gen_args],
        outputs=[timeline, summary],
    )
    whole_btn.click(lambda: "", outputs=edit_box).then(
        on_settings_change,
        inputs=[analysis_state, extra, *gen_args],
        outputs=[timeline, summary],
    )
    generate_btn.click(
        on_generate,
        inputs=[analysis_state, video_in, sensitivity, style_pick, extra, *gen_args],
        outputs=[analysis_state, summary, hits_df, video_out, audio_out, generated_out, timeline, report, studio_view,
                 studio_sid],
    )
    export_btn.click(
        on_studio_export,
        inputs=[studio_sid],
        outputs=[studio_video, studio_audio, studio_generated, studio_report],
    )


if __name__ == "__main__":
    demo.launch(theme=theme, css=css + LANDING_CSS, head=FONTS_HEAD, allowed_paths=[str(OUTPUT_DIR), str(REEL_DIR)])
