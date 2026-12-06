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
from dancetrack.pipeline import (
    intensify,
    GenerateSettings, analyze, edit_regions, freeze_spans, generate, guide_preview, hits_table, set_style,
    summary_markdown,
)
from dancetrack.rhythm_guide import GuideError, strength_for
from dancetrack.plotting import timeline_figure
from dancetrack.sections import intersect_sections, parse_sections
from dancetrack.stable_audio import StableAudioError, refused_before
from dancetrack.styles import PRESETS
from dancetrack import studio
from dancetrack.daw_export import export_daw, export_midi
from dancetrack.theme import css, theme
from dancetrack.edit_art import (
    BRAND_HTML, DISCO_ART, DJ_ART, ENCORE_HTML, GIFT_HTML, LAPTOP_HTML, MIX_HINT, MIXER_ART, SCREEN_STAND, SCREEN_TOP,
    SPEAKER_EDIT, SPEAKER_GEN, TARGET_HTML, THEATRE_FLOOR, THEATRE_TOP, VINYL_HTML, heading,
)

HAS_KEY = stability_api_key() is not None
_UI = Path(__file__).parent / "dancetrack"
STUDIO_JS = (_UI / "studio_ui.js").read_text(encoding="utf-8")
STUDIO_CSS = (_UI / "studio_ui.css").read_text(encoding="utf-8")
LANDING_JS = (_UI / "landing.js").read_text(encoding="utf-8")
LANDING_CSS = (_UI / "landing.css").read_text(encoding="utf-8")
EDIT_JS = (_UI / "edit_page.js").read_text(encoding="utf-8")
EDIT_CSS = (_UI / "edit_page.css").read_text(encoding="utf-8")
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
                   sfx_amount="balanced", freeze_cuts="off", rhythm_guide="off", guide_rec=None,
                   guide_follow=0.5, soundtrack="edit", adventure="faithful") -> GenerateSettings:
    try:
        edit_regions = parse_sections(edit_text, analysis.duration)
    except ValueError as e:
        raise gr.Error(f"Parts to edit: {e}") from None
    if soundtrack == "new":  # a new track is the whole soundtrack: there are no parts to keep
        edit_regions = []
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
        freeze_cuts=freeze_cuts or "off",
        inpaint=bool(inpaint),
        backend=backend,
        seed=int(seed or 0),
        separate_stems=bool(separate_stems),
        stem_mode=stem_mode,
        stem_levels_db={"vocals": float(vocals_db), "drums": float(drums_db), "bass": float(bass_db), "other": float(other_db)},
        master_target=None if master_target == "off" else master_target,
        rhythm_guide=rhythm_guide or "off",
        guide_recording=guide_rec or "",
        guide_follow=float(guide_follow if guide_follow is not None else 0.5),
        soundtrack=soundtrack if soundtrack in ("edit", "new") else "edit",
        adventure=adventure if adventure in ("faithful", "bold", "experimental") else "faithful",
    )


def soundtrack_default(analysis):
    """For a newly uploaded video: edit its song, unless Stability has refused this song as copyrighted
    before, in which case it gets a new track from the dance."""
    if analysis is None or analysis.music.silent:
        return "edit"
    return "new" if refused_before(analysis.audio_path) else "edit"


def figure(analysis, settings, events=None):
    """The timeline: music, dance, hits, style sections and the freezes the music can stop for."""
    settings = intensify(settings)  # the freezes the chosen sound character cuts the music on
    freezes = freeze_spans(analysis, edit_regions(analysis, settings))
    return timeline_figure(analysis, settings.sections, events, edit_regions=settings.edit_regions,
                           freezes=freezes, freeze_cuts=settings.freeze_cuts != "off")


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
    fig = figure(analysis, settings)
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
    fig = figure(analysis, settings)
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
    fig = figure(analysis, settings, result.events)
    generated = str(result.generated_path) if result.generated_path else None
    session = studio.create_session(result.studio)
    report = result.report + "\n\n> 🎛️ **Open the Studio tab** to edit every sound, beat and fill clip by clip."
    studio_value = json.dumps(studio.state(session))
    try:
        midi = export_midi(session)["midi"]
    except Exception:  # noqa: BLE001 - the MIDI is a bonus: never lose a finished track over it
        midi = None
    return (analysis, summary_markdown(analysis, settings), hits_table(analysis), str(result.video_path),
            str(result.audio_path), generated, fig, report, studio_value, session.id,
            gr.update(value=midi, visible=midi is not None),
            gr.update(value=guide) if (guide := next((l.meta["guide"] for l in result.layers if l.meta.get("guide")), None))
            else gr.skip(),
            # Stability refused the song part-way through an edit, so it became a new track: show that choice.
            "new" if result.studio is not None and result.studio.settings.soundtrack != settings.soundtrack else gr.skip())


def follow_info(follow) -> str:
    """The 'How tightly' slider's note: what it does, and the Stable Audio strength it sends."""
    return ("Tight keeps more of the guide's rhythm (and a little of its sound); loose gives Stable Audio more "
            f"freedom. Sends strength {strength_for(float(follow)):.2f} (0 = the guide back, 1 = ignore it). "
            "It changes the generated beat, not the guide you hear below.")


def on_guide_preview(analysis, extra, *gen_args):
    """Build the rhythm guide for the first section and play it: no Stable Audio call, no credits."""
    if analysis is None:
        raise gr.Error("Upload a dance video first.")
    settings = build_settings(analysis, extra, *gen_args)
    try:
        path, span = guide_preview(analysis, settings)
    except GuideError as e:
        raise gr.Error(str(e)) from None
    return gr.update(value=str(path), label=f"Rhythm guide, {span} (what Stable Audio hears)")


def studio_edit(payload: dict) -> dict:
    """Called from the studio timeline in the browser with {"sid", "op"}: apply one edit, return the new state."""
    try:
        payload = payload or {}
        return studio.apply_edit(payload.get("sid", ""), payload.get("op") or {})
    except studio.StudioError as e:
        return {"error": str(e)}


def on_studio_export(sid, progress=gr.Progress()):
    if not sid:
        raise gr.Error("Generate a draft first, then edit it in the studio.")
    progress(0.1, desc="Mixing and mastering")
    try:
        out = studio.export(studio.get_session(sid))
    except (studio.StudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    return out["video"], out["audio"], out["generated"], out["report"]


def on_midi_export(sid):
    """The dancer's hits, the sound effects and the clip arrangement as a MIDI file, after the studio edits."""
    if not sid:
        raise gr.Error("Generate a draft first, then export it from the studio.")
    try:
        out = export_midi(studio.get_session(sid))
    except (studio.StudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    return gr.update(value=out["midi"], visible=True), out["report"]


def on_daw_export(sid, progress=gr.Progress()):
    """Every track, the kit, the hits as MIDI and the prompts, zipped for Ableton / Logic / FL."""
    if not sid:
        raise gr.Error("Generate a draft first, then export it from the studio.")
    progress(0.1, desc="Rendering each track for your DAW")
    try:
        out = export_daw(studio.get_session(sid))
    except (studio.StudioError, MediaError) as e:
        raise gr.Error(str(e)) from None
    return gr.update(value=out["zip"], visible=True), out["report"]


with gr.Blocks(title="DanceTrack Editor") as demo:
    gr.HTML(LANDING_HTML, js_on_load=LANDING_JS, elem_id="dt-landing-host", padding=False, container=False)
    gr.HTML(BRAND_HTML, js_on_load=EDIT_JS, elem_id="header", padding=False, container=False)
    studio_sid = gr.State(None)
    with gr.Tabs():
        with gr.Tab("Edit", id="edit", elem_id="dj-edit-tab"):
            analysis_state = gr.State(None)

            # The stage: the dance on a film-set screen, with the four props that set up the prompt around it.
            # Each prop wraps the same Gradio input as before; edit_page.js only drives those inputs.
            with gr.Row(elem_classes="dj-section dj-stage", equal_height=False):
                with gr.Column(elem_classes="dj-side dj-left", min_width=220, scale=1):
                    with gr.Column(elem_classes="dj-widget dj-disco"):
                        gr.HTML(DISCO_ART, padding=False, container=False, elem_classes="dj-art-host")
                        style_pick = gr.Dropdown(
                            style_choices(), value="auto", label="Dance style", elem_id="dj-style",
                            info="Detected by AI from the movement. Wrong style? Change it here: the music follows your choice.",
                        )
                    with gr.Column(elem_classes="dj-widget dj-deck"):
                        gr.HTML(DJ_ART, padding=False, container=False, elem_classes="dj-art-host")
                        extra = gr.Textbox(
                            label="Music notes (optional)", elem_id="dj-notes", lines=2,
                            placeholder="e.g. dark and cinematic, heavy 808s",
                            info="Added to every Stable Audio prompt. The dance style itself is detected from the video.",
                        )
                with gr.Column(elem_classes="dj-screen-col", min_width=320, scale=1):
                    gr.HTML(SCREEN_TOP, padding=False, container=False)
                    video_in = gr.Video(label="1 · Reference video (the dance is your brief)", sources=["upload"], elem_id="dt-video-in")
                    gr.HTML(SCREEN_STAND, padding=False, container=False, elem_classes="dj-stand-host")
                with gr.Column(elem_classes="dj-side dj-right", min_width=260, scale=1):
                    with gr.Column(elem_classes="dj-widget dj-mixer"):
                        gr.HTML(MIXER_ART + TARGET_HTML, padding=False, container=False, elem_classes="dj-art-host")
                        sensitivity = gr.Slider(0, 1, value=0.5, step=0.05, label="Hit sensitivity", elem_id="dj-sens",
                                                info="Higher finds more, softer hits.")
                    with gr.Column(elem_classes="dj-widget-open dj-laptop"):
                        gr.HTML(LAPTOP_HTML, padding=False, container=False)
                        with gr.Row(elem_classes="dj-laptop-row"):
                            edit_box = gr.Textbox(
                                label="2 · Parts to edit", elem_id="dj-parts",
                                placeholder="Leave empty to edit the whole video, or e.g. 0:15-0:45, 1:20-1:50",
                                info="Only these parts of the audio are changed. Everything outside them stays exactly as the original.",
                                scale=3,
                            )
                            whole_btn = gr.Button("Edit whole video", scale=1, elem_id="dj-whole")

            # Scroll down, reel by reel: what the AI read, the rest of the settings, then the result.
            with gr.Column(elem_classes="dj-section dj-read"):
                gr.HTML(heading("the read", "What the AI heard and saw: the song, the dance, every hit"),
                        padding=False, container=False)
                with gr.Column(elem_classes="dj-card"):
                    timeline = gr.Plot(label="Timeline")
                    summary = gr.Markdown()

            with gr.Column(elem_classes="dj-section dj-mix"):
                gr.HTML(heading("the mix", "Soundtrack, rhythm and how it all sits together"),
                        padding=False, container=False)
                soundtrack = gr.Radio(
                    [("Edit my song", "edit"), ("New track from the dance", "new")],
                    value="edit", label="Soundtrack", elem_id="dt-soundtrack",
                    info="Edit my song: your song, restyled and accented. New track from the dance: Stable Audio 3 "
                         "writes an original track on your song's tempo and beats, so every hit still lands; the "
                         "song itself isn't used (for songs that aren't royalty-free; chosen for you when Stability "
                         "has flagged one). It covers the whole video.",
                )
                adventure = gr.Radio(
                    [("Faithful", "faithful"), ("Bold", "bold"), ("Experimental", "experimental")],
                    value="faithful", label="Sound character", elem_id="dt-adventure",
                    info="How far the edit oversteps your song. Faithful: a few well-placed sounds. Bold: sound "
                         "effects on most moves, louder, a twist on each, the song further down under the beats, and "
                         "it cuts out when the dancer freezes. Experimental: a sound on nearly every move (light ticks "
                         "on the small ones), the beats take over, and the song drops out before each big hit. "
                         "Everything stays on the beat. Bold and Experimental design 4-5 sounds (more credits).",
                )

                with gr.Group():
                    gr.Markdown(
                        "**3 · Rhythm guide** (Stable Audio 3 audio-to-audio). Give Stable Audio a rough rhythm and the "
                        "beats it makes hit where the rhythm does: the movement shapes the music directly, not just its "
                        "description.",
                        elem_classes="guide-intro",
                    )
                    with gr.Row():
                        rhythm_guide = gr.Radio(
                            [("Off: from the prompt only", "off"), ("The dancer's hits", "dancer"),
                             ("Your recorded rhythm", "recording")],
                            value="off", label="Beats follow", scale=2,
                        )
                        guide_follow = gr.Slider(
                            0, 1, value=0.5, step=0.05, label="How tightly", scale=2, interactive=False,
                            info=follow_info(0.5),
                        )
                    guide_rec = gr.Audio(
                        sources=["microphone", "upload"], type="filepath", visible=False,
                        label="Your rhythm: beatbox, clap or tap a bar or two. It's fitted to the song's tempo and looped from the bar line.",
                    )
                    with gr.Row():
                        guide_btn = gr.Button("Hear the guide (free, no Stable Audio call)", scale=1)
                        guide_audio = gr.Audio(label="Rhythm guide (what Stable Audio hears)", type="filepath",
                                               interactive=False, scale=3)

                with gr.Accordion("Generation settings", open=False):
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
                            label="Accents: which hits get a sound",
                        )
                        sfx_amount = gr.Radio(
                            [("Minimal", "minimal"), ("Balanced", "balanced"), ("Busy", "busy")],
                            value="balanced",
                            label="Accent density",
                            info="Only the strongest moves get one, spaced out so they land. Not every move needs a sound.",
                        )
                        sfx_level = gr.Slider(-18, 6, value=-4, step=1, label="Accent level (dB vs the song)")
                    with gr.Row():
                        section_beat = gr.Checkbox(value=True, label="Generate a style beat for each section")
                        base_level = gr.Slider(-30, 0, value=-9, step=1, label="Original track inside sections (dB)",
                                               info="Used when stem separation is off: the whole song goes down by this much.")
                    with gr.Row():
                        freeze_cuts = gr.Radio(
                            [("Music plays on", "off"), ("Music cuts out", "cut"), ("Tape stop", "tapestop")],
                            value="off",
                            label="When the dancer freezes",
                            info="The music stops while the dancer holds a freeze and comes back, in time, when they move.",
                        )
                    with gr.Row():
                        fill_quiet = gr.Checkbox(value=True, label="Fill quiet parts where the dancer keeps moving")
                        inpaint = gr.Checkbox(
                            value=False,
                            label="Restyle sections by inpainting the song (royalty-free tracks only)",
                        )

                with gr.Accordion("Mix & master", open=False):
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
                gr.HTML(MIX_HINT, padding=False, container=False)

            # The drop, shown after the loading screen: the result on a theatre screen, a speaker either side.
            with gr.Row(elem_classes="dj-section dj-stage dj-drop dj-after", equal_height=False):
                with gr.Column(elem_classes="dj-side dj-left", min_width=220, scale=1):
                    with gr.Column(elem_classes="dj-widget dj-speaker"):
                        gr.HTML(SPEAKER_EDIT, padding=False, container=False, elem_classes="dj-art-host")
                        audio_out = gr.Audio(label="Edited track (24-bit WAV)", type="filepath")
                    with gr.Column(elem_classes="dj-gift"):
                        gr.HTML(GIFT_HTML, padding=False, container=False)
                        midi_out = gr.File(label="MIDI: the dancer's hits + sounds, to remix in your DAW", visible=False)
                with gr.Column(elem_classes="dj-screen-col dj-theatre", min_width=320, scale=1):
                    gr.HTML(THEATRE_TOP, padding=False, container=False)
                    video_out = gr.Video(label="Result", elem_id="dj-result")
                    gr.HTML(THEATRE_FLOOR, padding=False, container=False, elem_classes="dj-floor-host")
                with gr.Column(elem_classes="dj-side dj-right", min_width=260, scale=1):
                    with gr.Column(elem_classes="dj-widget dj-speaker"):
                        gr.HTML(SPEAKER_GEN, padding=False, container=False, elem_classes="dj-art-host")
                        generated_out = gr.Audio(label="Generated layer only (stem)", type="filepath")
                    gr.HTML(ENCORE_HTML, padding=False, container=False)

            with gr.Column(elem_classes="dj-section dj-notes dj-after"):
                gr.HTML(heading("liner notes", "How your drop was made, and every hit the AI caught"),
                        padding=False, container=False)
                with gr.Column(elem_classes="dj-card"):
                    report = gr.Markdown()
                    with gr.Accordion("Detected hits", open=False):
                        hits_df = gr.Dataframe(headers=["Bar.beat", "Time", "Strength", "Body part", "Music", "On beat"], interactive=False)

            # The record in the corner is the Generate button: it stays on screen like the title.
            gr.HTML(VINYL_HTML, padding=False, container=False, elem_id="dj-vinyl-host")
            generate_btn = gr.Button("Generate draft", variant="primary", elem_classes="action-btn", elem_id="dj-generate")


        with gr.Tab("Studio", id="studio", elem_id="dj-studio-tab"):
            gr.Markdown(
                "Every generated sound, beat and fill as a clip on a timeline, over the original song split into its parts. "
                "Move, split, trim, copy and paste clips, drag each clip's volume line and fades, mute or solo tracks, swap sounds, "
                "rewrite a prompt and get a new take from Stable Audio: the preview mix updates after each edit. Right-click "
                "a clip for every option. In **✨ Create**, prompt Stable Audio 3 for any new sound and drag it straight onto the "
                "timeline. **Export mix & video** renders the mastered track and video; **Download MIDI** gives the dancer's hits, the sounds "
                "and the clip arrangement as MIDI, edits included, to play with your own sounds; **Export for DAW** gives you every track "
                "as its own WAV from 0:00, the one-shot kit, a MIDI file of the dancer's hits and every prompt, "
                "to finish the track in Ableton, Logic or FL.",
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
            with gr.Row():
                export_btn = gr.Button("Export mix & video", variant="primary", elem_classes="action-btn")
                midi_btn = gr.Button("Download MIDI", variant="secondary", elem_classes="action-btn")
                daw_btn = gr.Button("Export for DAW (stems + MIDI + kit)", variant="primary", elem_classes="action-btn")
            with gr.Row():
                midi_file = gr.File(label="MIDI (hits, sounds, clips)", visible=False)
                daw_file = gr.File(label="DAW project (zip)", visible=False)
            with gr.Row():
                studio_video = gr.Video(label="Studio export")
                with gr.Column():
                    studio_audio = gr.Audio(label="Mastered track (24-bit WAV)", type="filepath")
                    studio_generated = gr.Audio(label="Generated layer only (stem)", type="filepath")
            studio_report = gr.Markdown()

    gen_args = [edit_box, sfx_mode, sfx_level, section_beat, base_level, fill_quiet, inpaint, backend, seed,
                separate_stems, stem_mode, vocals_db, drums_db, bass_db, other_db, master_target, sfx_amount,
                freeze_cuts, rhythm_guide, guide_rec, guide_follow, soundtrack, adventure]
    # The slider only means something with a guide: it's greyed out while the beats come from the prompt alone.
    rhythm_guide.change(lambda k: (gr.update(visible=k == "recording"), gr.update(interactive=k != "off")),
                        inputs=rhythm_guide, outputs=[guide_rec, guide_follow])
    guide_follow.release(lambda f: gr.update(info=follow_info(f)), inputs=guide_follow, outputs=guide_follow)
    guide_btn.click(on_guide_preview, inputs=[analysis_state, extra, *gen_args], outputs=guide_audio)

    # The dance is analysed as soon as it's uploaded; there's no separate button for it.
    analyze_io = dict(inputs=[video_in, extra, sensitivity, style_pick, *gen_args],
                      outputs=[analysis_state, timeline, summary, hits_df, style_pick])
    # A new dance: detect again, and pick the soundtrack (a new track if the song was flagged as copyrighted).
    video_in.upload(lambda: "auto", outputs=style_pick).then(on_analyze, **analyze_io).then(
        soundtrack_default, inputs=analysis_state, outputs=soundtrack)
    sensitivity.release(on_analyze, **analyze_io)  # same dance: keep the style the user picked
    video_in.clear(lambda: (None, None, "", None, gr.update(choices=style_choices(), value="auto")),
                   outputs=[analysis_state, timeline, summary, hits_df, style_pick])
    style_pick.input(
        on_style_pick,
        inputs=[analysis_state, style_pick, extra, *gen_args],
        outputs=[analysis_state, timeline, summary],
    )
    gr.on(
        [edit_box.submit, edit_box.blur, sfx_mode.change, sfx_amount.change, section_beat.change, fill_quiet.change, inpaint.change,
         freeze_cuts.change, soundtrack.change],
        on_settings_change,
        inputs=[analysis_state, extra, *gen_args],
        outputs=[timeline, summary],
    )
    whole_btn.click(lambda: "", outputs=edit_box).then(
        on_settings_change,
        inputs=[analysis_state, extra, *gen_args],
        outputs=[timeline, summary],
    )
    generating = generate_btn.click(
        on_generate,
        inputs=[analysis_state, video_in, sensitivity, style_pick, extra, *gen_args],
        outputs=[analysis_state, summary, hits_df, video_out, audio_out, generated_out, timeline, report, studio_view,
                 studio_sid, midi_out, guide_audio, soundtrack],
    )
    # Browser only: lift the loading screen onto the drop when the draft is ready (an error closes it in edit_page.js).
    generating.success(None, js="() => { window.__djDrop && window.__djDrop.done(); }")
    midi_btn.click(on_midi_export, inputs=[studio_sid], outputs=[midi_file, studio_report])
    daw_btn.click(on_daw_export, inputs=[studio_sid], outputs=[daw_file, studio_report])
    export_btn.click(
        on_studio_export,
        inputs=[studio_sid],
        outputs=[studio_video, studio_audio, studio_generated, studio_report],
    )


if __name__ == "__main__":
    demo.launch(theme=theme, css=css + LANDING_CSS + EDIT_CSS, head=FONTS_HEAD, allowed_paths=[str(OUTPUT_DIR), str(REEL_DIR)])
