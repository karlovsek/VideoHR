"""VideoHR local web UI (Gradio). Run: python app.py  ->  http://127.0.0.1:7860"""

from __future__ import annotations

import dataclasses
import sys
from datetime import datetime

import gradio as gr

from vhr.config import METHODS, OUTPUT_DIR, AnalysisConfig, parse_time
from vhr.magnify import PRESETS, default_out_path, resolve_source, run_magnify
from vhr.pipeline import run

INTRO = """
# VideoHR - camera-based heart rate & arousal
Paste a YouTube URL **or** upload a video. The app finds the face, extracts the pulse signal
from skin colour (rPPG), and estimates **heart rate**, a **signal confidence** and a
**physiological arousal index** relative to the person's own baseline in the clip.

> **This is not a lie detector.** Elevated arousal can come from stress, excitement, anger,
> speaking, or simply poor video quality. Values with low confidence are shown in grey.
"""


def analyze(url, upload, start, end, method, analysis_width, render, progress=gr.Progress()):
    url = (url or "").strip() or None
    file = upload if upload else None
    if url and file:
        raise gr.Error("Use either a URL or an uploaded file, not both.")
    if not url and not file:
        raise gr.Error("Provide a YouTube URL or upload a video file.")
    try:
        cfg = AnalysisConfig(url=url, file=file, start=parse_time(start), end=parse_time(end),
                             method=method, analysis_width=int(analysis_width),
                             render_video=bool(render))
        result = run(cfg, lambda f, m: progress(f, desc=m))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    f = result.files
    video = str(f["video"]) if "video" in f else None
    return (video, result.summary_md, str(f["png"]),
            [str(f["json"]), str(f["csv"]), str(f["md"])] + ([video] if video else []))


MAG_INTRO = """
### Video magnification (Eulerian / phase-based)
Reveal invisible changes: the **pulse colour** in a face (Eulerian colour magnification,
Wu et al. 2012) or **tiny motions** such as the wrist pulse (linear EVM, or the phase-based
Riesz pyramid of Wadhwa et al. 2014, which allows larger amplification with less noise).
Presets `face`, `wrist`, `baby`, `face2-*` reproduce the MIT SIGGRAPH 2012 results on the
authors' videos. For your own clips use `pulse-auto` (+ *Stabilise face* if the person moves
or talks) or `wrist-riesz` for small motions. Requires a steady camera; keep clips short
(the clip is processed in memory).
"""


def preset_desc(name: str) -> str:
    return f"**{name}** - {PRESETS[name].describe()}"


def magnify_ui(url, upload, preset, alpha, start, end, max_width, side_by_side, face_mask,
               stabilize, progress=gr.Progress()):
    try:
        src = resolve_source((url or "").strip() or None, upload or None,
                             lambda f, m: progress(f, desc=m))
        params = PRESETS[preset]
        if alpha:
            params = dataclasses.replace(params, alpha=float(alpha))
        result = run_magnify(src, params, default_out_path(src, preset, timestamp=True),
                             parse_time(start), parse_time(end), bool(side_by_side),
                             int(max_width) or None, bool(face_mask), bool(stabilize),
                             lambda f, m: progress(f, desc=m))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    return str(result.path), f"{preset_desc(preset)}\n\n{result.describe()}"


def build_magnify_tab() -> None:
    gr.Markdown(MAG_INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            url = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
            upload = gr.File(label="...or upload a video", file_types=["video"], type="filepath")
            preset = gr.Dropdown(list(PRESETS), value="pulse-auto", label="Preset")
            preset_info = gr.Markdown(preset_desc("pulse-auto"))
            alpha = gr.Number(value=None, label="Amplification alpha (empty = preset)")
            with gr.Row():
                start = gr.Textbox(label="Start (s or mm:ss)", placeholder="0:00")
                end = gr.Textbox(label="End", placeholder="e.g. 0:15")
            max_width = gr.Slider(0, 1280, value=640, step=32,
                                  label="Downscale to width (0 = original)")
            with gr.Row():
                sbs = gr.Checkbox(value=True, label="Side by side")
                mask = gr.Checkbox(value=False, label="Face skin only")
                stab = gr.Checkbox(value=False, label="Stabilise face (colour)")
            go = gr.Button("Magnify", variant="primary")
        with gr.Column(scale=2):
            video = gr.Video(label="Magnified video")
            info = gr.Markdown()
    preset.change(preset_desc, preset, preset_info)
    go.click(magnify_ui, [url, upload, preset, alpha, start, end, max_width, sbs, mask, stab],
             [video, info])


def build_hr_tab() -> None:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            url = gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
            upload = gr.File(label="...or upload a video", file_types=["video"], type="filepath")
            with gr.Row():
                start = gr.Textbox(label="Start (s or mm:ss)", placeholder="0:00")
                end = gr.Textbox(label="End (s or mm:ss)", placeholder="end of video")
            with gr.Row():
                method = gr.Dropdown(list(METHODS), value="pos", label="rPPG method",
                                     info="pos = best (default); chrom = second opinion, "
                                          "e.g. warm light; green = baseline only")
                width = gr.Slider(320, 1280, value=640, step=32, label="Analysis width (px)")
            render = gr.Checkbox(value=True, label="Render annotated video")
            go = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=2):
            video = gr.Video(label="Annotated video")
            summary = gr.Markdown()
    timeline = gr.Image(label="Timeline", type="filepath")
    files = gr.File(label="Downloads", file_count="multiple")
    go.click(analyze, [url, upload, start, end, method, width, render],
             [video, summary, timeline, files])


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="VideoHR") as demo:
        with gr.Tab("Heart rate & arousal"):
            build_hr_tab()
        with gr.Tab("Video magnification"):
            build_magnify_tab()
    return demo


if __name__ == "__main__":
    build_ui().queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser="--no-browser" not in sys.argv,
                              allowed_paths=[str(OUTPUT_DIR)])
