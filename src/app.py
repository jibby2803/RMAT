"""Simple Gradio demo: upload a video + task description -> annotation json + annotated video.

    terminal 1:  GPU_MEM_UTIL=0.75 bash scripts/host_vlm.sh
    terminal 2:  bash scripts/app.sh            (http://localhost:7860)
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import gradio as gr

from src.config import Config
from src.visualize import visualize_annotation
from src.pipeline import AnnotationPipeline
from src.utils.logger import get_logger

log = get_logger("rmat.app")

CFG = Config()
# uploads must live under vLLM's --allowed-local-media-path (sample_data/), see host_vlm.sh
UPLOAD_DIR = CFG.root / "sample_data" / "uploads"
EXAMPLES = [
    [str(CFG.root / "sample_data/videos/episode_01.mp4"), "Pick up an ear of corn and place it onto a yellow plate"],
    [str(CFG.root / "sample_data/videos/episode_00.mp4"),
     "Pick up a toothbrush, scrub the inner rim of a metal tray, and return it to the table"],
]

_pipeline: AnnotationPipeline | None = None


def get_pipeline() -> AnnotationPipeline:
    global _pipeline
    if _pipeline is None:  # loads the VLM client + SAM2 once
        _pipeline = AnnotationPipeline(CFG)
    return _pipeline


def _summary(ann: dict) -> dict:
    """Annotation without the per-frame SAM2 lists (those are in the downloadable json)."""
    out = {k: v for k, v in ann.items() if k != "sam2"}
    if ann.get("sam2"):
        out["sam2"] = {
            group: {label: {"obj_id": o["obj_id"], **({"type": o["type"]} if "type" in o else {}),
                            "prompt_frames": o["prompt_frames"],
                            **{k: v for k, v in o["track"].items() if k not in ("centroids", "areas")}}
                    for label, o in ann["sam2"][group].items()}
            for group in ("objects", "robot") if ann["sam2"].get(group)
        }
    return out


def _stage_upload(video_file: str) -> Path:
    src = Path(video_file)
    if src.resolve().is_relative_to((CFG.root / "sample_data").resolve()):
        return src  # an example video, already reachable by vLLM
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", src.stem) or "video"
    dst = UPLOAD_DIR / f"{stem}{src.suffix.lower() or '.mp4'}"
    shutil.copy(src, dst)
    return dst


def annotate(video_file: str | None, task: str, progress=gr.Progress()):
    if not video_file:
        raise gr.Error("Upload a video first.")
    if not task or not task.strip():
        raise gr.Error("Enter a task description.")

    video_path = _stage_upload(video_file)
    pipe = get_pipeline()

    def cb(i, n, step):
        progress(i / (n + 1), desc=f"{step} ({i + 1}/{n})")

    ann = pipe.annotate(video_path, task.strip(), progress_cb=cb)
    progress(len(pipe.steps) / (len(pipe.steps) + 1), desc="rendering video")
    vis = visualize_annotation(ann, CFG.output_dir / "vis")

    json_path = CFG.output_dir / f"{ann['video']['name']}.json"
    status = "Done." if not ann["errors"] else f"Finished with errors: {ann['errors']}"
    return vis.get("video"), vis.get("keyframes"), _summary(ann), str(json_path), status


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="RMAT") as demo:
        gr.Markdown("## RMAT: Robotic Manipulation Annotator Tool\nVLM (objects, robot parts, keyframe boxes, "
                    "subtasks, actions) + SAM2 (boxes, masks, tracks for every frame).")
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="Input video", sources=["upload"])
                task_in = gr.Textbox(label="Task description", lines=2,
                                     placeholder="e.g. Pick up the red cube and place it on the plate")
                run_btn = gr.Button("Annotate", variant="primary")
                status = gr.Markdown()
                gr.Examples(EXAMPLES, inputs=[video_in, task_in])
            with gr.Column(scale=1):
                video_out = gr.Video(label="Annotated video")
                keyframes_out = gr.Image(label="VLM keyframe boxes (objects + robot)", type="filepath")
                json_file = gr.File(label="Annotation json")
        json_out = gr.JSON(label="Annotation (per-frame SAM2 data only in the json file)")

        run_btn.click(annotate, inputs=[video_in, task_in],
                      outputs=[video_out, keyframes_out, json_out, json_file, status])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="public gradio link")
    args = p.parse_args()

    log.info("VLM: %s | output: %s", CFG.vlm_base_url, CFG.output_dir)
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share, show_error=True,
        allowed_paths=[str(CFG.output_dir), str(CFG.root / "sample_data")],
    )


if __name__ == "__main__":
    main()
