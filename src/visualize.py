"""Render visualizations from saved annotation json files (no VLM / GPU needed).

    python -m src.visualize sample_data/output/episode_00.json
    python -m src.visualize sample_data/output/*.json --out-dir sample_data/output/vis
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Config
from src.utils.logger import get_logger
from src.utils.output_processor import load_annotation
from src.utils.visualizer import render_annotation_video, visualize_keyframe_detections

log = get_logger("rmat.visualize")


def visualize_annotation(annotation: dict, out_dir: str | Path) -> dict:
    """Writes <name>_keyframes.jpg and <name>_annotated.mp4 into out_dir."""
    out_dir = Path(out_dir)
    video_path = annotation["video"]["path"]
    name = annotation["video"]["name"]
    outputs = {}
    kfd = [annotation.get("keyframe_detections"), annotation.get("robot_keyframe_detections")]
    if any(kfd):
        p = out_dir / f"{name}_keyframes.jpg"
        visualize_keyframe_detections(video_path, [d for d in kfd if d], save_path=p)
        outputs["keyframes"] = str(p)
    if annotation.get("sam2") or annotation.get("subtasks"):
        p = out_dir / f"{name}_annotated.mp4"
        render_annotation_video(video_path, annotation, p)
        outputs["video"] = str(p)
    for k, v in outputs.items():
        log.info("[%s] %s -> %s", name, k, v)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("annotations", nargs="+", help="annotation json file(s)")
    p.add_argument("--out-dir", default=None, help="default: <output_dir>/vis")
    args = p.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else Config().output_dir / "vis"
    for path in args.annotations:
        ann = load_annotation(path)
        if ann is None:
            log.error("not found: %s", path)
            continue
        visualize_annotation(ann, out_dir)


if __name__ == "__main__":
    main()
