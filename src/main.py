"""Annotate a list of videos.

    python -m src.main --input sample_data/test2.json
    python -m src.main --input sample_data/test2.json --steps objects detect --resume
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Config
from src.constant import ALL_STEPS
from src.pipeline import AnnotationPipeline
from src.utils.input_processor import load_json_input
from src.utils.logger import get_logger

log = get_logger("rmat")


def parse_args():
    p = argparse.ArgumentParser(description="VLA data annotation: VLM (objects, boxes, subtasks) + SAM2 tracking")
    p.add_argument("--input", required=True, help=".json/.jsonl with video_path + task_description")
    p.add_argument("--output-dir", default=None, help="default: sample_data/output (or $RMAT_OUTPUT_DIR)")
    p.add_argument("--steps", nargs="+", default=list(ALL_STEPS), choices=ALL_STEPS)
    p.add_argument("--detect-on", default="relevant", choices=["relevant", "all"],
                   help="which object list is boxed by the VLM and tracked by SAM2")
    p.add_argument("--resume", action="store_true", help="skip steps already in the output json")
    p.add_argument("--no-masks", action="store_true", help="do not store RLE masks (smaller json)")
    p.add_argument("--indent", type=int, default=2, help="json indent (0 = single line)")
    p.add_argument("--vlm-url", default=None)
    p.add_argument("--visualize", action="store_true", help="also render visualizations (src.visualize)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    if args.vlm_url:
        cfg.vlm_base_url = args.vlm_url

    items = load_json_input(args.input)
    pipe = AnnotationPipeline(cfg, steps=args.steps, detect_on=args.detect_on,
                              save_masks=not args.no_masks, resume=args.resume, json_indent=args.indent)
    log.info("%d videos | steps=%s | output=%s", len(items), pipe.steps, cfg.output_dir)

    failed = []
    for i, item in enumerate(items, 1):
        log.info("===== [%d/%d] %s", i, len(items), Path(item["video_path"]).name)
        ann = pipe.annotate(item["video_path"], item["task_description"])
        if ann["errors"]:
            failed.append((ann["video"]["name"], ann["errors"]))
        if args.visualize:
            from src.visualize import visualize_annotation
            visualize_annotation(ann, cfg.output_dir / "vis")

    log.info("done: %d ok, %d with errors", len(items) - len(failed), len(failed))
    for name, errs in failed:
        log.info("  %s: %s", name, errs)


if __name__ == "__main__":
    main()
