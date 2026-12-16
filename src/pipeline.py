"""End-to-end annotation of one video:

  objects (1)+(2) -> detect (3) -> robot (arms + grippers/hands boxes)
  -> subtasks (4)+(5) -> sam2 (6)+(7)+(8) for task objects and robot parts

Results are written to <output_dir>/<video_name>.json after every step, so a crash
keeps the finished steps and `resume=True` skips them on the next run."""
from __future__ import annotations

import time
from pathlib import Path

from src.config import Config
from src.constant import (ALL_STEPS, GROUP_OBJECTS, GROUP_ROBOT, PROMPT_DETECT, PROMPT_DETECT_ROBOT,
                          PROMPT_OBJECTS, PROMPT_SUBTASK, STEP_DETECT, STEP_OBJECTS, STEP_ROBOT, STEP_SAM2,
                          STEP_SUBTASKS)
from src.services.sam2_processing import Sam2Processor
from src.services.vlm_detect_objects import KeyframeDetections, vlm_detect_objects
from src.services.vlm_detect_robot import vlm_detect_robot
from src.services.vlm_extract_objects import vlm_extract_objects
from src.services.vlm_subtasks import vlm_subtask_action
from src.utils.input_processor import load_prompt
from src.utils.logger import get_logger
from src.utils.output_processor import annotation_path, load_annotation, new_annotation, save_annotation
from src.utils.video import get_video_meta
from src.utils.vlm_client import VLMClient

log = get_logger("rmat.pipeline")

# key(s) in the annotation that mark a step as done
_STEP_KEYS = {
    STEP_OBJECTS: "task_relevant_objects",
    STEP_DETECT: "keyframe_detections",
    STEP_ROBOT: "robot_keyframe_detections",
    STEP_SUBTASKS: "subtasks",
    STEP_SAM2: "sam2",
}


class AnnotationPipeline:
    def __init__(
        self,
        config: Config | None = None,
        steps=ALL_STEPS,
        detect_on: str = "relevant",       # "relevant" | "all" objects passed to (3)
        save_masks: bool = True,
        resume: bool = False,
        json_indent: int = 2,
    ):
        self.cfg = config or Config()
        self.steps = [s for s in ALL_STEPS if s in steps]
        self.detect_on = detect_on
        self.save_masks = save_masks
        self.resume = resume
        self.json_indent = json_indent
        self.output_dir = Path(self.cfg.output_dir)

        vlm_steps = {STEP_OBJECTS, STEP_DETECT, STEP_ROBOT, STEP_SUBTASKS}
        self.vlm = VLMClient.from_config(self.cfg) if vlm_steps & set(self.steps) else None
        self.sam2 = Sam2Processor.from_config(self.cfg) if STEP_SAM2 in self.steps else None
        self.prompts = {
            STEP_OBJECTS: load_prompt(self.cfg.prompt_path(PROMPT_OBJECTS)),
            STEP_DETECT: load_prompt(self.cfg.prompt_path(PROMPT_DETECT)),
            STEP_ROBOT: load_prompt(self.cfg.prompt_path(PROMPT_DETECT_ROBOT)),
            STEP_SUBTASKS: load_prompt(self.cfg.prompt_path(PROMPT_SUBTASK)),
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def _sam2_inputs(ann: dict, meta) -> dict[str, KeyframeDetections]:
        """{group: KeyframeDetections} available in the annotation for SAM2."""
        size = (meta.width, meta.height)
        out = {}
        if ann.get("keyframe_detections"):
            out[GROUP_OBJECTS] = KeyframeDetections.from_dict(ann["keyframe_detections"], size)
        if ann.get("robot_keyframe_detections"):
            out[GROUP_ROBOT] = KeyframeDetections.from_dict(ann["robot_keyframe_detections"], size)
        return out

    @staticmethod
    def _tag_robot_parts(ann: dict) -> None:
        """Add "type": "arm" | "end_effector" to each sam2.robot entry, so gripper / hand
        tracks are easy to pick out."""
        types = {p["name"]: p["type"] for p in ann.get("robot_parts", [])}
        robot = ann["sam2"].get("robot") or {}
        for label, entry in list(robot.items()):
            robot[label] = {"obj_id": entry["obj_id"], "type": types.get(label, "unknown"),
                            **{k: v for k, v in entry.items() if k not in ("obj_id", "type")}}

    def _done(self, ann: dict, step: str) -> bool:
        if not self.resume or ann.get(_STEP_KEYS[step]) is None or step in ann.get("errors", {}):
            return False
        if step == STEP_SAM2:  # redo if a detection group was added after the last SAM2 run
            has = {g for g in (GROUP_OBJECTS, GROUP_ROBOT) if ann["sam2"].get(g)}
            want = {GROUP_OBJECTS} if ann.get("keyframe_detections") else set()
            if ann.get("robot_keyframe_detections"):
                want.add(GROUP_ROBOT)
            return want <= has
        return True

    def _save(self, ann: dict) -> Path:
        return save_annotation(ann, self.output_dir, indent=self.json_indent)

    def annotate(self, video_path: str | Path, task_description: str, progress_cb=None) -> dict:
        """progress_cb(step_index, num_steps, step_name) is called before each step."""
        video_path = str(Path(video_path).resolve())
        meta = get_video_meta(video_path)
        ann = None
        if self.resume:
            ann = load_annotation(annotation_path(self.output_dir, video_path))
            if ann is not None and ann.get("task_description") != task_description:
                log.warning("task description changed, starting fresh")
                ann = None
        ann = ann or new_annotation(meta, task_description)
        ann.setdefault("errors", {})
        ann.setdefault("models", {})
        retries = self.cfg.vlm_max_retries

        for i, step in enumerate(self.steps):
            if progress_cb is not None:
                progress_cb(i, len(self.steps), step)
            if self._done(ann, step):
                log.info("[%s] %s: already done, skipping", meta.name, step)
                continue
            t0 = time.time()
            log.info("[%s] %s ...", meta.name, step)
            try:
                if step == STEP_OBJECTS:
                    res = vlm_extract_objects(self.vlm, self.prompts[step], video_path, task_description, retries)
                    ann.update(res.to_dict())
                    log.info("  objects: %s | relevant: %s", res.objects, res.task_relevant_objects)

                elif step == STEP_DETECT:
                    if "task_relevant_objects" not in ann:
                        raise RuntimeError("needs the 'objects' step first")
                    names = ann["task_relevant_objects"] if self.detect_on == "relevant" else ann["objects"]
                    det = vlm_detect_objects(self.vlm, self.prompts[step], video_path, task_description,
                                             names, meta=meta, max_retries=retries)
                    ann["keyframe_detections"] = det.to_dict()
                    log.info("  keyframes %s, %d objects", det.frame_indices, len(det.object_names))

                elif step == STEP_ROBOT:
                    parts, det = vlm_detect_robot(self.vlm, self.prompts[step], video_path, task_description,
                                                  meta=meta, max_retries=retries)
                    ann["robot_parts"] = [p.to_dict() for p in parts]
                    ann["robot_keyframe_detections"] = det.to_dict()
                    log.info("  robot parts: %s", [p.name for p in parts])

                elif step == STEP_SUBTASKS:
                    res = vlm_subtask_action(self.vlm, self.prompts[step], video_path, task_description,
                                             meta=meta, max_retries=retries)
                    ann.update(res)
                    log.info("  %d subtasks, %d actions", len(res["subtasks"]), len(res["actions"]))

                elif step == STEP_SAM2:
                    inputs = self._sam2_inputs(ann, meta)
                    if not inputs:
                        raise RuntimeError("needs the 'detect' and/or 'robot' step first")
                    res = self.sam2.run(video_path, inputs, meta=meta)
                    ann["sam2"] = res.to_dict(with_masks=self.save_masks)
                    self._tag_robot_parts(ann)
                    ann["models"]["sam2"] = Path(self.cfg.sam2_checkpoint).name
                    for group in res.groups:
                        for label, tr in res.tracks(group).items():
                            log.info("  [%s] %s: visible %.0f%%", group, label, 100 * tr["visible_ratio"])

                if step != STEP_SAM2 and self.vlm is not None:
                    ann["models"]["vlm"] = self.vlm.model
                ann["errors"].pop(step, None)
            except Exception as e:
                log.exception("[%s] %s failed: %s", meta.name, step, e)
                ann["errors"][step] = f"{type(e).__name__}: {e}"
            log.info("[%s] %s took %.1fs", meta.name, step, time.time() - t0)
            self._save(ann)

        path = self._save(ann)
        log.info("[%s] saved %s", meta.name, path)
        return ann
