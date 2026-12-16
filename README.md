# RMAT: Robotic Manipulation Annotation Tool

<table>
  <tr>
    <td width="50%"><img src="assets/res0.gif" width="100%" alt="RMAT demo 1"></td>
    <td width="50%"><img src="assets/res1.gif" width="100%" alt="RMAT demo 2"></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/res2.gif" width="100%" alt="RMAT demo 3"></td>
    <td width="50%"><img src="assets/res3.gif" width="100%" alt="RMAT demo 4"></td>
  </tr>
</table>

<p align="center"><i>Demo results of RMAT.</i></p>

RMAT annotates robot manipulation videos for VLA (vision-language-action) training data.
You give it a **video** and a **task description**. It returns one JSON file per video, plus an annotated video for checking the result.

It combines two models:

- **VLM** (Qwen3.6 served by vLLM) understands the scene: which objects matter, where they are,
  which robot arms and hands are present, and what the robot does over time.
- **SAM2** turns the VLM's keyframe boxes into dense per-frame boxes, masks and tracks.

---

## 1. What it annotates

| # | Output | Model | JSON key |
|---|--------|-------|----------|
| 1 | All objects in the scene | VLM | `objects` |
| 2 | Objects relevant to the task | VLM | `task_relevant_objects` |
| 3 | Boxes of the task objects on 5 keyframes | VLM | `keyframe_detections` |
| R | Robot arms + grippers/hands (single arm, dual arm, multiple hands) and their keyframe boxes | VLM | `robot_parts`, `robot_keyframe_detections` |
| 4 | Subtask plan with time segments | VLM | `subtasks` |
| 5 | Atomic actions (reach, grasp, lift, move, place, release, push, pull, ...) with time segments | VLM | `subtasks[].actions`, `actions` |
| 6 | Box of every object and robot part in **every frame** | SAM2 | `sam2.<group>.<label>.bboxes` |
| 7 | Segmentation mask in every frame (COCO RLE) | SAM2 | `sam2.<group>.<label>.masks` |
| 8 | Tracking: centroid trajectory, visibility, displacement, path length, for objects **and grippers/hands** | SAM2 | `sam2.<group>.<label>.track` |

`<group>` is `objects` (task objects) or `robot` (arms and grippers/hands).

Keyframes (default): first frame, frame 10, `last // 3`, `last // 2`, `last - 10`.
You can change them in `src/prompts/detect.yaml` and `src/prompts/detect_robot.yaml`.

### Pipeline

```
video + task
  │
  ├─ objects   (1)(2)  VLM, whole video        -> object list, task-relevant objects
  ├─ detect    (3)     VLM, one call/keyframe  -> boxes of task-relevant objects
  ├─ robot     (R)     VLM, whole video        -> robot part names (e.g. "left robot hand")
  │                    VLM, one call/keyframe  -> boxes of the robot parts
  ├─ subtasks  (4)(5)  VLM, whole video        -> subtasks + actions with start/end time and frame
  └─ sam2      (6)(7)(8) SAM2, prompted with the boxes from (3) and (R),
                       propagated forward + backward -> per-frame boxes, masks, tracks
```

The result is saved after every step, so a crash does not lose finished work.

---

## 2. Installation

### Get the code (RMAT + SAM2)

SAM2 ([facebookresearch/sam2](https://github.com/facebookresearch/sam2)) is a git submodule at
`sam2/`, pinned to commit `2b90b9f`. RMAT imports it from there, so the folder must be named
`sam2` and sit at the repo root.

**Option A: clone RMAT and SAM2 together (recommended)**

```bash
git clone --recurse-submodules https://github.com/jibby2803/RMAT.git
cd RMAT
```

**Option B: RMAT is already cloned, but `sam2/` is empty**

```bash
cd RMAT
git submodule update --init --recursive
```

**Option C: clone SAM2 manually** (for example, a copy of RMAT without git history)

```bash
cd <repo-folder>
git clone https://github.com/facebookresearch/sam2.git sam2
git -C sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
```

Check that SAM2 is in place. The commit should be `2b90b9f`, and the second command should print
`build_sam.py`:

```bash
git submodule status            # 2b90b9f... sam2
ls sam2/sam2/build_sam.py
```

To update SAM2 to a newer version later:

```bash
git -C sam2 pull origin main
git add sam2 && git commit -m "Update sam2 submodule"
```

Then reinstall it in the RMAT env (`uv pip install -e sam2`, see below).

### Python environments

There are two Python environments: one for the vLLM server and one for the RMAT app.

```bash
# vLLM server env
uv venv --python 3.12 .venv_vllm
source .venv_vllm/bin/activate
uv pip install -r requirements_vllm.txt --torch-backend=auto

# RMAT env (pipeline, SAM2, Gradio)
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e sam2                  # SAM2 submodule at ./sam2
```

When SAM2 runs, a warning `cannot import name '_C' from 'sam2'` may appear. It is harmless: SAM2's
optional CUDA post-processing extension was not built, and the results are not affected. See
`sam2/INSTALL.md` if you want to build it.

### Models

**VLM** (Qwen3.6, downloaded into the Hugging Face cache at `$HF_HOME`):

```bash
export HF_HOME=<YOUR-HF-HOME>
export HF_TOKEN=<YOUR-HF-TOKEN>
hf download Qwen/Qwen3.6-35B-A3B
```

Use the same `HF_HOME` in `scripts/host_vlm.sh`.

**SAM2** checkpoint (SAM 2.1 Hiera Large, about 900 MB). Save it to
`sam2_cpkt/checkpoints/sam2.1_hiera_large.pt` at the repo root, which is the default path in
`src/config.py`:

```bash
mkdir -p sam2_cpkt/checkpoints
wget -P sam2_cpkt/checkpoints \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
# or: curl -L -o sam2_cpkt/checkpoints/sam2.1_hiera_large.pt \
#       https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

The expected layout is:

```
<repo root>/
  sam2/                                   SAM2 code, git submodule (`uv pip install -e sam2`)
  sam2_cpkt/checkpoints/
    sam2.1_hiera_large.pt                 SAM2 weights
```

`sam2_cpkt/` is gitignored. To store the checkpoint somewhere else, or to use a smaller model,
set both variables in `.env`. The config must match the checkpoint:

| Checkpoint | `SAM2_CONFIG` |
|------------|---------------|
| `sam2.1_hiera_large.pt` (default) | `configs/sam2.1/sam2.1_hiera_l.yaml` |
| `sam2.1_hiera_base_plus.pt` | `configs/sam2.1/sam2.1_hiera_b+.yaml` |
| `sam2.1_hiera_small.pt` | `configs/sam2.1/sam2.1_hiera_s.yaml` |
| `sam2.1_hiera_tiny.pt` | `configs/sam2.1/sam2.1_hiera_t.yaml` |

```bash
# .env
SAM2_CHECKPOINT=/abs/path/to/sam2.1_hiera_small.pt
SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_s.yaml
```

All four checkpoints are at `https://dl.fbaipublicfiles.com/segment_anything_2/092824/<name>.pt`.
SAM2's own script downloads all four into the current folder:
`(cd sam2/checkpoints && bash download_ckpts.sh)`. If you use it, point `SAM2_CHECKPOINT` at
`sam2/checkpoints/<name>.pt`.

Other optional settings go in `.env` too (see `.env.example`): VLM URL and output folder.

---

## 3. Quick start

### Step 1: host the VLM (terminal 1)

```bash
GPU_MEM_UTIL=0.75 bash scripts/host_vlm.sh
```

- `GPU_MEM_UTIL=0.75` leaves about 20 GB free for SAM2 on an 80 GB GPU. Without it, vLLM
  takes almost the whole GPU and SAM2 cannot run at the same time (see [Two-pass mode](#two-pass-mode)).
- Wait until the log shows the server is ready on port 8000.
- The VLM can only read videos under `sample_data/` (vLLM `--allowed-local-media-path`).
  Put your videos there, or change that path in `scripts/host_vlm.sh`.

### Step 2a: Gradio demo (terminal 2)

```bash
bash scripts/app.sh                 # open http://localhost:7860
bash scripts/app.sh --share         # public link
```

Upload a video, type the task description, and click **Annotate**. You get:

- the annotated video,
- the VLM keyframe boxes (objects + robot),
- a summary of the annotation,
- the full annotation JSON to download.

Uploaded videos are copied to `sample_data/uploads/` so the VLM can read them.

### Step 2b: batch annotation (terminal 2)

Write an input file (`.json` list or `.jsonl`):

```json
[
  {"video_path": "/abs/path/sample_data/videos/episode_00.mp4",
   "task_description": "Pick up a toothbrush, scrub the inner rim of a metal tray, and return it to the table"}
]
```

Then run:

```bash
bash scripts/annotate.sh sample_data/test2.json
```

Output: `sample_data/output/<video_name>.json` for each video.

### Step 3: visualize saved annotations

```bash
bash scripts/visualize_annotation.sh                                  # all json in sample_data/output
bash scripts/visualize_annotation.sh sample_data/output/episode_00.json
```

This writes to `sample_data/output/vis/` and needs neither the VLM nor a GPU:

- `<video_name>_keyframes.jpg`: VLM boxes on the keyframes.
- `<video_name>_annotated.mp4`: SAM2 masks and boxes, trajectories of objects and
  grippers/hands, the current subtask and action, and a timeline bar.

---

## 4. Scripts and options

| Script | What it does | Env |
|--------|--------------|-----|
| `scripts/host_vlm.sh` | Starts the vLLM server (Qwen3.6, port 8000). `GPU_MEM_UTIL=<0..1>` caps its GPU memory. | `.venv_vllm` |
| `scripts/annotate.sh [input] [options]` | Batch annotation (`python -m src.main`). Default input: `sample_data/test2.json`. | `.venv` |
| `scripts/visualize_annotation.sh [json ...]` | Renders keyframe montage + annotated video (`python -m src.visualize`). | `.venv` |
| `scripts/app.sh [--port N] [--share]` | Gradio demo (`python -m src.app`). | `.venv` |

`annotate.sh` options:

| Option | Meaning |
|--------|---------|
| `--steps objects detect robot subtasks sam2` | Run only these steps (default: all). |
| `--resume` | Skip steps already in the output JSON. SAM2 reruns if a detection group was added since its last run. |
| `--detect-on relevant\|all` | Which object list gets boxed and tracked (default: task-relevant). |
| `--no-masks` | Do not store masks (much smaller JSON). |
| `--indent 2\|0` | JSON indent (default 2; 0 writes a single line). |
| `--output-dir DIR` | Output folder (default `sample_data/output`). |
| `--visualize` | Also render the visualizations after each video. |

### Two-pass mode

If the VLM and SAM2 do not fit on the GPU together:

```bash
bash scripts/annotate.sh sample_data/test2.json --steps objects detect robot subtasks
# stop the vLLM server
bash scripts/annotate.sh sample_data/test2.json --steps sam2 --resume
```

---

## 5. Output format

One JSON file per video, `sample_data/output/<video_name>.json`, indented. Per-frame lists
have one line per frame. The full layout is documented in `src/utils/output_processor.py`.

```jsonc
{
  "schema_version": 2,
  "video": {"path": "...", "name": "episode_00", "total_frames": 748, "fps": 20.0,
            "width": 1280, "height": 800, "duration": 37.4},
  "task_description": "...",
  "models": {"vlm": "Qwen/Qwen3.6-35B-A3B", "sam2": "sam2.1_hiera_large.pt"},
  "errors": {},                                   // step -> error message, if any

  "objects": ["toothbrush", "metal tray", "..."],                          // (1)
  "task_relevant_objects": ["toothbrush", "metal tray"],                   // (2)

  "keyframe_detections": {                                                 // (3)
    "frame_indices": [0, 10, 249, 373, 737],
    "frame_names": ["first frame", "frame 10", "..."],
    "frame_timestamps": [0.0, 0.5, 12.45, 18.65, 36.85],
    "objects": [{"label": "toothbrush",
                 "bbox_2d": [[676, 678, 772, 720], ...],   // relative 0-1000, one per keyframe, null = not visible
                 "bbox_px": [[865, 542, 988, 576], ...]}]  // pixels
  },

  "robot_parts": [{"name": "left robot arm", "type": "arm"},              // (R)
                  {"name": "left robot hand", "type": "end_effector"}, ...],
  "robot_keyframe_detections": { /* same layout as keyframe_detections */ },

  "subtasks": [{"id": 1, "description": "Pick up the toothbrush from the table",   // (4)
                "start_time": 0.0, "end_time": 10.0, "start_frame": 0, "end_frame": 199,
                "actions": [{"action": "reach", "target": "toothbrush", "description": "...",
                             "start_time": 0.0, "end_time": 5.0, "start_frame": 0, "end_frame": 99}]}],
  "actions": [{"subtask_id": 1, "action": "reach", ...}],                  // (5) flat list

  "sam2": {
    "frame_size": [1280, 800], "total_frames": 748,
    "bbox_format": "xyxy_pixel", "mask_format": "coco_rle",
    "objects": {
      "toothbrush": {
        "obj_id": 1,
        "prompt_frames": [0, 10, 249, 373, 737],      // keyframes whose VLM box prompted SAM2
        "bboxes": [[864, 542, 987, 578], ...],        // (6) one per frame, null = not visible
        "masks":  [{"size": [800, 1280], "counts": "..."}, ...],   // (7) COCO RLE per frame
        "track": {                                     // (8)
          "centroids": [[925.1, 563.2], ...],          // per frame, pixels
          "areas": [2025, ...],                        // per frame, pixels
          "visible_segments": [[0, 747]],              // inclusive frame ranges
          "visible_ratio": 1.0,
          "first_visible_frame": 0, "last_visible_frame": 747,
          "displacement_px": [-37.6, -53.3],           // last - first centroid
          "path_length_px": 812.4                      // total centroid motion
        }
      }
    },
    "robot": {
      "right robot hand": {"obj_id": 6, "type": "end_effector", /* same fields as objects */ },
      "right robot arm":  {"obj_id": 4, "type": "arm", ... }
    }
  }
}
```

Conventions:

- Frame indices start at 0 and match `cv2.VideoCapture` sequential decoding.
- Time segments are gap-free; `end_frame` is inclusive.
- VLM boxes (`bbox_2d`) are relative `[x1, y1, x2, y2]` in 0–1000. SAM2 boxes are pixels.
- Decode a mask with `pycocotools.mask.decode`, or use `src.services.sam2_processing.rle_to_mask`.
- Robot naming: one arm gives `robot arm` + `robot gripper`/`robot hand`. Two arms give the
  `left`/`right` prefixes (image side). More than two arms are numbered left to right.

---

## 6. Python API

```python
from src.pipeline import AnnotationPipeline

pipe = AnnotationPipeline()                    # all steps, settings from src/config.py / .env
ann = pipe.annotate("sample_data/videos/episode_01.mp4",
                    "Pick up an ear of corn and place it onto a yellow plate")
```

Each function can also be called on its own. `examples/pipeline.ipynb` walks through every step:

```python
from src.services.vlm_extract_objects import vlm_extract_objects   # (1)(2)
from src.services.vlm_detect_objects import vlm_detect_objects     # (3)
from src.services.vlm_detect_robot import vlm_detect_robot         # (R)
from src.services.vlm_subtasks import vlm_subtask_action           # (4)(5)
from src.services.sam2_processing import Sam2Processor             # (6)(7)(8)

res = Sam2Processor.from_config(cfg).run(video, {"objects": det, "robot": robot_det})
res.bboxes("robot"); res.masks("objects"); res.tracks("robot")
```

---

## 7. Customization

All prompts and VLM settings live in YAML files in `src/prompts/`. You do not need to change any code.

| File | Controls |
|------|----------|
| `objects.yaml` | Object listing (1)(2): naming rules, what to exclude. |
| `detect.yaml` | Object boxes (3): keyframes, image size, parallel requests. |
| `detect_robot.yaml` | Robot parts (R): naming rules (single/dual/multi arm), arm vs gripper box definition, keyframes. |
| `subtask.yaml` | Subtasks/actions (4)(5): **action vocabulary**, time tolerance, max tokens. |

Each file also sets `sampling` (temperature, max_tokens), `response_format` (JSON mode), and
`media.fps` (null = server default of 2 fps, set in `host_vlm.sh`).

---

## 8. Project layout

```
scripts/
  host_vlm.sh               vLLM server
  annotate.sh               batch annotation
  visualize_annotation.sh   render visualizations from json
  app.sh                    Gradio demo
src/
  config.py                 paths, VLM URL, SAM2 checkpoint (overridable by env / .env)
  constant.py               prompt / step / group names
  pipeline.py               per-video orchestration, incremental saving, resume
  main.py                   CLI for batch annotation
  visualize.py              CLI for visualizations
  app.py                    Gradio demo
  prompts/                  objects.yaml, detect.yaml, detect_robot.yaml, subtask.yaml
  services/
    vlm_extract_objects.py  (1)(2)
    vlm_detect_objects.py   (3)
    vlm_detect_robot.py     (R)
    vlm_subtasks.py         (4)(5)
    sam2_processing.py      (6)(7)(8)
  utils/
    vlm_client.py           OpenAI-compatible client with parse-retry
    parser.py               VLM text -> JSON / names / boxes
    video.py                exact frame reading, keyframe expressions, frame extraction
    input_processor.py      input list + prompt yaml loading
    output_processor.py     annotation JSON layout + writer
    visualizer.py           keyframe montage, annotated video
examples/pipeline.ipynb     step-by-step walkthrough
sample_data/                videos, inputs (test*.json), output/
sam2/                       SAM2 (git submodule)
```

---

## 9. Troubleshooting

| Problem | Fix |
|---------|-----|
| `CUDA out of memory` in SAM2 | Start vLLM with `GPU_MEM_UTIL=0.75`, or use [two-pass mode](#two-pass-mode). |
| VLM error about local media path | The video must be under `sample_data/` (or the path given to `--allowed-local-media-path`). |
| `RuntimeError: ... parent directory of the sam2 repository` | Import SAM2 only through `src.services.sam2_processing`, which handles the `./sam2` folder shadowing the package. |
| A step failed | See `errors` in the output JSON, fix the problem, and rerun with `--resume`. |
| SAM2 is slow on long videos | Runtime grows with frames × tracked items (about 4 min for 748 frames × 6 items on an A100). Use `--detect-on relevant` (default) and `--no-masks` if masks are not needed. |
