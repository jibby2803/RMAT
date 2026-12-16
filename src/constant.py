"""Fixed names shared across the code base."""

# prompt files in src/prompts/
PROMPT_OBJECTS = "objects.yaml"   # functions (1) + (2)
PROMPT_DETECT = "detect.yaml"     # function (3)
PROMPT_DETECT_ROBOT = "detect_robot.yaml"  # robot arms + grippers/hands
PROMPT_SUBTASK = "subtask.yaml"   # functions (4) + (5)

# pipeline steps, in execution order
STEP_OBJECTS = "objects"
STEP_DETECT = "detect"
STEP_ROBOT = "robot"
STEP_SUBTASKS = "subtasks"
STEP_SAM2 = "sam2"
ALL_STEPS = (STEP_OBJECTS, STEP_DETECT, STEP_ROBOT, STEP_SUBTASKS, STEP_SAM2)

# SAM2 output groups
GROUP_OBJECTS = "objects"
GROUP_ROBOT = "robot"
SAM2_GROUPS = (GROUP_OBJECTS, GROUP_ROBOT)

# version of the output json layout (bump when the structure changes)
ANNOTATION_SCHEMA_VERSION = 2

# VLM boxes are relative, integers in [0, BBOX_SCALE]
BBOX_SCALE = 1000
