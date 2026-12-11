#!/usr/bin/env python3
"""Generate motion-planning demonstrations for StackCube-e (paper setting).

StackCube-e (env/stack_cube_e.py) locks the cube z-rotation and samples the cubes in a fixed
table region. The official StackCube-v1 demos randomize the cube yaw over 360 degrees, so they
do not match the evaluation distribution; demos must be generated in StackCube-e itself.

This wraps ManiSkill's official motion-planning solver (mani_skill.examples.motionplanning) and
writes pd_joint_pos trajectories to <record-dir>/StackCube-e/motionplanning/<traj-name>.h5.
Convert them with scripts/prepare_data.sh (replay to pd_ee_delta_pos + rgb/segmentation/depth).

Example:
    python scripts/generate_demos.py -n 1000 --only-count-success --num-procs 16 \
        --record-dir data/maniskill/demos --traj-name trajectory
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # maniskill/ (env package)
import env.stack_cube_e  # noqa: F401,E402  registers StackCube-e

from mani_skill.examples.motionplanning.panda import run as mp_run  # noqa: E402
from mani_skill.examples.motionplanning.panda.solutions import solveStackCube  # noqa: E402

mp_run.MP_SOLUTIONS["StackCube-e"] = solveStackCube

if __name__ == "__main__":
    if not any(a in ("-e", "--env-id") for a in sys.argv[1:]):
        sys.argv[1:1] = ["-e", "StackCube-e"]
    mp_run.main(mp_run.parse_args())
