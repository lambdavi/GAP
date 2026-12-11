#!/usr/bin/env python3
"""ManiSkill's replay_trajectory with the custom StackCube-e task registered.

Same CLI as `python -m mani_skill.trajectory.replay_trajectory`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # maniskill/ (env package)
import env.stack_cube_e  # noqa: F401,E402  registers StackCube-e

from mani_skill.trajectory import replay_trajectory as rt  # noqa: E402

if __name__ == "__main__":
    rt.main(rt.parse_args())
