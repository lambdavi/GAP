"""Allow robomimic 0.2/0.3 to run with robosuite >= 1.4 (official `mujoco` bindings).

robomimic's EnvRobosuite imports `mujoco_py` only to name the exception type returned by
`rollout_exceptions`. When mujoco_py is not installed we register a minimal stand-in module.
Import this module before any `robomimic.envs` / `robomimic.utils.env_utils` import.
"""

import sys
import types

try:
    import mujoco_py  # noqa: F401
except ImportError:
    class MujocoException(Exception):
        pass

    _stub = types.ModuleType("mujoco_py")
    _stub.builder = types.SimpleNamespace(MujocoException=MujocoException)
    sys.modules["mujoco_py"] = _stub
