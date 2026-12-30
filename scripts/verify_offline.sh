#!/usr/bin/env bash
# Public offline checks. Only run the two self-contained test modules below.
set -euo pipefail
cd "$(dirname "$0")/.."

unset PYTHONPATH PYTHONOPTIMIZE OPENAI_API_KEY ANTHROPIC_API_KEY RUA_HARNESS_SCRIPT JAKA_DEPTH_PYTHON
export ALLOW_MOTION=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
if [[ "$MUJOCO_GL" == osmesa || "$MUJOCO_GL" == egl ]]; then
    export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
fi

env_root="${INSERTHARNESS_ENV:-$HOME/.local/share/insertharness}"
python_bin="${INSERTHARNESS_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    python_bin="$env_root/sim/bin/python"
    if [[ ! -x "$python_bin" ]]; then python_bin="$env_root/bin/python"; fi
    if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
fi

"$python_bin" -B -u - <<'PY'
import sys
import unittest


def offline(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo"}:
        raise RuntimeError("Network access is disabled during offline verification")


sys.addaudithook(offline)
suite = unittest.TestSuite()
for name in ("test_shape_fit.py", "test_sim_finest_relief.py"):
    tests = unittest.defaultTestLoader.discover("tests", pattern=name)
    if not tests.countTestCases():
        raise SystemExit(f"No tests found in tests/{name}")
    suite.addTests(tests)
if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    raise SystemExit(1)

from simulation.finest import smoke

sys.argv = ["simulation.finest.smoke", "--vision"]
smoke.main()
PY
