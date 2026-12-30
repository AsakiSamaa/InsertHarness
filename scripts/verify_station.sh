#!/usr/bin/env bash
# Offline only. The test doubles replace all hardware and model transports.
set -euo pipefail
cd "$(dirname "$0")/.."
unset OPENAI_API_KEY JAKA_SERVO_HZ PYTHONPATH RUA_HARNESS_SCRIPT
export ALLOW_MOTION=0 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL="${MUJOCO_GL:-osmesa}"
env_root="${INSERTHARNESS_ENV:-$HOME/.local/share/insertharness}"
st="$env_root/station/bin/python"
sim="$env_root/sim/bin/python"
mkdir -p reports
"$st" -B -m offline.check_station > reports/station.json
"$st" -B -m offline.replay_motion > reports/motion.json
"$st" -B -m offline.replay_structured --measure --output reports/vision.json > reports/vision.log
"$st" -B -m offline.replay_v7_contact > reports/recorded.json
"$st" -B -m offline.sim_v7_contact > reports/mujoco.json
"$st" -B -m pytest -q -rs -p no:cacheprovider tests/test_jaka*.py tests/test_station_contact_profile.py tests/test_passive_feed.py tests/test_teleop_forces.py tests/test_replay_v7_contact.py tests/test_station_entry.py | tee reports/station_tests.log
"$sim" -B -m unittest discover -s tests -p 'test_shape*.py' -v 2>&1 | tee reports/simulation_tests.log
"$sim" -B -m unittest discover -s tests -p 'test_sim*.py' -v 2>&1 | tee -a reports/simulation_tests.log
"$sim" -B -m simulation.finest.smoke --vision | tee reports/finest.log
