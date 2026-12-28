#!/usr/bin/env bash
# Standalone CPU-only entry for the tabletop sleight-of-hand experiments.
set -euo pipefail
cd "$(dirname "$0")"/..
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
case "${1:-}" in
  transfer-film) shift; exec .venv/bin/python scripts/skill_exchange_film.py "$@" ;;
  closure) shift; exec .venv/bin/python scripts/skill_closure.py "$@" ;;
  separation) shift; exec .venv/bin/python scripts/skill_separation.py "$@" ;;
  alignment) shift; exec .venv/bin/python scripts/skill_alignment.py "$@" ;;
  timestep) shift; exec .venv/bin/python scripts/skill_timestep.py "$@" ;;
  timing) shift; exec .venv/bin/python scripts/skill_timing.py "$@" ;;
  handoff) shift; exec .venv/bin/python scripts/skill_exchange.py "$@" ;;
  probe) shift; exec .venv/bin/python scripts/skill_probe.py "$@" ;;
  cycles) shift; exec .venv/bin/python scripts/skill_cycles.py "$@" ;;
  pairs) shift; exec .venv/bin/python scripts/skill_pairs.py "$@" ;;
  check) shift; exec .venv/bin/python scripts/skill_check.py "$@" ;;
  coins) shift; exec .venv/bin/python scripts/skill_coins.py "$@" ;;
  guard) shift; exec .venv/bin/python scripts/skill_guard.py "$@" ;;
  resolution) shift; exec .venv/bin/python scripts/skill_resolution.py "$@" ;;
  audit) shift; exec .venv/bin/python scripts/skill_audit.py "$@" ;;
  film) shift; exec .venv/bin/python scripts/skill_film.py "$@" ;;
  trials) shift; exec .venv/bin/python scripts/skill_trials.py "$@" ;;
  card|coin|auto) exec .venv/bin/python scripts/skill_entry.py "$@" ;;
  *) echo "Usage: scripts/skill_run.sh {auto|card|coin|trials|film|audit|guard|resolution|coins|handoff|pairs|cycles|probe|transfer-film|closure|alignment|separation|timestep|timing|check} [--check] [--out DIR]" >&2; exit 2 ;;
esac
