#!/usr/bin/env bash
#
# CTBA racing policy: setup, demonstrations, curriculum training, evaluation.
#
#   ./run.sh --setup                 venv + DreamerV3 (via skydreamer) + ctba registration
#   ./run.sh --smoke                 ~10 min CPU/GPU: tests + a tiny 4-stage run + eval
#   ./run.sh --collect-demos         CTBA demonstrations on our track -> ./demos_ctba
#   ./run.sh                         the curriculum, 20M steps (demos seeded if ./demos_ctba exists)
#   ./run.sh --resume [--from-stage N]   continue the newest run
#   ./run.sh --eval <run dir>        1 and 3 laps, 200 flights each, real-gate airframe check
#   ./run.sh --finetune-real [<16M snapshot>] [--ft-run <dir>]
#                                    real-flight fine-tune (2026-12-02, real_flight_tests/second_flight_20261202/analysis/FINETUNE_PLAN.md):
#                                    airmode thrust model, smoothness / launch / speed terms, stages
#                                    A/B/C from the 16M agent, ~9M steps ~44 h, evaluations and the
#                                    pick of the best snapshot included (training/finetune_real.py).
#                                    Source default: the newest logdir/ctba-*/snapshots/step_000016000000.
#                                    CTBA_REPLAY_SIZE (default 2.5e6 steps, ~27 GB RAM, ~38 GB with the trainer) sizes the replay;
#                                    the run refuses to start if RAM or disk is short.
#   ./run.sh --finetune-ramp [<2M snapshot of --finetune-real>] [--ft-run <dir>] [--control]
#                                    2026-12-04: from the A-stage agent, f1's settings with the plant /
#                                    launch / tilt moved to fe's in steps (r1-r3), 4.2M steps, f1 + fe
#                                    scored every 0.5M, stops when f1 falls (training/finetune_ramp.py).
#                                    Source default: the newest logdir/ctba-real-*/snapshots/step_000002000000.
#   ./run.sh --finetune-airoff [<16M snapshot>] [--ft-run <dir>]
#                                    2026-12-05, FC AIRMODE off: from the 16M agent, stage A's settings on
#                                    fe's conditions with the plain thrust map (task g1), 4.2M steps,
#                                    g1 scored every 0.5M, the 2M agent as reference (training/finetune_airoff.py).
#                                    Source default: the newest logdir/ctba-*/snapshots/step_000016000000.
#   ./run.sh --finetune-floor [<16M snapshot>] [--ft-run <dir>]
#                                    2026-12-06: the same from 16M on h1 (g1 with 60% floor launches instead
#                                    of 30%), scored with argmax latents, to 2.7M; the airoff run's winner as
#                                    reference.  -> logdir/ctba-floor-*, AIROFF_REPORT.md (~18 h).
#   ./run.sh --finetune-delay [<16M snapshot>] [--ft-run <dir>]
#                                    2026-12-07: as --finetune-floor with the image delay drawn from 5-7 steps
#                                    (the real camera's), scored on g1r (g1 at 5-7).  -> logdir/ctba-delay-* (~17 h).
#   ./run.sh --finetune-finish [--ft-run <dir>]
#                                    2026-12-08: continues the finished delay run (default: the newest
#                                    logdir/ctba-delay-*) from its last checkpoint with stage C's lr 2e-6 /
#                                    actent 3e-5, scored every 0.25M to CTBA_FINISH_UNTIL (default 3.95e6),
#                                    then its winner against the new best two.  -> FINISH_REPORT.md (~9 h).
#   ./run.sh --finetune-noair [--ft-run <dir>]
#                                    2026-12-08: continues the finished delay run from its last checkpoint
#                                    on h3 (Betaflight's AIRMODE-off mixer, params.noair_thrust) at lr 1e-5,
#                                    scored on g1rn every 0.25M to CTBA_NOAIR_UNTIL (default 3.95e6); the run's
#                                    winner re-flown on g1rn in the final.  -> NOAIR_REPORT.md (~9 h).
#   STOCHGAN_WEIGHTS=<G.npz> ./run.sh --finetune-stochgan <snapshot or run dir> [--ft-run <dir>]
#                                    2M steps on StochGAN masks from that agent (training/finetune_stochgan.py),
#                                    then 1/3-lap evaluations on clean (ce) and StochGAN (ceg) masks;
#                                    --ft-run resumes an unfinished fine-tune run
#
# Uses the simulator core and the venv of ../direct_motor_control; SKYDREAMER=<path> overrides.
# Track: CTBA_TRACK (default team44up).  Runs go to CTBA_LOGDIR (default ./logdir).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKYDREAMER="${SKYDREAMER:-${HERE}/../direct_motor_control}"
SKYDREAMER="$(cd "${SKYDREAMER}" && pwd)"
export SKYDREAMER
DV3_DIR="${SKYDREAMER}/third_party/dreamerv3"
VENV="${SKYDREAMER_VENV:-${SKYDREAMER}/.venv}"
PY="${VENV}/bin/python"
LOGROOT="${CTBA_LOGDIR:-${HERE}/logdir}"
TRACK="${CTBA_TRACK:-team44up}"
DEMOS="${CTBA_DEMOS:-${HERE}/demos_ctba}"
SNAP_EVERY="${CTBA_SNAPSHOT_EVERY:-5e5}"

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

MODE="train"; EVAL_DIR=""; FROM_STAGE=""; FT_SRC=""; FT_RUN=""; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --setup) MODE="setup" ;;
    --smoke) MODE="smoke" ;;
    --collect-demos) MODE="demos" ;;
    --resume) MODE="resume" ;;
    --from-stage) FROM_STAGE="$2"; shift ;;
    --eval) MODE="eval"; EVAL_DIR="$2"; shift ;;
    --finetune-stochgan) MODE="stochgan"; FT_SRC="$2"; shift ;;
    --finetune-real) MODE="real"
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then FT_SRC="$2"; shift; fi ;;
    --finetune-ramp) MODE="ramp"
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then FT_SRC="$2"; shift; fi ;;
    --finetune-airoff) MODE="airoff"
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then FT_SRC="$2"; shift; fi ;;
    --finetune-floor) MODE="floor"
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then FT_SRC="$2"; shift; fi ;;
    --finetune-delay) MODE="delay"
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then FT_SRC="$2"; shift; fi ;;
    --finetune-finish) MODE="finish" ;;
    --finetune-noair) MODE="noair" ;;
    --ft-run) FT_RUN="$2"; shift ;;
    *) EXTRA+=("$1") ;;
  esac
  shift
done

setup() {
  log "skydreamer setup (venv, DreamerV3 + informed patch)"
  [ -x "${SKYDREAMER}/run.sh" ] || die "no skydreamer at ${SKYDREAMER} (set SKYDREAMER=)"
  # skydreamer's setup builds the venv and the patched DreamerV3; it exits after setup
  (cd "${SKYDREAMER}" && ./run.sh --setup-only)
  log "ctba package + DreamerV3 registration"
  # skydreamer's setup may have just installed uv into ~/.local/bin (not yet on PATH here);
  # its venv has no pip, so uv is the installer.
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${PY}" --quiet -e "${HERE}"
  else
    "${PY}" -m pip install --quiet -e "${HERE}"
  fi
  "${PY}" "${HERE}/training/patch_dreamerv3.py" "${DV3_DIR}"
}

# The registration is re-applied on every start: skydreamer's setup recreates the
# DreamerV3 checkout whenever its own patch changes, which drops ours.
quick_setup() {
  [ -x "${PY}" ] && [ -f "${DV3_DIR}/dreamerv3/main.py" ] || setup
  "${PY}" -c "import ctba" 2>/dev/null || setup
  "${PY}" "${HERE}/training/patch_dreamerv3.py" "${DV3_DIR}" >/dev/null
}

JAX_ARGS=()
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "no nvidia-smi: running on CPU (fine for --smoke only)"
  JAX_ARGS=(--jax.platform cpu)
fi
export PYTHONPATH="${DV3_DIR}:${HERE}:${SKYDREAMER}${PYTHONPATH:+:${PYTHONPATH}}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}"
LOG_ARGS=(--logger.outputs jsonl
          --logger.filter 'score|length|fps|ratio|train/loss/|train/rand/|epstats/log/|actsmooth|policy_return_absmean|/ent')
CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 16)
ENVS=$(( CORES < 16 ? CORES : 16 ))

case "${MODE}" in
setup)
  setup; log "Setup complete. Next: ./run.sh --smoke"; exit 0 ;;

smoke)
  quick_setup
  RUN="${LOGROOT}/smoke-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "${RUN}/replay"
  log "tests"
  "${PY}" -m pytest "${HERE}/tests" -q -x
  log "demonstrations (4 episodes)"
  "${PY}" "${HERE}/training/collect_demos.py" --out "${RUN}/demos" --track "${TRACK}" \
      --episodes 64 --max-keep 4 --size size1m
  cp "${RUN}/demos/replay/"*.npz "${RUN}/replay/"
  log "tiny 4-stage curriculum -> ${RUN}"
  "${PY}" "${HERE}/training/train.py" --logdir "${RUN}" --track "${TRACK}" --size size1m \
      --steps-scale 0.0002 --run.envs 2 --batch_size 8 --batch_length 16 --report_length 16 \
      --replay_context 1 --run.train_ratio 16 --run.log_every 60 --run.report_every 1e9 \
      --run.save_every 300 ${JAX_ARGS[@]+"${JAX_ARGS[@]}"} --logger.outputs jsonl
  log "evaluation (8 flights)"
  "${PY}" "${HERE}/evaluation/evaluate.py" --logdir "${RUN}" --track "${TRACK}" --episodes 8 --laps 1
  log "Smoke test passed: ${RUN}"; exit 0 ;;

demos)
  quick_setup
  log "CTBA demonstrations on ${TRACK} -> ${DEMOS}"
  "${PY}" "${HERE}/training/collect_demos.py" --out "${DEMOS}" --track "${TRACK}" \
      --episodes "${CTBA_DEMO_SEEDS:-4000}" --max-keep "${CTBA_DEMO_KEEP:-800}"
  exit 0 ;;

eval)
  quick_setup
  [ -d "${EVAL_DIR}" ] || die "no run at ${EVAL_DIR}"
  for L in 1 3; do
    "${PY}" "${HERE}/evaluation/evaluate.py" --logdir "${EVAL_DIR}" --track "${TRACK}" \
        --episodes 200 --laps "${L}" 2>&1 | tee -a "${EVAL_DIR}/eval.log"
  done
  exit 0 ;;
esac

# ---- StochGAN fine-tune ------------------------------------------------------
if [ "${MODE}" = "stochgan" ]; then
  quick_setup
  [ -e "${FT_SRC}" ] || die "no source at ${FT_SRC} (a snapshots/step_N dir or a run dir)"
  RUN="${FT_RUN:-${LOGROOT}/ctba-stochgan-${TRACK}-$(date +%Y%m%d-%H%M%S)}"
  if [ ! -f "${RUN}/stochgan_G.npz" ]; then
    [ -n "${STOCHGAN_WEIGHTS:-}" ] && [ -f "${STOCHGAN_WEIGHTS}" ] \
      || die "set STOCHGAN_WEIGHTS=<generator .npz> (stochgan/convert_stochgan.py)"
  fi
  mkdir -p "${RUN}/replay"
  log "StochGAN fine-tune ${FT_SRC} -> ${RUN}"
  "${PY}" "${SKYDREAMER}/training/prune_replay.py" --logdir "${RUN}" --keep-steps 10000000 \
      --interval 600 >> "${RUN}/prune.log" 2>&1 &
  PRUNER=$!
  "${PY}" "${SKYDREAMER}/training/milestone_snapshots.py" --logdir "${RUN}" --every "${SNAP_EVERY}" \
      --interval 300 >> "${RUN}/snapshots.log" 2>&1 &
  SNAPPER=$!
  trap 'kill ${PRUNER} ${SNAPPER} 2>/dev/null || true' EXIT
  "${PY}" "${HERE}/training/finetune_stochgan.py" --source "${FT_SRC}" --logdir "${RUN}" --track "${TRACK}" \
      --jax.prealloc False --run.envs "${ENVS}" ${JAX_ARGS[@]+"${JAX_ARGS[@]}"} "${LOG_ARGS[@]}" \
      ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -a "${RUN}/train.log"
  log "evaluation (clean masks: ce, StochGAN masks: ceg)"
  export STOCHGAN_WEIGHTS="${RUN}/stochgan_G.npz"
  for ST in ce ceg; do
    for L in 1 3; do
      "${PY}" "${HERE}/evaluation/evaluate.py" --logdir "${RUN}" --track "${TRACK}" --stage "${ST}" \
          --episodes 200 --laps "${L}" 2>&1 | tee -a "${RUN}/eval.log"
    done
  done
  log "Done: ${RUN}"; exit 0
fi

# ---- real-flight fine-tune (training/finetune_real.py) and its ramp (training/finetune_ramp.py)
if [ "${MODE}" = "real" ] || [ "${MODE}" = "ramp" ] || [ "${MODE}" = "airoff" ] || [ "${MODE}" = "floor" ] || [ "${MODE}" = "delay" ] || [ "${MODE}" = "finish" ] || [ "${MODE}" = "noair" ]; then
  quick_setup
  if [ "${MODE}" = "real" ]; then
    FT_SCRIPT=finetune_real.py; FT_REPORT="FINAL_REPORT.md, finetune_real.json"
    RUN="${FT_RUN:-${LOGROOT}/ctba-real-${TRACK}-$(date +%Y%m%d-%H%M%S)}"
    SRC_GLOB="${LOGROOT}/ctba-${TRACK}-*/snapshots/step_000016000000"
  elif [ "${MODE}" = "ramp" ]; then
    FT_SCRIPT=finetune_ramp.py; FT_REPORT="RAMP_REPORT.md, finetune_real.json"
    RUN="${FT_RUN:-${LOGROOT}/ctba-ramp-${TRACK}-$(date +%Y%m%d-%H%M%S)}"
    SRC_GLOB="${LOGROOT}/ctba-real-${TRACK}-*/snapshots/step_000002000000"
  elif [ "${MODE}" = "airoff" ]; then
    FT_SCRIPT=finetune_airoff.py; FT_REPORT="AIROFF_REPORT.md, finetune_real.json"
    RUN="${FT_RUN:-${LOGROOT}/ctba-airoff-${TRACK}-$(date +%Y%m%d-%H%M%S)}"
    SRC_GLOB="${LOGROOT}/ctba-${TRACK}-*/snapshots/step_000016000000"
  elif [ "${MODE}" = "floor" ]; then
    FT_SCRIPT=finetune_airoff.py; FT_REPORT="AIROFF_REPORT.md, finetune_real.json"
    RUN="${FT_RUN:-${LOGROOT}/ctba-floor-${TRACK}-$(date +%Y%m%d-%H%M%S)}"
    SRC_GLOB="${LOGROOT}/ctba-${TRACK}-*/snapshots/step_000016000000"
    FT_ARGS=(--train-stage h1 --argmax --until 2.7e6)
  elif [ "${MODE}" = "finish" ] || [ "${MODE}" = "noair" ]; then
    if [ "${MODE}" = "finish" ]; then FT_REPORT="FINISH_REPORT.md, finetune_real.json"
    else FT_REPORT="NOAIR_REPORT.md, finetune_real.json"; fi
    FT_SCRIPT=finetune_airoff.py
    RUN="${FT_RUN:-$(ls -dt "${LOGROOT}"/ctba-delay-"${TRACK}"-* 2>/dev/null | head -1)}"
    { [ -n "${RUN}" ] && [ -e "${RUN}/ckpt/latest" ]; } || die "no finished delay run to continue (pass --ft-run <dir>)"
    if [ "${MODE}" = "finish" ]; then
      FT_ARGS=(--train-stage h2 --score-stage g1r --argmax --finish --until "${CTBA_FINISH_UNTIL:-3.95e6}")
    else
      FT_ARGS=(--train-stage h2 --score-stage g1r --argmax --noair --until "${CTBA_NOAIR_UNTIL:-3.95e6}")
    fi
  else
    FT_SCRIPT=finetune_airoff.py; FT_REPORT="AIROFF_REPORT.md, finetune_real.json"
    RUN="${FT_RUN:-${LOGROOT}/ctba-delay-${TRACK}-$(date +%Y%m%d-%H%M%S)}"
    SRC_GLOB="${LOGROOT}/ctba-${TRACK}-*/snapshots/step_000016000000"
    FT_ARGS=(--train-stage h2 --score-stage g1r --argmax --until 2.7e6)
  fi
  if [ ! -e "${RUN}/ckpt/latest" ]; then
    if [ -z "${FT_SRC}" ]; then
      # shellcheck disable=SC2086
      FT_SRC="$(ls -dt ${SRC_GLOB} 2>/dev/null | head -1)"
      [ -n "${FT_SRC}" ] || die "no source matching ${SRC_GLOB}; pass it: --finetune-${MODE} <dir>"
    fi
    [ -e "${FT_SRC}" ] || die "no source at ${FT_SRC}"
  fi
  REPLAY_SIZE="${CTBA_REPLAY_SIZE:-2500000}"
  REPLAY_SIZE="$(python3 -c "print(int(float('${REPLAY_SIZE}')))")"
  # RAM: the replay holds 11.3 KB per step uncompressed (measured 2026-12-02: each step also keeps
  # the policy latent, dyn/deter 8 KB + dyn/stoch 2 KB); the trainer, 16 env workers and the
  # failure-start buffers need ~12 GB more.  Refuse to start above 60% of what is available (FINETUNE_PLAN.md)
  # (the run that died at 7.62M carried 1.5M demonstration steps on top of its replay).
  if [ -r /proc/meminfo ]; then
    AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
    NEED_GB=$(python3 -c "print(int(${REPLAY_SIZE} * 11500 / 2**30 + 12))")
    echo "RAM: available ${AVAIL_GB} GB, this run needs ~${NEED_GB} GB (replay ${REPLAY_SIZE} steps)"
    [ "${NEED_GB}" -le $(( AVAIL_GB * 60 / 100 )) ] || \
      die "not enough RAM: lower CTBA_REPLAY_SIZE (e.g. CTBA_REPLAY_SIZE=$(( (AVAIL_GB * 60 / 100 - 12) * 1024 * 1024 * 1024 / 11500 / 100000 * 100000 )))"
  fi
  mkdir -p "${RUN}/replay"
  # disk (measured): replay chunks 4.0 KB/step compressed, pruned to the replay size (2.5M -> ~10 GB),
  # ~22 snapshots x 120 MB, checkpoints / logs / evaluations ~0.5 GB
  # a resumed run already holds (part of) its replay on this disk
  HAVE_KB=$(du -sk "${RUN}/replay" 2>/dev/null | awk '{print $1}')
  NEED_DISK=$(python3 -c "print(int(max(${REPLAY_SIZE} * 4100 - ${HAVE_KB:-0} * 1024, 0) / 2**30 + 3.5 + 1))")
  FREE_GB=$(df -Pk "${RUN}" | awk 'NR==2 {printf "%d", $4 / 1048576}')
  echo "disk: ${FREE_GB} GB free at ${RUN} (this run writes ~$(( NEED_DISK - 1 )) GB)"
  [ "${FREE_GB}" -ge "${NEED_DISK}" ] || die "less than ${NEED_DISK} GB free on the disk holding ${RUN}"
  log "fine-tune (${FT_SCRIPT}) ${FT_SRC:-(resume)} -> ${RUN}"
  "${PY}" "${SKYDREAMER}/training/prune_replay.py" --logdir "${RUN}" --keep-steps "${REPLAY_SIZE}" \
      --interval 600 >> "${RUN}/prune.log" 2>&1 &
  PRUNER=$!
  "${PY}" "${SKYDREAMER}/training/milestone_snapshots.py" --logdir "${RUN}" --every "${SNAP_EVERY}" \
      --interval 300 >> "${RUN}/snapshots.log" 2>&1 &
  SNAPPER=$!
  trap 'kill ${PRUNER} ${SNAPPER} 2>/dev/null || true' EXIT
  SRC_ARGS=()
  [ -n "${FT_SRC}" ] && SRC_ARGS=(--source "${FT_SRC}")
  "${PY}" "${HERE}/training/${FT_SCRIPT}" ${SRC_ARGS[@]+"${SRC_ARGS[@]}"} --logdir "${RUN}" --track "${TRACK}" \
      --replay-size "${REPLAY_SIZE}" ${FT_ARGS[@]+"${FT_ARGS[@]}"} \
      --jax.prealloc False --run.envs "${ENVS}" ${JAX_ARGS[@]+"${JAX_ARGS[@]}"} "${LOG_ARGS[@]}" \
      ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -a "${RUN}/train.log"
  rc=${PIPESTATUS[0]}
  log "finished (exit ${rc}): ${RUN}  -- ${FT_REPORT}"
  exit "${rc}"
fi

# ---- train / resume -------------------------------------------------------
quick_setup
if [ "${MODE}" = "resume" ]; then
  RUN="$(ls -dt "${LOGROOT}"/ctba-* 2>/dev/null | head -1)"
  [ -n "${RUN}" ] || die "nothing to resume in ${LOGROOT}"
  [ -n "${FROM_STAGE}" ] || FROM_STAGE="$(cat "${RUN}/stage" 2>/dev/null || echo 1)"
  log "resuming ${RUN} at stage ${FROM_STAGE}"
else
  RUN="${LOGROOT}/ctba-${TRACK}-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "${RUN}/replay"
  FROM_STAGE="${FROM_STAGE:-1}"
  if ls "${DEMOS}/replay/"*.npz >/dev/null 2>&1; then
    cp "${DEMOS}/replay/"*.npz "${RUN}/replay/"
    cp "${DEMOS}/replay/.demo-chunks" "${RUN}/replay/" 2>/dev/null || true
    echo "seeded $(ls "${DEMOS}/replay/"*.npz | wc -l) demonstration chunks from ${DEMOS}"
  else
    echo "WARNING: no demonstrations at ${DEMOS} (./run.sh --collect-demos); stage 1 starts without"
  fi
  log "new run ${RUN}"
fi

# Replay chunks are never deleted by DreamerV3; skydreamer's pruner keeps the disk
# bounded and leaves the demonstration chunks alone.  Snapshots every 0.5M.
"${PY}" "${SKYDREAMER}/training/prune_replay.py" --logdir "${RUN}" --keep-steps 10000000 \
    --interval 600 >> "${RUN}/prune.log" 2>&1 &
PRUNER=$!
"${PY}" "${SKYDREAMER}/training/milestone_snapshots.py" --logdir "${RUN}" --every "${SNAP_EVERY}" \
    --interval 300 >> "${RUN}/snapshots.log" 2>&1 &
SNAPPER=$!
trap 'kill ${PRUNER} ${SNAPPER} 2>/dev/null || true' EXIT

"${PY}" "${HERE}/training/train.py" --logdir "${RUN}" --track "${TRACK}" --from-stage "${FROM_STAGE}" \
    --jax.prealloc False --run.envs "${ENVS}" ${JAX_ARGS[@]+"${JAX_ARGS[@]}"} "${LOG_ARGS[@]}" \
    ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -a "${RUN}/train.log"

log "evaluation"
for L in 1 3; do
  "${PY}" "${HERE}/evaluation/evaluate.py" --logdir "${RUN}" --track "${TRACK}" --episodes 200 --laps "${L}" \
      2>&1 | tee -a "${RUN}/eval.log"
done
log "Done: ${RUN}"
