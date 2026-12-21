#!/usr/bin/env bash
#
# One command, from a fresh clone to a trained and evaluated SkyDreamer policy.
#
#   ./run.sh --smoke      ~5 min   verify the whole pipeline works. DO THIS FIRST.
#   ./run.sh              ~30-50 h the paper's run: 17M steps, 3 phases, then eval
#   ./run.sh --resume              continue the newest run after an interruption
#
#   ./run.sh --collect-demos  ~4 min
#       Fly the demonstration controller and write ~800 successful episodes to
#       ./demos.  Needs no checkpoint and no previous run.  CPU only.
#
#   ./run.sh --warm-start <ckpt> --demos <dir>
#       Start a fresh 3-phase run that keeps a previous run's *world model* and
#       throws its actor-critic away, with demonstrations already in the replay
#       buffer.  <ckpt> is a `ckpt` directory from an earlier run; <dir> is what
#       training/collect_demos.py wrote (its `replay/` is copied in).  Both are
#       optional and independent.  See docs/deviations.md.
#   ./run.sh --hw ...
#       Any of the above on OUR drone and gate instead of the paper's (2.1 m gate
#       frame, camera 10 cm forward, thrust-to-weight 4.1, a window sized for the
#       airframe; docs/hardware.md).  The world model is trained from scratch --
#       the images differ too much to warm-start from a paper-gate run.
#         ./run.sh --hw --collect-demos
#         ./run.sh --hw --demos demos_hw
#         ./run.sh --hw --warm-start warm_hw --demos demos_hw
#       The last keeps a previous hw run's world model (copy its `ckpt` directory
#       to warm_hw/) with the actor-critic fresh -- the recipe that worked on the
#       paper's drone (docs/deviations.md).  `./run.sh --resume` picks --hw up from
#       the run's own config.
#       Evaluate with ./run_test.sh, which scores such a run on the `physical`
#       protocol (the airframe's whole footprint against the real 1.5 m opening).
#
#   ./run.sh --finetune <ckpt>      ~33 h   run 6
#       Fine-tune a finished paper-drone agent -- world model, actor, critic and
#       optimizer state, all of it -- on our drone and gate, switching our
#       conditions on in stages (training/train.py, 9M steps).  <ckpt> is run 3's
#       17M `ckpt` directory.  Fresh replay buffer, no demonstrations needed.
#       Evaluate with ./run_test.sh as for --hw; ./run.sh --resume continues it.
#   ./run.sh --finetune <ckpt> --team   ~37 h   run 7
#       The same, from run 6's 9M `ckpt` onto our real track and gate
#       (track.TEAM_TRACK): our gate on the old layout, then our layout, then the
#       real window, then the phase-3 fine-tune (training/train.py, 10M steps).
#       ./run_test.sh scores it on our track, 1 and 3 laps; ./run.sh --resume
#       continues it.
#       If its 4M check fails (docs/deviations.md), demonstrations on our track are
#       the fallback, added to the running run's buffer:
#         ./run.sh --collect-demos --team          -> ./demos_team (~5 min, CPU)
#         ./run.sh --resume --demos demos_team
#   ./run.sh --finetune <ckpt> --team2 --demos demos_team   ~30 h   run 7b
#       Run 7 failed its 4M check (0%: it reached G2 at ~14 m/s and hit the
#       ceiling).  A new run from run 7's 4M snapshot, under our track's speed
#       limit (track.V_CAP, 4 m/s) with demonstrations in the buffer from the
#       start (training/train.py, 8M steps).  Scored and resumed as run 7.
#   ./run.sh --finetune <ckpt> --team3   ~11 h   run 7c
#       Run 7b's 8M `ckpt` (39.5% physical, 1 lap), sharpened: the train window
#       at the real 0.45 m and a steeper speed penalty (hardware `hwp_`), phase-3
#       settings throughout, no demonstrations (training/train.py, 3M steps).
#       Scored and resumed as run 7.
#   ./run.sh --finetune <ckpt> --team4   ~9 h   run 7d
#       Run 7b's 8M `ckpt` again: 7c's window, 7b's speed penalty, and the crash
#       test at the real floor (track.FLOOR), phase-3 settings, no demonstrations
#       (training/train.py, 2M steps).  Scored and resumed as run 7.
#   ./run.sh --finetune <ckpt> --team7   ~13 h   run 7g
#   ./run.sh --finetune <ckpt> --team10  ~14 h   run 7k (from run 7f's 3M snapshot)
#       7f's settings on the track with G1 and G4 raised 0.5 m (track.TEAM44UP_TRACK),
#       3M steps, snapshots every 0.25M; compare with run_compare.sh --track team44up.
#   ./run.sh --finetune <ckpt> --oracle  ~9 h    run 7j, a diagnostic (from run 7f's 3M
#       snapshot converted by training/oracle_ckpt.py): 7f's settings with the true state
#       in the encoder's input (hardware `hwo_`), 2M steps, snapshots every 0.25M.
#       Never deployable; it measures how much of the gap is estimation.
#   ./run.sh --finetune <ckpt> --team9   ~9 h    run 7i (from run 7f's 3M snapshot)
#       7f's settings plus each gate's approach line (track.APPROACH; hardware
#       `hwi_`), 2M steps, snapshots every 0.25M (SKYDREAMER_SNAPSHOT_EVERY
#       overrides): pick the best with run_compare.sh.
#   ./run.sh --finetune <ckpt> --team8   ~9 h    run 7h (from run 7f's 3M snapshot)
#       Run 7f's 3M snapshot `ckpt`: 7f's settings plus a gate margin -- the
#       airframe's worst point charged beyond 0.45 m at the real plane
#       (track.gate_margin_penalty) (training/train.py, 3M steps).  Scored and
#       resumed as run 7.
#   ./run.sh --finetune <ckpt> --team6   ~22 h   run 7f
#       Run 7e's 3M `ckpt`: 7e's settings, with the real gate plane scored and
#       tested on the whole airframe against the opening (track.swept_offset), an
#       altitude margin over the floor (track.altitude_penalty), twice the floor
#       penalty, and the mask erosion thinning our frame instead of wiping it
#       (track.ERODE_PX) (training/train.py, 5M steps).  Scored and resumed as run 7.
#   ./run.sh --finetune <ckpt> --team5   ~13 h   run 7e
#       Run 7b's 8M `ckpt` (7d's 2M fell to 32%): 7d's settings, launched from the floor in front of G1
#       (track.LAUNCH) and penalized for a sink it could no longer stop
#       (track.floor_penalty), phase-3 settings, no demonstrations
#       (training/train.py, 3M steps).  Scored and resumed as run 7.
#
#   Every training run also keeps a copy of its checkpoint every 1M steps in
#   <run>/snapshots/step_<N>/ (SKYDREAMER_SNAPSHOT_EVERY; 0 turns it off), so any
#   point of the run can still be scored afterwards:
#       .venv/bin/python evaluation/evaluate.py --logdir <run>/snapshots/step_<N> ...
#   ./run.sh --setup-only ~10 min  install everything, train nothing
#   ./run.sh --eval-only  ~10 min  re-evaluate the newest run (100 eps x 5 laps)
#   ./run.sh --video      ~5 min   render the newest run flying (gif + figures)
#
# Add `--big` to either of the last two to use the Figure 9 track the policy
# never trained on, i.e. the out-of-distribution test:
#
#   ./run.sh --eval-only --big     zero-shot numbers on the unseen big track
#   ./run.sh --video --big         and the same flight rendered
#
# Or all four of those in sequence, which is everything a finished run has to
# say -- scored and rendered on both tracks:
#
#   ./run.sh --all        ~25 min
#
# Nothing is needed on the server beyond an NVIDIA GPU, a CUDA driver, git and
# curl. Python is installed by uv; no root, no conda, no system packages.
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

DV3_COMMIT="cdf570902b1eaba193cc8ef69426cd4edde1b0bc"   # the commit SkyDreamer cites (III-A)
DV3_DIR="${ROOT}/third_party/dreamerv3"
VENV="${SKYDREAMER_VENV:-${ROOT}/.venv}"
PY_VERSION="3.11"            # jax 0.4.33, which dreamerv3 pins, supports 3.10-3.12
LOGROOT="${SKYDREAMER_LOGDIR:-${ROOT}/logdir}"

MODE="full"
HW=0
HW_TAG=""
PRESET="small"
EXTRA=()
WARM_CKPT=""
FT_CKPT=""
TEAM=0
DEMOS="${SKYDREAMER_DEMOS:-}"
DEMO_SCAN="${SKYDREAMER_DEMO_SCAN:-6000}"
DEMO_KEEP="${SKYDREAMER_DEMO_KEEP:-800}"
NEXT=""
for arg in "$@"; do
  if [ -n "${NEXT}" ]; then
    case "${NEXT}" in
      ckpt)  WARM_CKPT="${arg}" ;;
      ft)    FT_CKPT="${arg}" ;;
      demos) DEMOS="${arg}" ;;
    esac
    NEXT=""; continue
  fi
  case "${arg}" in
    --smoke)      MODE="smoke" ;;
    --collect-demos) MODE="demos" ;;
    --warm-start) NEXT="ckpt" ;;
    --finetune)   NEXT="ft" ;;
    --team)       TEAM=1 ;;
    --team2)      TEAM=2 ;;
    --team3)      TEAM=3 ;;
    --team4)      TEAM=4 ;;
    --team5)      TEAM=5 ;;
    --team6)      TEAM=6 ;;
    --team7)      TEAM=7 ;;
    --team8)      TEAM=8 ;;
    --team9)      TEAM=9 ;;
    --oracle)     TEAM=10 ;;
    --team10)     TEAM=11 ;;
    --demos)      NEXT="demos" ;;
    --resume)     MODE="resume" ;;
    --setup-only) MODE="setup" ;;
    --eval-only)  MODE="eval" ;;
    --video)      MODE="video" ;;
    --all)        MODE="all" ;;
    --big)        PRESET="big" ;;
    --hw)         HW=1; HW_TAG="-hw" ;;
    *)            EXTRA+=("${arg}") ;;
  esac
done

# `--big` selects the big-track *training* preset; for eval and video it has to
# become the `--track big` those scripts take, so that `--eval-only --big` and
# `--eval-only --track big` mean the same thing.
TRACK_ARGS=()
if [ "${PRESET}" = "big" ]; then TRACK_ARGS=(--track big); fi

# A fine-tuning run is a run on our hardware, under its own name.  `--team`
# picks run 7's schedule (our real track) instead of run 6's.
FT=0
FT_SCHED="hw"
if [ -n "${FT_CKPT}" ]; then
  FT=1; HW=1; HW_TAG="-hwft"
  if [ "${TEAM}" = "1" ]; then FT_SCHED="team"; HW_TAG="-team"; fi
  if [ "${TEAM}" = "2" ]; then FT_SCHED="team2"; HW_TAG="-team2"; fi
  if [ "${TEAM}" = "3" ]; then FT_SCHED="team3"; HW_TAG="-team3"; fi
  if [ "${TEAM}" = "4" ]; then FT_SCHED="team4"; HW_TAG="-team4"; fi
  if [ "${TEAM}" = "5" ]; then FT_SCHED="team5"; HW_TAG="-team5"; fi
  if [ "${TEAM}" = "6" ]; then FT_SCHED="team6"; HW_TAG="-team6"; fi
  if [ "${TEAM}" = "7" ]; then FT_SCHED="team7"; HW_TAG="-team7"; fi
  if [ "${TEAM}" = "8" ]; then FT_SCHED="team8"; HW_TAG="-team8"; fi
  if [ "${TEAM}" = "9" ]; then FT_SCHED="team9"; HW_TAG="-team9"; fi
  if [ "${TEAM}" = "10" ]; then FT_SCHED="oracle"; HW_TAG="-oracle"; fi
  if [ "${TEAM}" = "11" ]; then FT_SCHED="team10"; HW_TAG="-team10"; fi
fi
SNAP_EVERY="${SKYDREAMER_SNAPSHOT_EVERY:-1e6}"

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
# An aborted run leaves an empty logdir behind, and it sorts newest -- so pick
# the newest one that actually has a config.yaml in it.
latest_run() {
  ls -td "${LOGROOT}"/*/ 2>/dev/null | while read -r d; do
    [ -f "${d}config.yaml" ] && { printf '%s' "${d%/}"; return; }
  done
}
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
if [ "${TEAM}" = "2" ] && [ "${FT}" = "0" ]; then
  die "--team2 is a fine-tuning schedule: ./run.sh --finetune <run 7 4M snapshot> --team2 --demos demos_team
     (demonstrations: ./run.sh --collect-demos --team)"
fi
if { [ "${TEAM}" = "3" ] || [ "${TEAM}" = "4" ]; } && [ "${FT}" = "0" ]; then
  die "--team${TEAM} is a fine-tuning schedule: ./run.sh --finetune <run 7b ckpt> --team${TEAM}"
fi
if [ "${TEAM}" = "5" ] && [ "${FT}" = "0" ]; then
  die "--team5 is a fine-tuning schedule: ./run.sh --finetune <run 7b ckpt> --team5"
fi
if [ "${TEAM}" = "6" ] && [ "${FT}" = "0" ]; then
  die "--team6 is a fine-tuning schedule: ./run.sh --finetune <run 7e 3M ckpt> --team6"
fi
if [ "${TEAM}" = "7" ] && [ "${FT}" = "0" ]; then
  die "--team7 is a fine-tuning schedule: ./run.sh --finetune <run 7f 3M ckpt> --team7"
fi
if [ "${TEAM}" = "8" ] && [ "${FT}" = "0" ]; then
  die "--team8 is a fine-tuning schedule: ./run.sh --finetune <run 7f 3M snapshot>/ckpt --team8"
fi
if [ "${TEAM}" = "9" ] && [ "${FT}" = "0" ]; then
  die "--team9 is a fine-tuning schedule: ./run.sh --finetune <run 7f 3M snapshot>/ckpt --team9"
fi
if [ "${TEAM}" = "10" ] && [ "${FT}" = "0" ]; then
  die "--oracle is a fine-tuning schedule: python training/oracle_ckpt.py <run 7f 3M snapshot>/ckpt oracle_7f3M/ckpt
     then ./run.sh --finetune oracle_7f3M/ckpt --oracle"
fi
if [ "${TEAM}" = "11" ] && [ "${FT}" = "0" ]; then
  die "--team10 is a fine-tuning schedule: ./run.sh --finetune <run 7f 3M snapshot>/ckpt --team10"
fi
if { [ "${TEAM}" = "3" ] || [ "${TEAM}" = "4" ] || [ "${TEAM}" = "5" ] || [ "${TEAM}" = "6" ] || [ "${TEAM}" = "7" ] || [ "${TEAM}" = "8" ] || [ "${TEAM}" = "9" ] || [ "${TEAM}" = "10" ] || [ "${TEAM}" = "11" ]; } && [ -n "${DEMOS}" ]; then
  die "--team${TEAM} trains without demonstrations (run 7b's agent flies the track itself,
     and run 7b, which held them in its buffer, ran out of RAM); drop --demos"
fi
if [ "${TEAM}" = "1" ] && [ "${FT}" = "0" ] && [ "${MODE}" != "resume" ] && [ "${MODE}" != "demos" ]; then
  die "--team is a fine-tuning schedule: ./run.sh --finetune <run 6 ckpt> --team
     (or ./run.sh --collect-demos --team for demonstrations on our track)"
fi

# --------------------------------------------------------------------------
log "Environment"
# --------------------------------------------------------------------------
for tool in git curl; do
  command -v "${tool}" >/dev/null 2>&1 || die \
    "${tool} is missing. On a bare NVIDIA CUDA image:  apt-get update && apt-get install -y git curl"
done

# DreamerV3's `jax.platform` defaults to cuda and embodied.jax.setup() applies
# it for real, so it has to match the machine.
JAX_ARGS=()
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "no nvidia-smi found -- running on CPU (fine for --smoke, useless for a real run)"
  JAX_ARGS=(--jax.platform cpu)
fi

# Two separate resource constraints, and they are not the same size.
#
# RAM: DreamerV3 holds the replay working set uncompressed (4596 B/step,
# embodied/core/replay.py: self.chunks), so replay.size 10e6 is ~46 GB of RAM.
#
# DISK: chunks are written with np.savez_compressed but the binary masks
# barely compress once the policy actually flies -- measured 3782 B/step on a
# real run, only 1.2x. Worse, DreamerV3 never deletes old chunk files, so the
# directory grows with the whole run, not the buffer window.
#
# The two are INDEPENDENT.  `replay.size` is the algorithm: how far back the
# world model can sample, and it lives in RAM.  The files under logdir/replay
# exist only so a restart can refill that buffer -- `Replay.save()` returns no
# manifest and `Replay.load()` just reads whatever *.npz files are present,
# newest first, up to `capacity`.  Finding fewer is not an error, it simply
# recovers less.
#
# So on a small disk, keep the paper's replay.size and shrink only the mirror:
#   SKYDREAMER_REPLAY_DISK_STEPS=4e6 ./run.sh
# That is ~19 GB of disk with the buffer still at the paper's 10e6 in RAM.
# The only thing given up is how much buffer survives a crash.
REPLAY_STEPS=10000000
TOTAL_STEPS=17000000
RAM_NEED_GB=$(( REPLAY_STEPS * 4596 / 1000000000 ))
# With the pruner running, disk is bounded by the buffer window (plus its
# 1.25 margin) rather than by TOTAL_STEPS, plus ~9 GB of venv and CUDA wheels.
DISK_STEPS=$(printf '%.0f' "${SKYDREAMER_REPLAY_DISK_STEPS:-${REPLAY_STEPS}}")
DISK_NEED_GB=$(( DISK_STEPS * 3782 * 5 / 4 / 1000000000 + 9 ))
DISK_GB=$(df -Pk "${ROOT}" | awk 'NR==2 {printf "%d", $4/1000000}')
# `free` inside a container reports the HOST's memory, not the cgroup limit --
# a vast.ai box with an 80 GB allocation happily prints 629 GB. Read the limit
# the kernel will actually enforce, and only fall back to `free` when there
# isn't one.
RAM_BYTES=""
for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  [ -r "${f}" ] || continue
  v=$(cat "${f}" 2>/dev/null)
  case "${v}" in
    ''|max|*[!0-9]*) continue ;;
  esac
  # cgroup v1 reports a huge sentinel when unlimited
  [ "${v}" -lt 1000000000000000 ] && RAM_BYTES="${v}" && break
done
if [ -n "${RAM_BYTES}" ]; then
  RAM_GB=$(( RAM_BYTES / 1000000000 ))
  RAM_SRC="cgroup limit"
elif command -v free >/dev/null 2>&1; then
  RAM_GB=$(free -g | awk '/^Mem:/ {print $2}')
  RAM_SRC="free (no cgroup limit found)"
else
  RAM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1000000000 ))
  RAM_SRC="sysctl"
fi
echo "needs ~${RAM_NEED_GB} GB RAM (buffer ${REPLAY_STEPS} steps) and ~${DISK_NEED_GB} GB disk (mirror ${DISK_STEPS} steps)"
echo "  available: ${RAM_GB} GB RAM (${RAM_SRC}), ${DISK_GB} GB disk free at ${ROOT}"

if [ "${MODE}" != "smoke" ] && [ "${MODE}" != "setup" ]; then
  if [ "${DISK_GB}" -lt "${DISK_NEED_GB}" ]; then
    die "not enough disk: ${DISK_GB} GB free, need ~${DISK_NEED_GB} GB.
     Shrink the on-disk mirror instead -- this does NOT change the paper's
     settings, it only limits how much buffer survives a restart:
       SKYDREAMER_REPLAY_DISK_STEPS=4e6 ./run.sh --resume
     Shrinking the buffer itself (--replay.size) WOULD deviate from the paper."
  fi
  if [ "${DISK_GB}" -lt $(( DISK_NEED_GB * 2 )) ]; then
    echo "NOTE: ${DISK_GB} GB disk is enough but not generous. Watch it with"
    echo "  watch -n600 df -h ${ROOT}"
  fi
  if [ "${RAM_GB}" -lt $(( RAM_NEED_GB + 12 )) ]; then
    echo ""
    echo "WARNING: ${RAM_GB} GB RAM for a ~${RAM_NEED_GB} GB replay buffer plus JAX and 16 env"
    echo "  workers is likely to OOM part-way through. Prefer a 128 GB machine, or"
    echo "  shrink the buffer with  ./run.sh --replay.size 5e6  (deviates from the paper)."
    echo ""
  fi
fi

# --------------------------------------------------------------------------
log "Python environment"
# --------------------------------------------------------------------------
# uv installs its own Python, so the server's system Python is irrelevant.
if ! command -v uv >/dev/null 2>&1; then
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
command -v uv >/dev/null 2>&1 || die "uv install failed; install Python ${PY_VERSION} manually and re-run"

# A venv is `bin/python` *and* `pyvenv.cfg`.  Testing only the first lets a
# half-made one through -- an interrupted setup, or a /tmp reaper pruning the
# file -- and then `uv pip install --python .../bin/python` resolves past the
# venv to the interpreter it was built from and refuses with "externally
# managed", which says nothing about the actual cause.  Rebuild instead: a venv
# is disposable, and .deps-ok goes with it so the packages are reinstalled.
# A venv built from the wrong interpreter is the third way this can be broken,
# and the least legible: everything up to the first `uv pip install` succeeds,
# and then the resolver reports that jaxlib has no wheel for the ABI tag -- an
# error that names the Python version but never says where it came from.
VENV_OK=1
[ -x "${VENV}/bin/python" ] && [ -f "${VENV}/pyvenv.cfg" ] || VENV_OK=0
if [ "${VENV_OK}" = "1" ]; then
  HAVE=$("${VENV}/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "?")
  [ "${HAVE}" = "${PY_VERSION}" ] || { VENV_OK=0; WRONG_PY="${HAVE}"; }
fi
if [ "${VENV_OK}" = "0" ]; then
  if [ -e "${VENV}" ]; then
    if [ -n "${WRONG_PY:-}" ]; then
      log "Rebuilding ${VENV}: it is Python ${WRONG_PY}, this needs ${PY_VERSION}"
    else
      log "Rebuilding the incomplete virtual environment at ${VENV}"
    fi
    rm -rf "${VENV}"
  fi
  uv venv --python "${PY_VERSION}" "${VENV}"
fi
PY="${VENV}/bin/python"
PIP=(uv pip install --python "${PY}" --quiet)
echo "python: $(${PY} -V)"

# --------------------------------------------------------------------------
log "DreamerV3 @ ${DV3_COMMIT:0:7} + SkyDreamer patch"
# --------------------------------------------------------------------------
# Stamp the checkout with the patch it was built from.  `git pull` updates the
# patch file but cannot touch an already-patched third_party/, so without this
# a pulled fix is silently ignored and the run uses stale code.
if command -v sha256sum >/dev/null 2>&1; then
  PATCH_HASH=$(sha256sum "${ROOT}/dreamerv3_patch/informed_dreamer.patch" | cut -d' ' -f1)
else
  PATCH_HASH=$(shasum -a 256 "${ROOT}/dreamerv3_patch/informed_dreamer.patch" | cut -d' ' -f1)
fi
STAMP="${DV3_DIR}/.skydreamer-patch"

if [ -d "${DV3_DIR}/.git" ] && [ "$(cat "${STAMP}" 2>/dev/null)" != "${PATCH_HASH}" ]; then
  echo "patch has changed since this checkout was made -- recreating it"
  rm -rf "${DV3_DIR}"
fi

if [ ! -d "${DV3_DIR}/.git" ]; then
  mkdir -p "$(dirname "${DV3_DIR}")"
  git clone --quiet https://github.com/danijar/dreamerv3.git "${DV3_DIR}"
  git -C "${DV3_DIR}" checkout --quiet --detach "${DV3_COMMIT}"
  git -C "${DV3_DIR}" apply "${ROOT}/dreamerv3_patch/informed_dreamer.patch"
  echo "${PATCH_HASH}" > "${STAMP}"
  echo "patched (${PATCH_HASH:0:12})"
else
  echo "already present and up to date (${PATCH_HASH:0:12})"
fi

# --------------------------------------------------------------------------
log "Dependencies"
# --------------------------------------------------------------------------
# Stamped with a version, not just touched.  An existing checkout already has
# `.deps-ok` from an earlier setup, so adding a package to the list below would
# otherwise never install on the machine that needs it most -- the one already
# mid-project.  Bump DEPS_VERSION whenever this list changes.
DEPS_VERSION=3   # 2: added matplotlib/pillow for run_test.sh; 3: pinned cuDNN
if [ "$(cat "${VENV}/.deps-ok" 2>/dev/null)" != "${DEPS_VERSION}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    # jax 0.4.33 accepts any cuDNN 9, so pip takes the newest.  9.28 (2026-11, a
    # fresh T4 box) fails every convolution with SUBLIBRARY_LOADING_FAILED: its
    # libcudnn_engines_runtime_compiled will not load.  9.5.1 is contemporary.
    "${PIP[@]}" "jax[cuda12]==0.4.33" "nvidia-cudnn-cu12==9.5.1.17"
  else
    "${PIP[@]}" "jax[cpu]==0.4.33"
  fi
  # dreamerv3's requirements.txt drags in Atari/DMLab/Minecraft extras that are
  # slow, fragile and irrelevant here. These are the ones it actually imports.
  "${PIP[@]}" "numpy<2" elements ninjax optax portal scope granular einops chex \
      jaxtyping colored_traceback tqdm "ruamel.yaml" msgpack rich cloudpickle psutil \
      pytest
  # Rendering, installed up front rather than on demand.  run_test.sh evaluates
  # a live training run and must not pip-install into the venv that run is
  # using -- resolving matplotlib could pull numpy out from under the trainer.
  "${PIP[@]}" matplotlib pillow
  "${PIP[@]}" -e "${ROOT}"
  printf '%s' "${DEPS_VERSION}" > "${VENV}/.deps-ok"
fi
"${PY}" -c "import jax; print('jax', jax.__version__, jax.devices())"

# DreamerV3's `logfn` stacks every uint8 ndim==3 observation and the `scope`
# output writes it out as one mp4 per episode.  Our 64x64 mask matches, so a
# long run quietly fills the disk with videos of segmentation masks.  Keep the
# jsonl outputs (metrics.jsonl / scores.jsonl are all we read) and drop scope.
LOG_ARGS=(--logger.outputs jsonl
          # Default filter hides epstats; add the env's own diagnostics so the
          # failure mode is visible during the run, not just at the eval after.
          --logger.filter 'score|length|fps|ratio|train/loss/|train/rand/|epstats/log/')

# `run.envs` is DreamerV3's, not the paper's (it never states a worker count),
# so it is free to match the machine.  Each worker is a spawned process running
# the environment on CPU; more of them than cores just thrashes.
CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 16)
ENVS=$(( CORES < 16 ? CORES : 16 ))
ENV_ARGS=(--run.envs "${ENVS}")
echo "env workers: ${ENVS} (machine has ${CORES} cores)"

export PYTHONPATH="${DV3_DIR}:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
# `--run.envs 16` spawns sixteen environment processes.  The environment pins
# its own computation to CPU (skydreamer/embodied_env.py), but a spawned worker
# can still open a CUDA context, so leave the trainer some headroom instead of
# letting it preallocate almost the whole card.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}"

if [ "${MODE}" = "setup" ]; then
  log "Setup complete. Run './run.sh --smoke' next."
  exit 0
fi

# --------------------------------------------------------------------------
# Scoring and rendering, shared by --eval-only / --video / --all.
do_eval() {
  log "Evaluating ${RUN_DIR} $*"
  "${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" "$@"
}

do_video() {
  # Installed by the setup step; this is a fallback for an older venv.
  "${PY}" -c "import matplotlib, PIL" 2>/dev/null || "${PIP[@]}" matplotlib pillow
  log "Rendering ${RUN_DIR} $*"
  "${PY}" "${ROOT}/evaluation/visualize.py" --logdir "${RUN_DIR}" "$@"
}

if [ "${MODE}" = "video" ]; then
  RUN_DIR="$(latest_run || true)"
  [ -n "${RUN_DIR}" ] || die "no finished run under ${LOGROOT}"
  do_video "${TRACK_ARGS[@]+"${TRACK_ARGS[@]}"}" "${EXTRA[@]+"${EXTRA[@]}"}"
  exit 0
fi

# --------------------------------------------------------------------------
if [ "${MODE}" = "eval" ]; then
  RUN_DIR="$(latest_run || true)"
  [ -n "${RUN_DIR}" ] || die "no finished run under ${LOGROOT}"
  do_eval "${TRACK_ARGS[@]+"${TRACK_ARGS[@]}"}" "${EXTRA[@]+"${EXTRA[@]}"}"
  exit 0
fi

# --------------------------------------------------------------------------
# Everything a finished run has to say, in one go: scored and rendered on the
# track it trained on, then zero-shot on the unseen Figure 9 track.
if [ "${MODE}" = "all" ]; then
  RUN_DIR="$(latest_run || true)"
  [ -n "${RUN_DIR}" ] || die "no finished run under ${LOGROOT}"
  GIVEN="${EXTRA[*]+${EXTRA[*]}}"
  [ -z "${GIVEN}" ] || die \
    "--all runs four fixed steps and takes no extra arguments; pass '${GIVEN}' to a single mode instead"

  # Each step is independent, so one failure must not cost the other three --
  # the big track in particular is out of distribution by construction, and a
  # policy falling over there is a result, not a reason to skip the renders.
  STEPS=("eval::training track"
         "eval:--track big:big track (unseen)"
         "video::training track"
         "video:--track big:big track (unseen)")
  NFAIL=0
  FAILED=""
  N=0
  for entry in "${STEPS[@]}"; do
    kind="${entry%%:*}"; rest="${entry#*:}"
    spec="${rest%%:*}"; what="${rest#*:}"
    read -r -a args <<< "${spec}"
    N=$(( N + 1 ))
    log "[${N}/${#STEPS[@]}] ${kind} on the ${what}"
    if ! "do_${kind}" "${args[@]+"${args[@]}"}"; then
      NFAIL=$(( NFAIL + 1 ))
      FAILED="${FAILED}${FAILED:+, }${kind} ${spec}"
      printf '\033[1;31m  step failed: %s %s -- continuing\033[0m\n' "${kind}" "${spec}" >&2
    fi
  done

  log "Done"
  echo "  training track   ${RUN_DIR}/evaluation.txt      ${RUN_DIR}/video/"
  echo "  big track (OOD)  ${RUN_DIR}/evaluation_big.txt  ${RUN_DIR}/video_big/"
  if [ "${NFAIL}" -ne 0 ]; then
    printf '\033[1;31m  %d of %d steps failed: %s\033[0m\n' \
        "${NFAIL}" "${#STEPS[@]}" "${FAILED}" >&2
    exit 1
  fi
  exit 0
fi

# --------------------------------------------------------------------------
if [ "${MODE}" = "smoke" ]; then
  RUN_DIR="${LOGROOT}/smoke${HW_TAG}-$(date +%Y%m%d-%H%M%S)"
  HW_TASK=()
  [ "${HW}" = "0" ] || HW_TASK=(--task skydreamer_hw_inverted_loop)
  log "Smoke test -> ${RUN_DIR}"
  echo "Tiny model, 2k steps. Proves the pipeline runs; the policy will be useless."
  "${PY}" -m pytest "${ROOT}/tests" -q -x
  "${PY}" "${DV3_DIR}/dreamerv3/main.py" \
      --configs skydreamer size1m --logdir "${RUN_DIR}" \
      ${HW_TASK[@]+"${HW_TASK[@]}"} \
      --run.steps 2000 --run.envs 4 --batch_size 8 --batch_length 16 \
      --report_length 16 --replay_context 1 --run.train_ratio 16 \
      --run.log_every 20 --run.report_every 1e9 --run.save_every 500 \
      "${JAX_ARGS[@]+"${JAX_ARGS[@]}"}" "${LOG_ARGS[@]}"
  "${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" --episodes 8 --laps 1
  if [ "${HW}" = "1" ]; then
    "${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" --episodes 8 --laps 1 \
        --protocol physical
  fi
  log "Smoke test passed. Now run './run.sh' for the real thing."
  exit 0
fi

# --------------------------------------------------------------------------
if [ "${MODE}" = "demos" ]; then
  log "Collecting demonstrations"
  echo "The controller completes a 2000-step episode about one time in six, so"
  echo "this screens thousands of seeds and keeps the ones that survive."
  HW_ARGS=()
  if [ "${TEAM}" = "1" ]; then
    # our real track and gate, the task run 7 ends on (hw_team, window 0.50)
    HW_ARGS=(--task hw_team)
    OUT="${EXTRA_OUT:-${ROOT}/demos_team}"
  elif [ "${HW}" = "1" ]; then
    HW_ARGS=(--hw)
    OUT="${EXTRA_OUT:-${ROOT}/demos_hw}"
  fi
  OUT="${EXTRA_OUT:-${OUT:-${ROOT}/demos}}"
  "${PY}" "${ROOT}/training/collect_demos.py" --preset "${PRESET}" --out "${OUT}" \
      "${HW_ARGS[@]+"${HW_ARGS[@]}"}" \
      --episodes "${DEMO_SCAN}" --max-keep "${DEMO_KEEP}" \
      "${EXTRA[@]+"${EXTRA[@]}"}"
  log "Done"
  echo "  demonstrations  ${OUT}/replay"
  if [ "${TEAM}" = "1" ]; then
    echo "  start run 7b with  ./run.sh --finetune <run 7 4M snapshot>/ckpt --team2 --demos ${OUT}"
  else
    echo "  seed them with  ./run.sh ${HW_TAG:+--hw }--demos ${OUT}"
  fi
  exit 0
fi

# --------------------------------------------------------------------------
# The paper's run, section III-A: three phases, 17M steps total.
#   phase 1   0 ->  8M   defaults
#   phase 2   8M -> 13M  batch_length 64 -> 256
#   phase 3  13M -> 17M  entropy 3e-4 -> 1e-5, lr 4e-5 -> 2e-6
# --------------------------------------------------------------------------
if [ "${MODE}" = "resume" ]; then
  RUN_DIR="$(latest_run || true)"
  [ -n "${RUN_DIR}" ] || die "no run to resume under ${LOGROOT}"
  log "Resuming ${RUN_DIR}"
  echo "DreamerV3 picks up from the checkpoint in this logdir; phases re-run"
  echo "cheaply because run.steps is a cumulative ceiling."
  # DreamerV3 rebuilds its config from the command line, not from the logdir, so
  # resuming a run trained on our hardware without --hw would quietly continue it
  # on the paper's drone and gate.  Read the task the run was started with instead.
  # A fine-tuning run says so in a file of its own: its config.yaml names
  # whichever stage it was in, and the last stage's task is the same as --hw's.
  if [ -f "${RUN_DIR}/finetune" ]; then
    FT=1; HW=1; HW_TAG="-hwft"
    # Run 6 predates the schedule file, and its schedule is the default.
    FT_SCHED="$(cat "${RUN_DIR}/finetune_schedule" 2>/dev/null || echo hw)"
    echo "this is a fine-tuning run (${FT_SCHED}) -- resuming its stages (from $(cat "${RUN_DIR}/finetune"))"
  elif grep -q 'task: skydreamer_hw' "${RUN_DIR}/config.yaml" 2>/dev/null && [ "${HW}" = "0" ]; then
    HW=1; HW_TAG="-hw"
    echo "this run was trained on our drone and gate -- resuming with --hw"
  fi
  # A resumed run restores its own checkpoint; a warm start would be overwritten
  # by it anyway, so drop one if it was passed.
  WARM_CKPT=""
  FT_CKPT=""
else
  RUN_DIR="${LOGROOT}/${PRESET}${HW_TAG}-$(date +%Y%m%d-%H%M%S)"
  log "Training -> ${RUN_DIR}"
  if [ "${FT}" = "1" ]; then
    [ -z "${WARM_CKPT}" ] || die "--finetune loads the whole agent; drop --warm-start"
    if [ "${FT_SCHED}" = "team10" ]; then
      echo "Fine-tuning ${FT_CKPT} on our track with G1 and G4 raised 0.5 m: 7f's settings otherwise (training/train.py)."
    elif [ "${FT_SCHED}" = "oracle" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track: 7f's settings with the true state as an input -- a diagnostic, never deployable (training/train.py)."
    elif [ "${FT_SCHED}" = "team9" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track: 7f's settings plus each gate's approach line (training/train.py)."
    elif [ "${FT_SCHED}" = "team8" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track: 7f's settings plus a cost on leaning before the airframe is off the floor (training/train.py)."
    elif [ "${FT_SCHED}" = "team7" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track: 7f's settings plus the gate margin on the airframe (training/train.py)."
    elif [ "${FT_SCHED}" = "team6" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track: airframe gate test, altitude margin, stronger floor penalty (training/train.py)."
    elif [ "${FT_SCHED}" = "team5" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track, launched from the floor, with the floor penalty (training/train.py)."
    elif [ "${FT_SCHED}" = "team4" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track at the real gate window and floor (training/train.py)."
    elif [ "${FT_SCHED}" = "team3" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track at the real gate window (training/train.py)."
    elif [ "${FT_SCHED}" = "team2" ]; then
      echo "Fine-tuning ${FT_CKPT} on our real track under its speed limit, in stages (training/train.py)."
    elif [ "${FT_SCHED}" = "team" ]; then
      echo "Fine-tuning ${FT_CKPT} onto our real track and gate, in stages (training/train.py)."
    else
      echo "Fine-tuning ${FT_CKPT} on our drone and gate, in stages (training/train.py)."
    fi
  elif [ "${HW}" = "1" ]; then
    if [ -n "${WARM_CKPT}" ]; then
      echo "Our drone and gate: hw_* task (docs/hardware.md); world model from ${WARM_CKPT}."
    else
      echo "Our drone and gate: hw_* task (docs/hardware.md); fresh world model."
    fi
  fi
  echo "Paper: ~50 h on 4/7 of an A100 80GB; a full A100 should do it in ~30 h."
  echo "Detach this (tmux/screen/nohup) -- and if the instance dies, ./run.sh --resume"
fi
mkdir -p "${RUN_DIR}"

# --- demonstrations.  Copied in before training starts, so the replay
# directory already holds them when the run opens it.  `prune_replay.py` reads
# the manifest and refuses to delete them, and the patched train.py calls
# `replay.load()` even on a fresh run, which it otherwise would not.
if [ -n "${DEMOS}" ]; then
  SRC="${DEMOS%/}"
  [ -d "${SRC}/replay" ] && SRC="${SRC}/replay"
  [ -d "${SRC}" ] || die "no demonstrations at ${DEMOS}"
  N=$(ls "${SRC}"/*.npz 2>/dev/null | wc -l | tr -d ' ')
  [ "${N}" -gt 0 ] || die "${SRC} holds no replay chunks"
  log "Seeding ${N} demonstration chunks into the replay buffer"
  mkdir -p "${RUN_DIR}/replay"
  cp "${SRC}"/*.npz "${RUN_DIR}/replay/"
  # Appended, not copied over: `--resume --demos` adds to a run that may already
  # protect demonstrations of its own.
  # (if-blocks, not `&&`: a false test would end the group non-zero and set -e
  # with pipefail would stop the script there.)
  MANIFEST="${RUN_DIR}/replay/.demo-chunks"
  {
    if [ -f "${SRC}/.demo-chunks" ]; then cat "${SRC}/.demo-chunks"; else (cd "${SRC}" && ls *.npz); fi
    if [ -f "${MANIFEST}" ]; then cat "${MANIFEST}"; fi
  } | sort -u > "${MANIFEST}.new"
  mv "${MANIFEST}.new" "${MANIFEST}"
  echo "  $(du -sh "${RUN_DIR}/replay" | cut -f1), protected from pruning"
fi

# --- warm start.  Loads only the world model from an earlier run; the
# actor-critic and every optimizer moment stay at their fresh initialisation,
# which is the point -- the old actor-critic had converged on a local optimum
# whose value the old critic had learned correctly (docs/deviations.md).
if [ -n "${WARM_CKPT}" ]; then
  [ -d "${WARM_CKPT}" ] || die "no checkpoint directory at ${WARM_CKPT}"
  # `elements.checkpoint.load` wants the directory that holds `agent.pkl`, not
  # the `ckpt` directory above it, so follow `latest` when it is there.
  if [ -f "${WARM_CKPT}/latest" ]; then
    WARM_CKPT="${WARM_CKPT}/$(cat "${WARM_CKPT}/latest")"
  fi
  [ -f "${WARM_CKPT}/agent.pkl" ] || die "no agent.pkl under ${WARM_CKPT}"
  log "Warm-starting the world model from ${WARM_CKPT}"
  echo "  loading dyn/enc/dec/rew/con; actor, critic and Adam state start fresh"
  EXTRA+=(--run.from_checkpoint "${WARM_CKPT}")
  EXTRA+=(--run.from_checkpoint_regex '^(dyn|enc|dec|rew|con)/')
fi

# --- fine-tuning.  The whole agent, optimizer state included: nothing is
# reinitialised, so the policy starts out flying the way it did on the paper's
# drone.  Only the agent comes across -- the step counter starts at 0 and the
# replay buffer empty.
if [ -n "${FT_CKPT}" ]; then
  [ -d "${FT_CKPT}" ] || die "no checkpoint directory at ${FT_CKPT}"
  if [ -f "${FT_CKPT}/latest" ]; then
    FT_CKPT="${FT_CKPT}/$(cat "${FT_CKPT}/latest")"
  fi
  [ -f "${FT_CKPT}/agent.pkl" ] || die "no agent.pkl under ${FT_CKPT}"
  FT_CKPT="$(cd "${FT_CKPT}" && pwd)"
  log "Fine-tuning the whole agent from ${FT_CKPT}"
  printf '%s\n' "${FT_CKPT}" > "${RUN_DIR}/finetune"
  printf '%s\n' "${FT_SCHED}" > "${RUN_DIR}/finetune_schedule"
  EXTRA+=(--run.from_checkpoint "${FT_CKPT}")
fi

TRAIN_HW=()
if [ "${FT}" = "1" ]; then
  TRAIN_HW=(--finetune "${FT_SCHED}")
elif [ "${HW}" = "1" ]; then
  TRAIN_HW=(--hw)
fi

# DreamerV3 never deletes replay chunks; without this the disk fills mid-run.
"${PY}" "${ROOT}/training/prune_replay.py" --logdir "${RUN_DIR}" \
    --keep-steps "${DISK_STEPS}" --interval 600 >> "${RUN_DIR}/prune.log" 2>&1 &
PRUNER=$!
SNAPPER=""
# Run 7i keeps a snapshot every 0.25M (also when resumed): every run from 7f's 3M
# was worse by 1.5M.
if { [ "${FT_SCHED}" = "team9" ] || [ "${FT_SCHED}" = "oracle" ] || [ "${FT_SCHED}" = "team10" ]; } && [ -z "${SKYDREAMER_SNAPSHOT_EVERY:-}" ]; then SNAP_EVERY=2.5e5; fi
if [ "${SNAP_EVERY}" != "0" ]; then
  # Copies files out of ckpt/ only; the trainer never waits on it.
  "${PY}" "${ROOT}/training/milestone_snapshots.py" --logdir "${RUN_DIR}" \
      --every "${SNAP_EVERY}" --interval "${SKYDREAMER_SNAPSHOT_INTERVAL:-300}" \
      >> "${RUN_DIR}/snapshots.log" 2>&1 &
  SNAPPER=$!
fi
trap 'kill ${PRUNER} ${SNAPPER} 2>/dev/null || true' EXIT

"${PY}" "${ROOT}/training/train.py" \
    --logdir "${RUN_DIR}" --preset "${PRESET}" "${TRAIN_HW[@]+"${TRAIN_HW[@]}"}" \
    --jax.prealloc False \
    "${JAX_ARGS[@]+"${JAX_ARGS[@]}"}" "${LOG_ARGS[@]}" "${ENV_ARGS[@]}" \
    "${EXTRA[@]+"${EXTRA[@]}"}" \
    2>&1 | tee -a "${RUN_DIR}/train.log"

log "Evaluating in simulation"
if [ "${FT_SCHED}" = "team" ] || [ "${FT_SCHED}" = "team2" ] || [ "${FT_SCHED}" = "team3" ] || [ "${FT_SCHED}" = "team4" ] || [ "${FT_SCHED}" = "team5" ] || [ "${FT_SCHED}" = "team6" ] || [ "${FT_SCHED}" = "team7" ] || [ "${FT_SCHED}" = "team8" ] || [ "${FT_SCHED}" = "team9" ] || [ "${FT_SCHED}" = "oracle" ] || [ "${FT_SCHED}" = "team10" ]; then
  # Our real track: 4 gates a lap, so 5 laps is 20 crossings at a 0.6 m half-opening.
  # Score the flights that matter first -- 1 lap and 3 -- against the real gate.
  for L in 1 3; do
    "${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" --episodes 200 --laps "${L}" \
        --protocol physical --tag "_${L}lap" 2>&1 | tee -a "${RUN_DIR}/eval.log"
  done
  "${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" --episodes 100 --laps 3 \
      --tag _3lap 2>&1 | tee -a "${RUN_DIR}/eval.log"
  log "Done"
  echo "  results   ${RUN_DIR}/evaluation_physical_1lap.txt  evaluation_physical_3lap.txt"
  echo "  metrics   ${RUN_DIR}/metrics.jsonl"
  echo "  weights   ${RUN_DIR}/ckpt    every ${SNAP_EVERY} steps: ${RUN_DIR}/snapshots/"
  exit 0
fi
"${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" --episodes 100 --laps 5 \
    2>&1 | tee -a "${RUN_DIR}/eval.log"
if [ "${HW}" = "1" ]; then
  log "Evaluating on our gate: the whole airframe against the real opening"
  "${PY}" "${ROOT}/evaluation/evaluate.py" --logdir "${RUN_DIR}" --episodes 200 --laps 5 \
      --protocol physical 2>&1 | tee -a "${RUN_DIR}/eval.log"
fi

log "Done"
echo "  results   ${RUN_DIR}/evaluation.txt"
echo "  metrics   ${RUN_DIR}/metrics.jsonl"
echo "  weights   ${RUN_DIR}/ckpt"
