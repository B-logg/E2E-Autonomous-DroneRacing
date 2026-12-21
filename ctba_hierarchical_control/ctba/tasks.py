"""Task names -> environment configs, and the curriculum's stages.

A task is `<stage>_<track>`, e.g. `c1_team44up`.  The track tables (room, floor,
launch, erosion, speed cap ...) are skydreamer.track's; the stage decides which
of the reward terms are on.  DreamerV3 sees the task as `ctba_<stage>_<track>`.

The curriculum (planned before training; README.md):
  c1  complete the track: demonstrations in the buffer, a loose speed cap
      (5 m/s), the centre-of-mass gate window with some leniency (0.60 m train).
  c2  regulate speed: the room's cap (4 m/s, track.V_CAP).
  c3  stay off the floor: + floor-sink penalty and the altitude margin.
      (not in the schedule since 2026-11-19: training/train.py)
  c4  clear gates with the whole airframe: the real gate plane scored and tested
      on the CAD footprint, train window = real window (0.45 m).
  ce  what every stage is scored on: c4's conditions (the real test).
  c4g / ceg  c4 / ce with every rendered mask passed through the StochGAN generator
      (weights: $STOCHGAN_WEIGHTS) before rolling shutter and erosion: the fine-tuning
      stage after the curriculum (training/finetune_stochgan.py) and its test.

The real-flight fine-tune (2026-12-02, training/finetune_real.py, real_flight_tests/second_flight_20261202/analysis/FINETUNE_PLAN.md):
  f1  stage A: c4 + the real-flight thrust model at up to half strength (params profile
      ft_a), speed cap 3.5 m/s with the strict weight, action-smoothness, hover-throttle,
      saturation and launch-overshoot terms (small smoothness weight).
  f2  stages B and C: the full thrust model (profile full), the target smoothness weight,
      wider launch box and camera tilt, G3 and recent-failure starts.
  fe  what the fine-tune is scored on: f2's plant, launch box and camera, from the floor.
  fs  stress test: the 2nd real flight's conditions at their worst (profile stress,
      launch 2.15 m straight before G1, camera tilt ~35 deg, delays in the upper half).
  r1-r3  the ramp (2026-12-04, training/finetune_ramp.py): f1's training settings with the
      plant / launch box / camera tilt moving to fe's in steps (r3 = fe's conditions).
  g1  airmode off (2026-12-05, training/finetune_airoff.py): fe's conditions with the plain thrust
      map (params profile airoff) and f1's training settings; trained on and scored on.
  gs  fs (stress) with airmode off.
  h1  g1 with 60% floor launches (train_fraction 0.4, 2026-12-06); scored as g1.
  h2 / g1r  h1 / g1 with the image delay drawn from 5-7 steps (the real camera's; 2026-12-07).
  Every f* / r* stage draws the action delay from 1-3 and the image delay from 4-8 control steps
  (params.ACTION_DELAY_FT / IMAGE_DELAY_FT; the curriculum: 1-2 and 4-7).
All stages before f1 keep the curriculum's plant (profile legacy) and no new terms.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from skydreamer import env as SE
from skydreamer import track as T

from . import airframe as A
from . import camera as CAM
from . import params as P

TRACKS = {
    "team": T.team_track,
    "team4up": T.team4up_track,
    "team14up": T.team14up_track,
    "team44up": T.team44up_track,
}


STAGES = {
    "c1": dict(v_cap=5.0, d_g=(0.60, 0.45), floor_penalty=False, alt_margin=False, swept=False),
    "c2": dict(v_cap=None, d_g=(0.60, 0.45), floor_penalty=False, alt_margin=False, swept=False),
    "c3": dict(v_cap=None, d_g=(0.60, 0.45), floor_penalty=True, alt_margin=True, swept=False),
    "c4": dict(v_cap=None, d_g=(0.45, 0.45), floor_penalty=True, alt_margin=True, swept=True),
    "ce": dict(v_cap=None, d_g=(0.45, 0.45), floor_penalty=True, alt_margin=True, swept=True),
}
STAGES["c4g"] = dict(STAGES["c4"], stochgan=True)
STAGES["ceg"] = dict(STAGES["ce"], stochgan=True)


class Shaping(NamedTuple):
    """Reward terms added for the real-flight fine-tune (per 10 ms step; 0 = off).

    Progress pays W_PROG = 5 per metre, ~0.18 per step at 3.5 m/s; the weights below are
    sized against that (FINETUNE_PLAN.md):
      w_da      * ||a_t - a_{t-1}||^2          action change (the reference paper's p3 term)
      w_hover   * (throttle - hover throttle)^2  throttle only (its p4 term)
      w_sat     * mean_i clip((|a_i| - 0.9) / 0.1, 0, 1)   saturated outputs
      launch (from the floor, before the G1 plane):
      w_lalt    * metres above G1's centre + LAUNCH_ALT_MARGIN
      w_lvz     * m/s of climb above LAUNCH_VZ
      w_lry     * (roll^2 + yaw^2) of the action during the first LAUNCH_RY_STEPS steps
    """
    w_da: float = 0.0
    w_hover: float = 0.0
    w_sat: float = 0.0
    w_lalt: float = 0.0
    w_lvz: float = 0.0
    w_lry: float = 0.0


LAUNCH_ALT_MARGIN = 0.2     # m above G1's centre
LAUNCH_VZ = 2.0             # m/s
LAUNCH_RY_STEPS = 100       # the first second
SAT_LEVEL = 0.9

V_CAP_FT = 3.5              # m/s, fine-tune speed cap (was the room's 4.0)
LAUNCH_FT = (1.5, 2.6, 0.30, 10.0)          # distance lo/hi (m), lateral half (m), yaw half (deg)
TILT_FT = (25.0, 40.0)                      # camera tilt randomization (deg)
LAUNCH_STRESS = (2.15, 2.15, 0.0, 0.0)      # 2nd real flight's fitted start (body 2.15 m before G1)
TILT_STRESS = (34.0, 36.0)                  # its fitted tilt 34.9 deg

_LAUNCH_TERMS = dict(w_lalt=2.0, w_lvz=0.5, w_lry=0.1)
_FT = dict(v_cap=V_CAP_FT, d_g=(0.45, 0.45), floor_penalty=True, alt_margin=True, swept=True, strict_speed=True,
           act_delay=P.ACTION_DELAY_FT, img_delay=P.IMAGE_DELAY_FT)
# stress: the 2nd flight's decoded delays sat at the old maxima -> the upper half of the widened ranges
DELAY_STRESS = ((2, 3), (6, 8))
STAGES["f1"] = dict(_FT, profile="ft_a", shaping=Shaping(w_da=0.10, w_hover=0.03, w_sat=0.02, **_LAUNCH_TERMS))
STAGES["f2"] = dict(_FT, profile="full", shaping=Shaping(w_da=0.25, w_hover=0.05, w_sat=0.02, **_LAUNCH_TERMS),
                    launch=LAUNCH_FT, tilt=TILT_FT, g3_frac=0.10, fail_frac=0.07)
STAGES["fe"] = dict(_FT, profile="full", shaping=STAGES["f2"]["shaping"], launch=LAUNCH_FT, tilt=TILT_FT)
STAGES["fs"] = dict(_FT, profile="stress", shaping=STAGES["f2"]["shaping"], launch=LAUNCH_STRESS, tilt=TILT_STRESS,
                    act_delay=DELAY_STRESS[0], img_delay=DELAY_STRESS[1])
# 2026-12-04 ramp (training/finetune_ramp.py): from the A-stage (f1) policy, the plant, launch
# box and camera tilt move to fe's in steps while every training setting stays f1's (shaping,
# no G3 or recent-failure starts): B (f2) changed all of them at once and lost f1 63% -> 11%.
LAUNCH_R2 = (1.65, 2.3, 0.22, 7.5)          # halfway between the curriculum's box and LAUNCH_FT
TILT_R2 = (25.0, 37.5)
STAGES["r1"] = dict(_FT, profile="ramp1", shaping=STAGES["f1"]["shaping"])
STAGES["r2"] = dict(_FT, profile="ramp2", shaping=STAGES["f1"]["shaping"], launch=LAUNCH_R2, tilt=TILT_R2)
STAGES["r3"] = dict(_FT, profile="full", shaping=STAGES["f1"]["shaping"], launch=LAUNCH_FT, tilt=TILT_FT)
# 2026-12-05 (training/finetune_airoff.py): the FC's AIRMODE is switched off; every continuation
# of the 2M agent degraded (B, r1, an f1-only control), so this restarts from 16M with f1's
# training settings and fe's conditions less airmode.
STAGES["g1"] = dict(_FT, profile="airoff", shaping=STAGES["f1"]["shaping"], launch=LAUNCH_FT, tilt=TILT_FT)
STAGES["gs"] = dict(STAGES["fs"], profile="stress_airoff")
# 2026-12-06 (finetune_airoff.py --train-stage h1): the airoff run peaked at 1.7M while its training
# score kept rising; its 3.7M lost most on lap 1 after the floor launch (G2 3 -> 16 failures).
# Training starts mid-air 70% of the time (skydreamer.env.TRAIN_FRACTION), every evaluation and
# real flight from the floor: h1 = g1 with 60% floor launches.  Evaluated, h1 is g1.
STAGES["h1"] = dict(STAGES["g1"], train_fraction=0.4)
# 2026-12-07 (run.sh --finetune-delay): the image delay drawn from what the camera can be --
# LED test 5-6 steps, the 2nd flight's world model decoded ~7 -- instead of 4-8 (1.7M flew
# 86% at 4 and 42% at 8).  g1r = g1 scored over the same 5-7.
IMG_DELAY_REAL = (5, 7)
STAGES["h2"] = dict(STAGES["h1"], img_delay=IMG_DELAY_REAL)
STAGES["g1r"] = dict(STAGES["g1"], img_delay=IMG_DELAY_REAL)
# 2026-12-08: Betaflight's mixer as it works with AIRMODE off (params.noair_thrust).  The plain map
# above (air_gain 0) gives no thrust at zero throttle and the full roll/pitch acceleration at any
# throttle; the real mixer keeps thrust and loses torque where the mix clips.  The delay run's 1.7M
# agent flew g1r 67.7% and the same 300 flights 55.3% with it (evaluation/diag_noair.py), G1 crossed
# higher (upper third 16% -> 24%).  h3 / g1rn / gsn = h2 / g1r / gs with that mixer.
STAGES["h3"] = dict(STAGES["h2"], noair_mix=True)
STAGES["g1rn"] = dict(STAGES["g1r"], noair_mix=True)
STAGES["gsn"] = dict(STAGES["gs"], noair_mix=True)
G3_INDEX = 2                # team44up: G1, G2, G3 (split-S bottom), G4

# Per-step reward weights in skydreamer.track are per 90 Hz step; ours are 100 Hz.
STEP_SCALE = T.CONTROL_FREQ / P.CONTROL_FREQ


class CtbaConfig(NamedTuple):
    base: SE.EnvConfig          # track, room, floor, reward switches (skydreamer's)
    stage: str
    track_name: str
    camera: CAM.CameraSpec = CAM.DEFAULT
    stochgan: bool = False      # rendered masks through the StochGAN generator (skydreamer/gan.py)
    profile: str = "legacy"     # plant parameter sampling profile (ctba.params.PROFILES)
    shaping: Shaping = Shaping()
    g3_frac: float = 0.0        # share of mid-air starts forced to G3's approach
    fail_frac: float = 0.0      # share of resets restored from a recent failure (ctba.embodied)
    act_lpf_hz: float = 0.0     # optional first-order filter on the policy output (0 = off; the
                                # same filter must then run on the drone, adr_ros policy node)
    act_delay: tuple = P.ACTION_DELAY   # (lo, hi) control steps, drawn per episode
    img_delay: tuple = P.IMAGE_DELAY
    noair_mix: bool = False             # Betaflight's mixer with AIRMODE off (plant._substep)


def split(task: str) -> tuple[str, str]:
    if task.startswith("ctba_"):
        task = task[len("ctba_"):]
    stage, _, track = task.partition("_")
    if stage not in STAGES or track not in TRACKS:
        raise ValueError(f"unknown task {task!r}: stages {sorted(STAGES)}, tracks {sorted(TRACKS)}")
    return stage, track


def make_config(task: str, image_size: int = 64, max_steps: int = 2000, camera: str | None = None) -> CtbaConfig:
    """`camera`: a name in ctba.camera.CAMERAS; default $CTBA_CAMERA, else the full-field Pi Cam v2 mode."""
    import os
    spec = CAM.CAMERAS[camera or os.environ.get("CTBA_CAMERA", CAM.DEFAULT.name)]
    stage, name = split(task)
    st = STAGES[stage]
    track = TRACKS[name]()
    room = T.ROOMS[name]
    reach = A.reach()
    v_cap = st["v_cap"] if st["v_cap"] is not None else T.V_CAP[name]
    launch = st.get("launch", T.LAUNCH[name][:4])
    launch = tuple(launch[:4]) + (A.rest_altitude(),)
    if "tilt" in st:
        spec = spec._replace(tilt_range=tuple(st["tilt"]))
    w_speed = T.W_SPEED_STRICT if st.get("strict_speed") else T.W_SPEED
    base = SE.EnvConfig(
        track=track,
        max_steps=max_steps,
        image_size=image_size,
        cam_offset=A.cam_offset(),
        d_g=st["d_g"],
        fov=None,                   # the policy image spans the camera's own field (ctba.camera)
        room=room,
        v_cap=v_cap,
        w_speed=w_speed * STEP_SCALE,
        floor=(reach, T.FLOOR[name]),
        launch=launch,
        air_start_alt=T.AIR_START[name],
        w_floor=(T.W_FLOOR_STRONG * STEP_SCALE) if st["floor_penalty"] else 0.0,
        erode_px=T.ERODE_PX[name],
        swept_points=A.footprint().astype(np.float32) if st["swept"] else None,
        w_alt=(T.W_ALT * STEP_SCALE) if st["alt_margin"] else 0.0,
        train_fraction=float(st.get("train_fraction", SE.TRAIN_FRACTION)),   # share of mid-air starts
    )
    stochgan = bool(st.get("stochgan", False))
    if stochgan:
        from skydreamer import gan
        gan.load()                  # fail at construction, not inside the first jitted step
    return CtbaConfig(base=base, stage=stage, track_name=name, camera=spec, stochgan=stochgan,
                      profile=st.get("profile", "legacy"), shaping=st.get("shaping", Shaping()),
                      g3_frac=float(st.get("g3_frac", 0.0)), fail_frac=float(st.get("fail_frac", 0.0)),
                      # opt-in output filter, fine-tune stages only (the curriculum's stages never had one)
                      act_lpf_hz=float(os.environ.get("CTBA_ACT_LPF_HZ", 0.0)) if "profile" in st else 0.0,
                      act_delay=tuple(st.get("act_delay", P.ACTION_DELAY)),
                      img_delay=tuple(st.get("img_delay", P.IMAGE_DELAY)),
                      noair_mix=bool(st.get("noair_mix", False)))
