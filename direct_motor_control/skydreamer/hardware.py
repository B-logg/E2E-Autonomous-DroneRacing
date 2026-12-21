"""Our flight-test drone and gate, and the swept-footprint check they allow.

Numbers are from docs/hardware.md; `(est.)` there means an estimate here too.
Nothing in training imports this: it feeds `evaluation/evaluate.py --protocol
physical` and the `--hw-*` overrides.

Body frame is NED-style, x forward, y right, z down (same as the simulator)."""

from __future__ import annotations

import numpy as np

from .params import NOMINAL
from .track import TEAM_INNER, TEAM_OUTER, W_FLOOR_STRONG, W_SPEED_STRICT

# --- gate (given) ----------------------------------------------------------
GATE_INNER = 1.5      # m, clear opening edge length
GATE_OUTER = 2.1      # m
GATE_THICKNESS = 0.05  # m

# --- drone ------------------------------------------------------------------
DIAGONAL = 0.250      # m, motor centre to motor centre (given; guards unknown)
PROP_R = 0.0635       # m, 5 in (physical radius; the dynamics' own 0.0486 is the
                      # 75% blade station and already matches a 5 in prop)
CAM_FORWARD = 0.10    # m ahead of the CoM (given)
CAM_TIP = 0.12        # m, forward extent of the camera mount (est.)
REACH = DIAGONAL / 2 + PROP_R   # m, centre to prop tip: 0.19
CAM_FOV = (114.6, 92.15)   # deg, horizontal x vertical (given); 720 x 480 px
MASS = 1.0            # kg, all-up (team, 2026-10)
MOTOR_THRUST = 1.024  # kgf per motor at full throttle (team, 2026-10)
TWR_CENTRAL = 4 * MOTOR_THRUST / MASS   # = 4.096

# The simulator's nominal thrust-to-weight, k_w * 4 * w_max^2 / g = 6.07.  Captured
# before anything here touches NOMINAL, so `apply_dynamics` always scales from the
# paper's value and calling it twice does not compound.
PAPER_K_W = NOMINAL["k_w"]
NOMINAL_TWR = PAPER_K_W * 4 * NOMINAL["w_max"] ** 2 / 9.81

# --- what a `hw_*` task changes -----------------------------------------------
# Everything below is derived from the numbers above; see docs/hardware.md.
#   gate_outer  our frame is 2.1 m outside (0.30 m wide), not the paper's 2.7 m.
#   cam_offset  camera 0.10 m ahead of the centre of mass.
#   fov         114.6 x 92.15 deg: the nominal K is a 104.4 deg square, so the columns
#               are all valid and ~6 rows top and bottom are blank (see render.fov_valid).
#   twr         k_w scaled so nominal thrust-to-weight is 4 x 1.024 kgf / 1.0 kg = 4.10
#               (team's figures).  Table III's k_w +-30% and w_max +-20% then give a
#               median ~4.0 and a 10-90% range of ~2.7-5.8 (1-99%: 2.2-6.8; thrust
#               scales with k_w w_max^2).  Run 4 trained at 4.3, an estimate.  The 1024 g
#               is the motor listing's figure at an unstated voltage; replace it with a
#               thrust-stand reading at working voltage when there is one.
#   d_g         centre-of-mass window: the 0.75 m opening half-width less the
#               ~0.15-0.19 m airframe reach.  Train 0.65 is a little lenient, as the
#               paper's 0.8 is against its 0.75; eval 0.60 is the physical window.
#   t_g         pre/post planes at +-0.20 m, i.e. the airframe's reach, so a prop
#               ahead of or behind the centre is held to the same window.
HW_PROFILE = dict(gate_outer=GATE_OUTER, cam_offset=CAM_FORWARD, fov=CAM_FOV, twr=TWR_CENTRAL,
                  d_g=(0.65, 0.60), t_g=0.40)
HW_PREFIX = "hw_"

# Tracks laid out with our own gates (track.TEAM_TRACK: 1.2 m opening, 1.5 m
# outer) keep that frame under every hw stage rather than `gate_outer`, and their
# centre-of-mass window comes from their opening, with the same airframe reach and
# the same train leniency as `HW_PROFILE`: eval 0.60 - 0.15 = 0.45, train 0.50.
# It applies with or without an hw prefix -- Table III's 0.8 / 1.0 m would be
# wider than the opening itself.
OWN_GATE_D_G = {"team": (0.50, 0.45), "team4up": (0.50, 0.45),
                "team14up": (0.50, 0.45), "team44up": (0.50, 0.45)}   # team*up: track.py

# Run 6 fine-tunes the paper-drone policy (run 3, 17M) instead of training on
# `hw_` from scratch, which twice settled on diving through gate 3 too fast to
# pull out (docs/deviations.md).  The conditions are switched on a few at a time
# so the policy is never asked to relearn everything at once:
#   hw1_  camera forward, our FOV, and a 2.4 m frame -- halfway from the paper's
#         2.7 m to ours; run 3 scored 0% on the 2.1 m frame without training
#   hw2_  our 2.1 m frame
#   hw3_  our thrust-to-weight
#   hw_   our gate window and tunnel (the full profile above)
#
# Run 7 fine-tunes run 6 onto our real track (track.TEAM_TRACK), and run 6's
# policy scored 15% with our real gate on its own layout and 0% on our layout.
# So the gate comes first, on the layout it knows, then the layout:
#   hwg_  the full profile, but our real gate (1.2 m opening, 1.5 m outer) on any
#         layout, and a window between the two gates': train 0.60, eval 0.45 (the
#         real one).  `hwg_inverted_loop` then `hwg_team`, before `hw_team`'s 0.50.
#
# Run 7c fine-tunes run 7b's 8M agent (39.5% physical, 66.5% in simulation) for
# precision.  Its failures were the split-S exit (ground, 30%) and sim-clean
# passes the real gate rejects (27%, at G3 and G4), so:
#   hwp_  the full profile, but on our own gates (OWN_GATE_D_G) the train window
#         is the eval one, 0.45 -- no leniency -- and speed over track.V_CAP costs
#         track.W_SPEED_STRICT.  Scored as `hw_` (full_hw), so comparable to 7b.
#
# Run 7c fell from 7b's 37.5% to 25.5%: its gate precision improved, but twice as
# many flights ended on the ground, and the stricter penalty slowed it into
# dropping straight down the split-S.  Run 7d keeps only the window:
#   hwr_  `hwp_` with the speed penalty back at track.W_SPEED.
#
# Run 7d's 1M scored 33% (50.8% at our drone's TWR, 3.5-4.5): its losses were
# sinking to the floor after G3 (21%), G4's window (11%) and the mid-air start
# (8%).  The start is now the real one for every track with a track.LAUNCH, in
# training's evaluation column and in evaluation.  Run 7e adds:
#   hwf_  `hwr_` plus track.floor_penalty on a sink the drone could no longer stop
#         above track.FLOOR_BUFFER.
#
# Run 7e's 3M scored 48.5% one lap, 11.5% three; with the mask erosion that wiped our
# thin frames off (track.ERODE_PX, now fixed on the track for every stage) turned
# off, 65.5% and 36.5%.  What it still lost on three laps: the airframe clipping the
# real opening although its centre was inside d_g (64 of 200), and the floor between
# G3 and G4 (54).  Run 7f:
#   hwa_  `hwf_`, with the real gate plane scored and tested on the whole airframe
#         against the opening (track.swept_offset, as the physical evaluation),
#         track.altitude_penalty under 0.45 m, and twice the floor penalty
#         (track.W_FLOOR_STRONG).  Speed penalty unchanged.
# Run 7f's 3M scored 82.0% one lap, 42.0% three (4M: 70.5%, 38.5%): the floor was
# fixed, the airframe at the opening was not (G2 worst).  Run 7g:
#   hwm_  `hwa_` plus track.gate_margin_penalty: the airframe's worst point charged
#         beyond 0.45 m at the real plane.  Everything else unchanged.
# Run 7g's best snapshots matched 7f's 3M and the margin did not lower the airframe
# test's failures (docs/deviations.md).  Run 7h, from 7f's 3M:
#   hwl_  `hwa_` plus track.launch_tip_penalty: the lowest prop tip under 2 cm
#         before the airframe is clear of the floor.  No gate margin.
# Run 7h's 1.5M lost to 7f's 3M by 21 points over 3 laps (25.0 vs 46.2%, paired
# p < 0.001) and crashed on takeoff more, not less; its takeoffs leaned as 7f's.
# Run 7i, from 7f's 3M again:
#   hwi_  `hwa_` plus track.APPROACH: progress paid along each gate's approach
#         line and a reward for being on it where it starts (track.approach_reward).
# Run 7i's approach line was learned (G2 on it 30% -> 72%) and its crossings got no
# cleaner; every fine-tune from 7f's 3M has lost to it.  Before another reward, a
# diagnostic -- is the precision limited by what the policy can estimate from the
# mask and IMU, or by the airframe and the room?
#   hwo_   `hwa_` with the true state in the encoder's input (env.ORACLE_KEYS as
#          observation `true_state`).  Never deployable; training/oracle_ckpt.py adds
#          zero weights for it to 7f's 3M, so the fine-tune starts as 7f's policy.
#   hwoe_  what `hwo_` is scored on: `hw_` plus the same input (full_hw).
# `None` for d_g / t_g / twr means the paper's value.
HW_STAGES = {
    "hw1_": dict(HW_PROFILE, gate_outer=2.4, twr=None, d_g=None, t_g=None),
    "hw2_": dict(HW_PROFILE, twr=None, d_g=None, t_g=None),
    "hw3_": dict(HW_PROFILE, d_g=None, t_g=None),
    "hwg_": dict(HW_PROFILE, gate_inner=TEAM_INNER, gate_outer=TEAM_OUTER, d_g=(0.60, 0.45)),
    "hwp_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), w_speed=W_SPEED_STRICT),
    "hwr_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45)),
    "hwf_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), floor_penalty=True),
    "hwa_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), floor_penalty=True,
                 w_floor=W_FLOOR_STRONG, swept_gate=True, alt_margin=True),
    "hwm_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), floor_penalty=True,
                 w_floor=W_FLOOR_STRONG, swept_gate=True, alt_margin=True, gate_margin=True),
    "hwl_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), floor_penalty=True,
                 w_floor=W_FLOOR_STRONG, swept_gate=True, alt_margin=True, launch_tip=True),
    "hwi_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), floor_penalty=True,
                 w_floor=W_FLOOR_STRONG, swept_gate=True, alt_margin=True, approach=True),
    "hwo_": dict(HW_PROFILE, own_gate_d_g=(0.45, 0.45), floor_penalty=True,
                 w_floor=W_FLOOR_STRONG, swept_gate=True, alt_margin=True, oracle=True),
    "hwoe_": dict(HW_PROFILE, oracle=True),
    HW_PREFIX: HW_PROFILE,
}


def split_task(task: str):
    """`'hw2_big'` -> `(HW_STAGES['hw2_'], 'big')`; `'big'` -> `(None, 'big')`."""
    for prefix, profile in HW_STAGES.items():
        if task.startswith(prefix):
            return profile, task[len(prefix):]
    return None, task


def full_hw(task: str) -> str:
    """The track a run trained on `task` is scored on: any hw stage is scored on
    the full profile (`hw2_big` -> `hw_big`); a paper run keeps its own track.
    `hwg_` is kept: its gate is already the real one, and its eval window is the
    real 0.45 m, while `hw_inverted_loop` would put the 2.1 m gate back."""
    profile, base = split_task(task)
    if profile is None or task.startswith("hwg_"):
        return task
    if profile.get("oracle"):   # its encoder needs `true_state`; scored otherwise as `hw_`
        return "hwoe_" + base
    return HW_PREFIX + base


def keep_oracle(trained_on: str, track: str) -> str:
    """A run trained with the true state as an input (`hwo_`) cannot fly without it:
    `track` (already resolved by full_hw) gets it back, as `hwoe_<base>`."""
    trained, _ = split_task(trained_on)
    profile, base = split_task(track)
    if trained and trained.get("oracle") and not (profile and profile.get("oracle")):
        return "hwoe_" + base
    return track


def apply_dynamics(twr: float | None) -> None:
    """Set the process-wide nominal thrust-to-weight (None = the paper's).

    `NOMINAL` is read when the env is traced and when parameters are sampled, so
    this must run before the first reset in the process -- `SkyDreamer._build`
    does it, once per worker."""
    NOMINAL["k_w"] = PAPER_K_W if twr is None else PAPER_K_W * twr / NOMINAL_TWR


def footprint(prop_r: float = PROP_R, diagonal: float = DIAGONAL, ring: int = 12) -> np.ndarray:
    """(M, 3) body-frame points covering the airframe: each prop disc (centre plus a
    ring at its edge), the four arms, and the camera tip."""
    a = diagonal / 2 / np.sqrt(2)
    centres = np.array([[a, a], [a, -a], [-a, a], [-a, -a]])
    ang = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    disc = np.stack([np.cos(ang), np.sin(ang)], -1) * prop_r
    pts = [np.append(c, 0.0) for c in centres]
    pts += [np.append(c + d, 0.0) for c in centres for d in disc]
    # arms: centre to each motor
    pts += [np.append(c * f, 0.0) for c in centres for f in (0.25, 0.5, 0.75)]
    pts += [[0.0, 0.0, 0.0], [CAM_TIP, 0.0, 0.0]]
    return np.array(pts, float)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Body->world, [w, x, y, z]; the numpy twin of `dynamics.quat_to_matrix`."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.empty(q.shape[:-1] + (3, 3))
    r[..., 0, 0] = 1 - 2 * (y * y + z * z); r[..., 0, 1] = 2 * (x * y - w * z); r[..., 0, 2] = 2 * (x * z + w * y)
    r[..., 1, 0] = 2 * (x * y + w * z); r[..., 1, 1] = 1 - 2 * (x * x + z * z); r[..., 1, 2] = 2 * (y * z - w * x)
    r[..., 2, 0] = 2 * (x * z - w * y); r[..., 2, 1] = 2 * (y * z + w * x); r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def gate_axes(yaw: float) -> np.ndarray:
    """World->gate rotation, as `track.gate_rotation`: x normal, y right, z down."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def check_flight(pos, quat, gates, n_steps, dt, *, opening=GATE_INNER / 2,
                 virtual_half=1.0, window_s=0.15, near=1.4, points=None):
    """Score one flight against the real gates.

    pos (T,3), quat (T,4): per-step ground truth.  `gates` is a list of
    (centre(3), yaw, visible).  A real gate is passed if every footprint point
    that crosses its plane does so inside the square `opening` (half-width);
    a virtual gate only asks the drone's centre to cross within `virtual_half`.
    The centre's crossing is found first; the points are checked within
    +-`window_s` of it, so a prop that swings through earlier or later than the
    centre is still seen.  Centres crossing more than `near` m from the gate axis
    are another gate's business.

    Returns (ok, list of (step, gate, centre_off, worst_point_off, ok))."""
    pts = footprint() if points is None else points
    pos = np.asarray(pos)[:n_steps]
    quat = np.asarray(quat)[:n_steps]
    W = int(round(window_s / dt))
    events = []
    ok = True
    for gi, (centre, yaw, visible) in enumerate(gates):
        R = gate_axes(yaw)
        loc = (pos - centre) @ R.T            # (T,3) gate frame
        cross = np.nonzero((loc[:-1, 0] < 0) & (loc[1:, 0] >= 0))[0]
        for k in cross:
            f = -loc[k, 0] / (loc[k + 1, 0] - loc[k, 0])
            yz = loc[k, 1:] + f * (loc[k + 1, 1:] - loc[k, 1:])
            off = float(np.max(np.abs(yz)))
            if off > near:
                continue
            if not visible:
                good = off <= virtual_half
                events.append((int(k), gi, off, off, bool(good)))
                ok &= good
                continue
            lo, hi = max(0, k - W), min(len(pos), k + W + 2)
            Rb = quat_to_matrix(quat[lo:hi])                   # (w,3,3)
            world = pos[lo:hi, None, :] + np.einsum("wij,mj->wmi", Rb, pts)
            pl = (world - centre) @ R.T                          # (w,M,3)
            s0, s1 = pl[:-1, :, 0], pl[1:, :, 0]
            hit = (s0 * s1 < 0) | (s1 == 0)
            if not hit.any():
                events.append((int(k), gi, off, off, True))
                continue
            w_i, m_i = np.nonzero(hit)
            ff = -s0[w_i, m_i] / (s1[w_i, m_i] - s0[w_i, m_i])
            yzp = pl[w_i, m_i, 1:] + ff[:, None] * (pl[w_i + 1, m_i, 1:] - pl[w_i, m_i, 1:])
            worst = float(np.max(np.abs(yzp)))
            good = worst <= opening
            events.append((int(k), gi, off, worst, bool(good)))
            ok &= good
    return ok, events
