"""CTBA plant parameters (collective thrust + roll/pitch angle + yaw rate, flown
through Betaflight's ANGLE mode): nominal values identified from our manual-flight logs,
and the per-episode randomization around them.

Every nominal value cites where it came from.  `[LOG]` = identified from the
2026-11-15 Blackbox logs (ctba_hierarchical_control/system_identification, drone_geometry/flight_sysid.md);
`[EST]` = an estimate the logs could not pin down; `[SD]` = SkyDreamer's value,
kept because nothing better exists yet.

Units: SI, except thrust-map inputs (throttle 0..1, volts).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

GRAVITY = 9.81

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
CONTROL_FREQ = 100.0          # policy rate, Hz.  Betaflight: attitude estimate 100 Hz, PID 4 kHz.
SUBSTEPS = 10                 # plant integrated at 1 kHz
CONTROL_DT = 1.0 / CONTROL_FREQ
DT = CONTROL_DT / SUBSTEPS

# ---------------------------------------------------------------------------
# Action scaling: the policy's [-1, 1]^4 -> (throttle, roll, pitch, yaw rate).
# Roll/pitch are Betaflight ANGLE-mode stick deflections: target angle =
# ANGLE_LIMIT * deflection, exactly as in the manual flights.  Yaw stays a rate;
# Betaflight's yaw rate curve must be LINEAR with this full-stick value (README).
# ---------------------------------------------------------------------------
ANGLE_LIMIT = 55.0 * 3.141592653589793 / 180.0   # [LOG] fitted 55.0-55.8 deg; the FC's angle_limit MUST be 55
YAW_RATE_MAX = 4.0            # rad/s at full yaw stick (229 deg/s)

# ANGLE-mode level loop [LOG] (pid.c pidLevel): rate setpoint = LEVEL_GAIN * (target - FC attitude),
# per Euler axis.  Fitted 4.81-4.95 1/s on LOG3-7 (R2 0.98-0.998); levelPID P = 50 -> 5.0.
LEVEL_GAIN = 4.9

# FC attitude estimate [LOG] (imu.c, Mahony): 100 Hz, gyro + accelerometer averaged over the
# period, accelerometer used only while 0.9 g < |acc| < 1.1 g, proportional gain dcm_kp.
# Reproduced on LOG3-7: kp 0.20-0.25 best; FC CLI imu_dcm_kp = 2500 -> 0.25 (2026-11-16).  Without the 0.9-1.1 g band the
# level-loop fit drops from R2 0.99 to 0.78-0.92, so the band is real.
EST_KP = 0.25
EST_ACC_BAND = (0.9, 1.1)

# ---------------------------------------------------------------------------
# Thrust map [LOG]: specific thrust (m/s^2) along -body z vs collective throttle u
#   a = g * scale * (K1 w + K2 w^2),  w = u * V / V_REF
# fitted on 9 punch / throttle-chop events plus 5155 hover samples (BETA = 1 fixed).
# ---------------------------------------------------------------------------
K1, K2, V_REF = 2.009, 3.951, 22.2
THRUST_TAU = 0.017            # [LOG] 22.6 ms fitted, less the FC's 25 Hz acc filter (6.4 ms)
THRUST_DELAY = 0.010          # [LOG] fitted pure delay; tau + delay = 33 ms is the robust part
CLIMB_LOSS = 0.084 * GRAVITY  # [LOG] 0.084 g per m/s climbed: inflow + body drag, 1/s
ACC_FILTER_TAU = 1.0 / (2 * 3.141592653589793 * 25.0)   # FC acc_lpf_hz = 25 Hz

# Battery [LOG]: open-circuit voltage over the flights 25.1 -> 22.2 V; internal
# resistance 18-35 mOhm; hover current ~10 A; current ~ thrust^1.5 (momentum theory).
V_OC = 23.4
R_INT = 0.025
I_HOVER = 10.0

# ---------------------------------------------------------------------------
# Closed rate loop [LOG]: Betaflight PID setpoint -> filtered gyro, 1-10 Hz,
# coherence-weighted.  Roll and pitch are second order; yaw first order.
# Identified in ANGLE mode, i.e. the mode we deploy in (feedforward included as flown).
# ---------------------------------------------------------------------------
RATE_FN = (18.3, 11.0)        # Hz, roll, pitch
RATE_ZETA = (0.49, 0.51)
YAW_TAU = 0.0216              # s
RATE_GAIN = (1.0, 1.0, 1.0)   # fitted 1.03 / 1.11 / 1.07 in angle mode; 1.0 nominal, randomized
# [EST] angular-acceleration limits (the logs only reached 47 / 44 / 33 rad/s^2):
# hover-thrust headroom x arm / inertia estimated from the CAD layout.
ALPHA_MAX = (420.0, 220.0, 30.0)

# ---------------------------------------------------------------------------
# Drag [SD]: not identifiable without velocity; SkyDreamer's body drag, scaled
# to specific force.  Linear term ~ rotor drag at hover, quadratic ~ body.
# ---------------------------------------------------------------------------
DRAG_LIN = (0.35, 0.45)       # 1/s, body x, y
DRAG_QUAD = (4.1e-3, 1.51e-2)  # 1/m

# ---------------------------------------------------------------------------
# Sensors [LOG]
# ---------------------------------------------------------------------------
DEG = 3.141592653589793 / 180.0
GYRO_QUANT = 1.0 * DEG        # MSP_RAW_IMU reports integer deg/s
ACC_QUANT = 1.0 / 512.0       # MSP_RAW_IMU acc: 512 LSB/g
GYRO_SIGMA = (1.0 * DEG, 4.0 * DEG)   # measured 1.5-2.5 deg/s above 15 Hz in flight
ACC_SIGMA = (0.02, 0.10)              # g; measured 0.03-0.08
ACC_BIAS = 0.02                       # g, per axis
ATT_QUANT = 0.1 * DEG         # MSP_ATTITUDE reports decidegrees
GYRO_BIAS_EST = 0.5 * DEG     # residual gyro bias in the FC estimate, per axis [LOG9 raw: -0.19/+0.01/+0.39 deg/s]
MOUNT_TILT = 1.5 * DEG        # IMU vs airframe, roll/pitch [LOG9 at rest: -0.9 / +0.5 deg incl. the floor]
EST_INIT_ERR = 2.0 * DEG      # mid-air starts: FC estimate off by up to this per axis

# ---------------------------------------------------------------------------
# Betaflight AIRMODE [LOG] (2026-12-02, real_flight_tests/second_flight_20261202/thrust_identification): the manual-flight header has
# `features` bit 22 (AIRMODE) set.  BF's mixer (mixer.c) then shifts the throttle so
# that the roll/pitch torque demand never pushes a motor below 0 (or above 1):
#     throttle_eff = clip(throttle, -min(mix_i), 1 - max(mix_i)),  mix range > 1 -> mix / range, 0.5.
# A policy that cuts the throttle while it asks for large roll/pitch accelerations
# therefore keeps a lot of thrust.  2nd real flight (b16M, 0.8 s): throttle mean 0.24,
# specific force 1.62 g; the plain thrust map gives 1.18 g (rms 0.95 g); the mixer on the
# measured angular acceleration with the CAD motor layout and Jxx 4e-3 / Jyy 6.5e-3 kg m^2
# gives 1.57-1.64 g (rms 0.33 g with a 50-80 ms motor lag).  The inertias are fitted on
# that one flight, so training randomizes them widely (RANGES) and scales the whole
# effect with `air_gain` (stages ramp it in, ctba.tasks).  Yaw torque (rotor drag) is not
# modelled: its coefficient was never identified and the yaw demand is small.
MASS = 0.95                                   # kg [MEAS] hardware_spec.md
MOTOR_X, MOTOR_Y = 0.0783, 0.09875            # m, half the CAD motor spacing (15.66 x 19.75 cm)
# Betaflight quad-X order: 0 rear-right, 1 front-right, 2 rear-left, 3 front-left (FRD body).
MOTOR_PX = (-MOTOR_X, MOTOR_X, -MOTOR_X, MOTOR_X)
MOTOR_PY = (MOTOR_Y, MOTOR_Y, -MOTOR_Y, -MOTOR_Y)
J_FIT = (4.0e-3, 6.5e-3)                      # kg m^2, roll / pitch, flight-2 fit
# Top-end thrust [LOG] (1st real flight, sticks latched at throttle 0.923, 23.4-24.1 V):
# measured 4.3-4.55 g while the map gives 5.7 g static (~4.85 g after climb loss) ->
# ~0.85x at full throttle.  `thrust_top` scales the map by (1 + (top - 1) u^2): the top
# end moves, the hover region (u ~ 0.3, identified to +-0.01 throttle) barely does.

# Delays, in control steps (10 ms)
# Measured on the Orin Nano 2026-11-17 (onboard_latency_benchmark, 15 W, clocks locked):
#   policy FP16 with GateNet running 0.8 ms median / 3.4 ms p99; MSP read+write 1.8 / 2.3 ms
#   -> the Jetson side finishes inside one step; the rest is Betaflight's RC handling.
ACTION_DELAY = (1, 2)          # Jetson -> MSP -> Betaflight RC path [MEAS Jetson side, FC side EST]
#   camera, LED test (100 trials each, 0 misses): exposure midpoint at the image centre ->
#     frame in the program 42 ms (4 ms exposure) / 47 ms (auto); includes ISP resize to 320x240
#   + undistort ~0.5 + GateNet f4 240x320 3.2 ms (p99 6.8) + wait for the next policy step 0-10
#   = 46-65 ms, i.e. 5-6 steps; +-1 step margin.  (SkyDreamer: 33 ms.)
IMAGE_DELAY = (4, 7)           # scene instant -> mask the policy uses [MEAS]

# Camera (field, tilt, frame rate): ctba.camera.  A new mask arrives at the camera / GateNet
# frame rate, not every 10 ms control step; between frames the policy sees the last one again.
# Real-flight fine-tune (2026-12-02): on the 2nd real flight's data the world model decoded both
# delays at the top of these ranges (+1.01 action, +0.97 image), and the 12/01 bench saw ~20 ms
# (2 steps) from the Jetson to the FC's RC readback before the FC acts on it.  The fine-tune
# stages (ctba.tasks f*) widen both by one step; the curriculum's stages keep the ranges above.
ACTION_DELAY_FT = (1, 3)
IMAGE_DELAY_FT = (4, 8)
# buffer sizes cover every stage; the delay is counted from the newest entry, so a longer
# buffer changes nothing for a stage whose delays stay inside the old ranges
ACTION_DELAY_MAX = max(ACTION_DELAY[1], ACTION_DELAY_FT[1])
IMAGE_DELAY_MAX = max(IMAGE_DELAY[1], IMAGE_DELAY_FT[1])


class CtbaParams(NamedTuple):
    """One airframe + battery + sensor + FC-estimator draw.  Scalars (or batches of scalars)."""
    thrust_scale: jax.Array
    thrust_tau: jax.Array
    thrust_delay: jax.Array
    climb_loss: jax.Array
    v_oc: jax.Array
    r_int: jax.Array
    i_hover: jax.Array
    fn_roll: jax.Array
    fn_pitch: jax.Array
    zeta_roll: jax.Array
    zeta_pitch: jax.Array
    yaw_tau: jax.Array
    gain_p: jax.Array
    gain_q: jax.Array
    gain_r: jax.Array
    alpha_p: jax.Array
    alpha_q: jax.Array
    alpha_r: jax.Array
    drag_x: jax.Array
    drag_y: jax.Array
    drag_x2: jax.Array
    drag_y2: jax.Array
    gyro_sigma: jax.Array
    acc_sigma: jax.Array
    level_gain: jax.Array
    est_kp: jax.Array
    gbias_x: jax.Array      # rad/s, gyro bias seen by the FC estimator
    gbias_y: jax.Array
    mount_roll: jax.Array   # rad, IMU frame vs airframe
    mount_pitch: jax.Array
    # --- appended 2026-12-02 (fine-tune on the real-flight thrust model); appended so
    # the first 30 columns of the `info_dyn` decoder target keep their order.
    thrust_tau_dn: jax.Array  # s, thrust time constant while it falls (`thrust_tau`: while it rises)
    thrust_top: jax.Array     # top-end thrust factor at full throttle
    j_roll: jax.Array         # kg m^2, for the airmode mixer
    j_pitch: jax.Array
    air_gain: jax.Array       # 0 = no airmode effect (the old model), 1 = the full mixer


NOMINAL = dict(
    thrust_scale=1.0, thrust_tau=THRUST_TAU, thrust_delay=THRUST_DELAY, climb_loss=CLIMB_LOSS,
    v_oc=V_OC, r_int=R_INT, i_hover=I_HOVER,
    fn_roll=RATE_FN[0], fn_pitch=RATE_FN[1], zeta_roll=RATE_ZETA[0], zeta_pitch=RATE_ZETA[1],
    yaw_tau=YAW_TAU, gain_p=RATE_GAIN[0], gain_q=RATE_GAIN[1], gain_r=RATE_GAIN[2],
    alpha_p=ALPHA_MAX[0], alpha_q=ALPHA_MAX[1], alpha_r=ALPHA_MAX[2],
    drag_x=DRAG_LIN[0], drag_y=DRAG_LIN[1], drag_x2=DRAG_QUAD[0], drag_y2=DRAG_QUAD[1],
    gyro_sigma=2.0 * DEG, acc_sigma=0.05,
    level_gain=LEVEL_GAIN, est_kp=EST_KP, gbias_x=0.0, gbias_y=0.0, mount_roll=0.0, mount_pitch=0.0,
    thrust_tau_dn=THRUST_TAU, thrust_top=1.0, j_roll=J_FIT[0], j_pitch=J_FIT[1], air_gain=1.0,
)

# (lo, hi) absolute ranges for training.  Evaluation uses the same ranges: the
# real values are uncertain by about this much, so there is no narrower "truth".
RANGES = dict(
    # 2026-12-02: the top-end uncertainty (beta ambiguity, 1st flight) now lives in thrust_top;
    # thrust_scale keeps mass +- and the hover fit (+-0.01 throttle ~ +-5% thrust).  Was (0.8, 1.2).
    thrust_scale=(0.9, 1.1),
    # 2026-12-02: 17-100 ms each way (manual logs 17-23 ms, 2nd flight 50-80 ms).  Was (0.012, 0.030).
    thrust_tau=(0.017, 0.100),
    thrust_delay=(0.005, 0.015),
    climb_loss=(0.5 * CLIMB_LOSS, 1.5 * CLIMB_LOSS),
    v_oc=(21.6, 25.2),                   # 3.6-4.2 V/cell
    r_int=(0.018, 0.040),
    i_hover=(9.0, 11.0),
    fn_roll=(0.8 * RATE_FN[0], 1.25 * RATE_FN[0]),  # same mode as identified: fit spread only
    fn_pitch=(0.8 * RATE_FN[1], 1.25 * RATE_FN[1]),
    zeta_roll=(0.35, 0.8),
    zeta_pitch=(0.35, 0.8),
    yaw_tau=(0.6 * YAW_TAU, 1.6 * YAW_TAU),
    gain_p=(0.9, 1.15), gain_q=(0.9, 1.15), gain_r=(0.9, 1.15),
    alpha_p=(0.6 * ALPHA_MAX[0], 1.5 * ALPHA_MAX[0]),
    alpha_q=(0.6 * ALPHA_MAX[1], 1.5 * ALPHA_MAX[1]),
    alpha_r=(0.6 * ALPHA_MAX[2], 1.5 * ALPHA_MAX[2]),
    drag_x=(0.5 * DRAG_LIN[0], 1.5 * DRAG_LIN[0]),
    drag_y=(0.5 * DRAG_LIN[1], 1.5 * DRAG_LIN[1]),
    drag_x2=(0.5 * DRAG_QUAD[0], 1.5 * DRAG_QUAD[0]),
    drag_y2=(0.5 * DRAG_QUAD[1], 1.5 * DRAG_QUAD[1]),
    gyro_sigma=GYRO_SIGMA,
    acc_sigma=ACC_SIGMA,
    level_gain=(4.6, 5.2),               # fitted 4.81-4.95
    est_kp=(0.22, 0.28),                 # read from the FC (0.25); +-10% for filter-model mismatch
    gbias_x=(-GYRO_BIAS_EST, GYRO_BIAS_EST),
    gbias_y=(-GYRO_BIAS_EST, GYRO_BIAS_EST),
    mount_roll=(-MOUNT_TILT, MOUNT_TILT),
    mount_pitch=(-MOUNT_TILT, MOUNT_TILT),
    thrust_tau_dn=(0.017, 0.100),
    thrust_top=(0.7, 1.1),
    j_roll=(2.0e-3, 5.0e-3),
    j_pitch=(3.5e-3, 8.0e-3),
    air_gain=(0.0, 1.0),
)
PARAM_NAMES = tuple(CtbaParams._fields)
N_ORIGINAL = 30      # fields before 2026-12-02 (info_dyn columns 0-29)
# Decoder columns added or whose range changed on 2026-12-02: a checkpoint trained before
# that has no valid weights for them (training/finetune_real.py re-initializes them).
CHANGED_COLUMNS = ("thrust_scale", "thrust_tau", "thrust_tau_dn", "thrust_top", "j_roll", "j_pitch", "air_gain")

# Sampling profiles: per-stage overrides of RANGES (ctba.tasks).  The decoder target
# (`as_vector`) always normalizes over RANGES, so a parameter means the same in every stage.
#   legacy  the plant the curriculum (c1-c4, ce) was trained on: no airmode, one symmetric
#           12-30 ms thrust lag, no top-end loss, thrust_scale 0.8-1.2.
#   ft_a    fine-tune stage A: airmode at up to half strength, motor lag 17-40 ms.
#   full    fine-tune stages B/C and the test `fe`: every range in RANGES, airmode full.
#   stress  the 2nd real flight's conditions at their worst: airmode full at the top inertias,
#           100 ms lag both ways.
PROFILES = {
    "legacy": dict(thrust_scale=(0.8, 1.2), thrust_tau=(0.012, 0.030), thrust_top=(1.0, 1.0),
                   air_gain=(0.0, 0.0), _tie=("thrust_tau_dn", "thrust_tau")),
    "ft_a": dict(thrust_tau=(0.017, 0.040), thrust_tau_dn=(0.017, 0.040), thrust_top=(0.85, 1.1),
                 air_gain=(0.0, 0.5)),
    "full": dict(air_gain=(1.0, 1.0)),
    # 2026-12-04 ramp (training/finetune_ramp.py): f2 changed everything at once and the policy
    # fell from 63% to 11% on f1; the ramp moves the plant from ft_a to full in two steps
    "ramp1": dict(thrust_tau=(0.017, 0.060), thrust_tau_dn=(0.017, 0.060), thrust_top=(0.80, 1.1),
                  air_gain=(0.25, 0.75)),
    "ramp2": dict(thrust_tau=(0.017, 0.080), thrust_tau_dn=(0.017, 0.080), thrust_top=(0.75, 1.1),
                  air_gain=(0.5, 1.0)),
    "stress": dict(air_gain=(1.0, 1.0), j_roll=(5.0e-3, 5.0e-3), j_pitch=(8.0e-3, 8.0e-3),
                   thrust_tau=(0.100, 0.100), thrust_tau_dn=(0.100, 0.100)),
    # 2026-12-05: Betaflight AIRMODE switched off on the FC (`feature -AIRMODE`) -> the plain
    # thrust map (air_gain 0); every other range as "full".  The 2M fine-tune agent flew fe 25%
    # with airmode and 52% without (evaluation/diag_fe.py, 100 flights).
    "airoff": dict(air_gain=(0.0, 0.0)),
}
PROFILES["stress_airoff"] = dict(PROFILES["stress"], air_gain=(0.0, 0.0))


def nominal(batch: int | None = None) -> CtbaParams:
    mk = (lambda v: jnp.full((batch,), v, jnp.float32)) if batch else (lambda v: jnp.asarray(v, jnp.float32))
    return CtbaParams(**{k: mk(NOMINAL[k]) for k in PARAM_NAMES})


def profile_ranges(profile: str = "legacy") -> dict:
    prof = PROFILES[profile]
    return {n: prof.get(n, RANGES[n]) for n in PARAM_NAMES}


def sample(key: jax.Array, profile: str = "legacy") -> CtbaParams:
    """One parameter draw from a sampling profile (default: the curriculum's plant)."""
    rng = profile_ranges(profile)
    # the original 30 keep the original key split, so the curriculum's stages draw exactly
    # what they drew before 2026-12-02; the appended ones come from a folded key
    old, new = PARAM_NAMES[:N_ORIGINAL], PARAM_NAMES[N_ORIGINAL:]
    ks = list(jax.random.split(key, N_ORIGINAL)) + list(jax.random.split(jax.random.fold_in(key, 7), len(new)))
    vals = {n: jax.random.uniform(k, minval=rng[n][0], maxval=rng[n][1]) for k, n in zip(ks, old + new)}
    tie = PROFILES[profile].get("_tie")
    if tie:
        vals[tie[0]] = vals[tie[1]]
    return CtbaParams(**vals)


def as_vector(p: CtbaParams) -> jax.Array:
    """Decoder target: every parameter mapped to [-1, 1] over its range."""
    cols = []
    for n in PARAM_NAMES:
        lo, hi = RANGES[n]
        cols.append(2.0 * (getattr(p, n) - lo) / (hi - lo) - 1.0)
    return jnp.stack(cols, -1)


def thrust_static(u, v, scale, top=1.0):
    """Static specific thrust (m/s^2) at throttle u and battery voltage v (all motors equal)."""
    w = u * v / V_REF
    return GRAVITY * scale * (K1 * w + K2 * w * w) * (1.0 + (top - 1.0) * u * u)


def thrust_slope(u, v, scale, top=1.0):
    """d thrust_static / du (m/s^2 per unit throttle)."""
    r = v / V_REF
    w = u * r
    base = K1 * w + K2 * w * w
    dbase = K1 * r + 2.0 * K2 * r * w
    c = top - 1.0
    return GRAVITY * scale * (dbase * (1.0 + c * u * u) + base * 2.0 * c * u)


def throttle_for(a, v, scale, top=1.0):
    """Inverse of `thrust_static`: throttle giving specific thrust `a` at voltage v."""
    c = jnp.maximum(a, 0.0) / (GRAVITY * scale)
    w = (-K1 + jnp.sqrt(K1 * K1 + 4.0 * K2 * c)) / (2.0 * K2)
    u = jnp.clip(w * V_REF / jnp.maximum(v, 1.0), 0.0, 1.0)
    for _ in range(4):      # Newton on the top-end factor (exact already when top == 1)
        f = thrust_static(u, v, scale, top) - jnp.maximum(a, 0.0)
        u = jnp.clip(u - f / jnp.maximum(thrust_slope(u, v, scale, top), 1e-3), 0.0, 1.0)
    return u


def hover_throttle(p: CtbaParams):
    """Throttle that holds 1 g for this draw (at the voltage it sags to at hover)."""
    return throttle_for(GRAVITY, battery_voltage(p, GRAVITY), p.thrust_scale, p.thrust_top)


def airmode_thrust(u, alpha, v, p: CtbaParams):
    """Collective specific thrust (m/s^2) when Betaflight's airmode mixer adds the roll/pitch
    torque that produces body angular acceleration `alpha` (rad/s^2, FRD) to throttle `u`.
    air_gain 0 gives exactly thrust_static(u)."""
    px, py = jnp.asarray(MOTOR_PX), jnp.asarray(MOTOR_PY)
    # per-motor thrust change (N) for the roll / pitch torques: roll + needs the left (y < 0)
    # motors up, pitch + (nose up) the front (x > 0) motors up
    d_t = p.air_gain * (-py * p.j_roll * alpha[0] / (4.0 * MOTOR_Y ** 2)
                        + px * p.j_pitch * alpha[1] / (4.0 * MOTOR_X ** 2))
    ue = u
    for _ in range(3):      # the mix depends on the operating point the shift moves
        slope = MASS / 4.0 * thrust_slope(jnp.clip(ue, 0.0, 1.0), v, p.thrust_scale, p.thrust_top)
        d = d_t / jnp.maximum(slope, 1e-3)
        rng = d.max() - d.min()
        over = rng > 1.0
        d = jnp.where(over, d / jnp.maximum(rng, 1e-6), d)
        ue = jnp.where(over, 0.5, jnp.clip(u, -d.min(), 1.0 - d.max()))
    c = jnp.clip(ue + d, 0.0, 1.0)
    return jnp.mean(thrust_static(c, v, p.thrust_scale, p.thrust_top))


def noair_thrust(u, alpha, v, p: CtbaParams):
    """Betaflight's mixer with AIRMODE off (2026-12-08) for roll/pitch acceleration `alpha`
    (rad/s^2, FRD) at throttle u: (collective specific thrust in m/s^2, achieved / asked torque for
    roll and pitch).  mixer.c (BF 4.4, applyMixerAdjustment) adds the mix to the throttle without
    moving it below half throttle and clips each motor to [0, 1]; at low throttle the motors that
    should slow down cannot, so the airframe keeps thrust and part of the torque is lost.  The mix
    is the one `airmode_thrust` uses (motor layout, inertias, linearized slope) at full strength,
    whatever air_gain says; where nothing clips the two agree.  evaluation/diag_noair.py measured what
    the plain map (air_gain 0) hides: the delay run's 1.7M agent 67.7% -> 55.3% on g1r (300 flights)."""
    px, py = jnp.asarray(MOTOR_PX), jnp.asarray(MOTOR_PY)
    tq = jnp.stack([p.j_roll * alpha[0], p.j_pitch * alpha[1]])                  # N m asked
    d_t = -py * tq[0] / (4.0 * MOTOR_Y ** 2) + px * tq[1] / (4.0 * MOTOR_X ** 2)  # N per motor
    uc = jnp.clip(u, 0.0, 1.0)
    ue, d = uc, jnp.zeros(4)
    for _ in range(3):      # the slope depends on the operating point the shift (above half) moves
        slope = MASS / 4.0 * thrust_slope(jnp.clip(ue, 0.0, 1.0), v, p.thrust_scale, p.thrust_top)
        d = d_t / jnp.maximum(slope, 1e-3)
        rng = d.max() - d.min()
        over = rng > 1.0
        d = jnp.where(over, d / jnp.maximum(rng, 1e-6), d)
        ue = jnp.where(~over & (uc > 0.5), jnp.clip(uc, -d.min(), 1.0 - d.max()), uc)
    c = jnp.clip(ue + d, 0.0, 1.0)
    a = thrust_static(c, v, p.thrust_scale, p.thrust_top)                       # m/s^2 per motor share
    f = MASS / 4.0 * a                                                           # N per motor
    got = jnp.stack([jnp.sum(-py * f), jnp.sum(px * f)])                         # N m produced
    asked = jnp.abs(tq) > 1e-7
    ratio = jnp.where(asked, jnp.clip(got / jnp.where(asked, tq, 1.0), 0.0, 1.0), 1.0)
    return jnp.mean(a), ratio


def battery_voltage(p: CtbaParams, a_thrust):
    """Loaded voltage: open circuit less the IR drop at the current thrust."""
    i = p.i_hover * jnp.power(jnp.maximum(a_thrust, 0.0) / GRAVITY, 1.5)
    return p.v_oc - p.r_int * i
