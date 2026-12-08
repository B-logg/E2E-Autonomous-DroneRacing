#!/usr/bin/env python3
"""Fly a checkpoint with Betaflight's mixer as it works with AIRMODE off (2026-12-08); evaluation only.

The training plant with air_gain 0 (stages g1, h1, h2, g1r, gs) gives exactly the static thrust map
of the throttle, and the identified roll/pitch acceleration at any throttle.  Both come from logs
flown with AIRMODE on.  With AIRMODE off, Betaflight's mixer (mixer.c, applyMixerAdjustment, BF 4.4)
adds the roll/pitch mix to the throttle without moving the throttle (below half throttle) and clips
every motor to [0, 1].  At low throttle the motors that should slow down cannot, so:
  - the airframe keeps thrust while the attitude loop works hard: the motors that speed up are not
    balanced by the others (from zero throttle ~0.4 g at the 2nd flight's median roll acceleration,
    114 rad/s^2, ~1 g at its p90, 227 rad/s^2);
  - when the mix is clipped, less of the asked torque is produced (the roll/pitch acceleration is
    scaled by achieved / asked torque).
The mix is computed as params.airmode_thrust does (same motor layout, inertias, linearized slope;
that model matched the 2nd flight's 1.62 g with AIRMODE on), only without the throttle shift.

This script replaces ctba.plant._substep in its own process, then runs scripts/evaluate.py with the
same options and `_noair` added to the tag.  Training code and running trainings are untouched.

    python scripts/diag_noair.py --logdir <snapshot> --stage g1r --laps 3 --episodes 300 --argmax --tag _n300
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("hc_evaluate", HERE / "scripts" / "evaluate.py")
hc_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc_eval)          # sets sys.path for dreamerv3 / ctba / skydreamer
sys.path.insert(0, str(HERE))

import jax.numpy as jnp  # noqa: E402

from ctba import params as P, plant  # noqa: E402
from skydreamer.dynamics import quat_mul, quat_to_matrix  # noqa: E402


def noair_mix(u, alpha, v, p: P.CtbaParams):
    """Betaflight's mixer without AIRMODE for roll/pitch acceleration `alpha` (rad/s^2, FRD) at
    throttle u: (collective specific thrust in m/s^2, achieved / asked torque for roll and pitch)."""
    px, py = jnp.asarray(P.MOTOR_PX), jnp.asarray(P.MOTOR_PY)
    tq = jnp.stack([p.j_roll * alpha[0], p.j_pitch * alpha[1]])                  # N m asked
    d_t = -py * tq[0] / (4.0 * P.MOTOR_Y ** 2) + px * tq[1] / (4.0 * P.MOTOR_X ** 2)  # N per motor
    uc = jnp.clip(u, 0.0, 1.0)
    ue, d = uc, jnp.zeros(4)
    for _ in range(3):      # the slope depends on the operating point the shift (above half) moves
        slope = P.MASS / 4.0 * P.thrust_slope(jnp.clip(ue, 0.0, 1.0), v, p.thrust_scale, p.thrust_top)
        d = d_t / jnp.maximum(slope, 1e-3)
        rng = d.max() - d.min()
        over = rng > 1.0
        d = jnp.where(over, d / jnp.maximum(rng, 1e-6), d)
        ue = jnp.where(~over & (uc > 0.5), jnp.clip(uc, -d.min(), 1.0 - d.max()), uc)
    c = jnp.clip(ue + d, 0.0, 1.0)
    a = P.thrust_static(c, v, p.thrust_scale, p.thrust_top)                     # m/s^2 per motor share
    f = P.MASS / 4.0 * a                                                         # N per motor
    got = jnp.stack([jnp.sum(-py * f), jnp.sum(px * f)])                         # N m produced
    asked = jnp.abs(tq) > 1e-7
    ratio = jnp.where(asked, jnp.clip(got / jnp.where(asked, tq, 1.0), 0.0, 1.0), 1.0)
    return jnp.mean(a), ratio


TRACED = [0]       # how often JAX traced the patched substep: 0 after a run = the patch was not used


def _substep_noair(s: plant.State, i, cmd, p: P.CtbaParams, d: plant.Disturbance) -> plant.State:
    """ctba.plant._substep with the AIRMODE-off mixer (module docstring); otherwise the same."""
    TRACED[0] += 1
    w, wd = s.omega_b, s.omega_d
    wn = 2 * jnp.pi * jnp.stack([p.fn_roll, p.fn_pitch])
    zeta = jnp.stack([p.zeta_roll, p.zeta_pitch])
    gain = jnp.stack([p.gain_p, p.gain_q, p.gain_r])
    ref = gain * cmd
    wdd = wn ** 2 * (ref[:2] - w[:2]) - 2 * zeta * wn * wd[:2]
    alpha = jnp.stack([p.alpha_p, p.alpha_q, p.alpha_r])
    wd_rp = wd[:2] + P.DT * wdd
    wd_y = (ref[2] - w[2]) / p.yaw_tau
    wd_ask = jnp.clip(jnp.concatenate([wd_rp, wd_y[None]]), -alpha, alpha) + d.eps_m

    t_back = (i + 1) * P.DT - p.thrust_delay
    idx = jnp.where(t_back >= 0.0, 2, jnp.where(t_back >= -P.CONTROL_DT, 1, 0))
    u = s.thr_hist[idx]
    v_bat = P.battery_voltage(p, s.a_t)
    a_tgt, ratio = noair_mix(u, wd_ask, v_bat, p)
    wd_new = wd_ask * jnp.concatenate([ratio, jnp.ones(1)])
    w_new = w + P.DT * wd_new
    tau = jnp.where(a_tgt > s.a_t, p.thrust_tau, p.thrust_tau_dn)
    a_t = s.a_t + P.DT / tau * (a_tgt - s.a_t)

    s_mid = s._replace(a_t=a_t)
    f_b = plant.body_specific_force(s_mid, p)
    R = quat_to_matrix(s.q)
    acc = R @ f_b + jnp.array([0.0, 0.0, P.GRAVITY]) + d.eps_a
    v_new = s.v + P.DT * acc
    p_new = s.p + P.DT * v_new
    dq = 0.5 * quat_mul(s.q, jnp.concatenate([jnp.zeros(1), w_new]))
    q_new = s.q + P.DT * dq
    q_new = q_new / jnp.linalg.norm(q_new)
    acc_f = s.acc_f + P.DT / P.ACC_FILTER_TAU * (f_b / P.GRAVITY - s.acc_f)
    return plant.State(p=p_new, v=v_new, q=q_new, omega_b=w_new, omega_d=wd_new, a_t=a_t,
                       acc_f=acc_f, thr_hist=s.thr_hist, q_est=s.q_est)


def main() -> int:
    plant._substep = _substep_noair
    argv = sys.argv[1:]
    if "--tag" in argv:
        i = argv.index("--tag")
        argv[i + 1] = "_noair" + argv[i + 1]
    else:
        argv += ["--tag", "_noair"]
    sys.argv = [sys.argv[0]] + argv
    print("plant: Betaflight mixer with AIRMODE off (scripts/diag_noair.py)", flush=True)
    rc = hc_eval.main()
    if TRACED[0] == 0:
        print("ERROR: the patched substep was never traced; these results are the training plant's", flush=True)
        return 1
    print(f"patched substep traced {TRACED[0]} time(s)", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
