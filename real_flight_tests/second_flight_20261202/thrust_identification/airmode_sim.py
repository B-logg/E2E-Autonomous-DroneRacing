"""Plug the flight-2-identified airmode thrust model into the CTBA plant (monkeypatch, repo untouched)
and replay: D = logged actions open loop, C = b16M closed loop, 12 seeds, from the fitted take-off pose."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, pickle, numpy as np
sys.argv = ["x"]
exec(open(f"{ROOT}/real_flight_tests/second_flight_20261202/sim_compare.py").read().split("# ----------------------------------------------------------------- B:")[0].replace('print(f"[A]', '_=(f"[A]'))
from ctba import plant as PL
from ctba.plant import State
MASS, GR = 0.95, P.GRAVITY
XA, YA = 0.0783, 0.09875
MX = jnp.array([-XA, XA, -XA, XA]); MY = jnp.array([YA, YA, -YA, -YA])
CFG = dict(on=True, Jxx=4e-3, Jyy=6.5e-3)

def airmode_target(u, alpha, v_bat, scale):
    s = v_bat / P.V_REF
    ue = u
    for _ in range(3):
        w0 = jnp.clip(ue * s, 0.0, None)
        sl = MASS * GR / 4 * (P.K1 + 2 * P.K2 * w0) * s
        dT = -MY * CFG["Jxx"] * alpha[0] / (4 * YA * YA) + MX * CFG["Jyy"] * alpha[1] / (4 * XA * XA)
        d = dT / jnp.maximum(sl, 1e-3)
        rng = d.max() - d.min()
        d = jnp.where(rng > 1.0, d / jnp.maximum(rng, 1e-6), d)
        ue = jnp.where(rng > 1.0, 0.5, jnp.clip(u, -d.min(), 1.0 - d.max()))
    c = jnp.clip(ue + d, 0.0, 1.0); w = c * s
    return GR * scale * jnp.mean(P.K1 * w + P.K2 * w * w)

def _substep(s, i, cmd, p, d):
    t_back = (i + 1) * P.DT - p.thrust_delay
    idx = jnp.where(t_back >= 0.0, 2, jnp.where(t_back >= -P.CONTROL_DT, 1, 0))
    u = s.thr_hist[idx]
    v_bat = P.battery_voltage(p, s.a_t)
    w, wd = s.omega_b, s.omega_d
    wn = 2 * jnp.pi * jnp.stack([p.fn_roll, p.fn_pitch]); zeta = jnp.stack([p.zeta_roll, p.zeta_pitch])
    gain = jnp.stack([p.gain_p, p.gain_q, p.gain_r]); ref = gain * cmd
    wdd = wn ** 2 * (ref[:2] - w[:2]) - 2 * zeta * wn * wd[:2]
    alpha = jnp.stack([p.alpha_p, p.alpha_q, p.alpha_r])
    wd_rp = wd[:2] + P.DT * wdd; wd_y = (ref[2] - w[2]) / p.yaw_tau
    wd_new = jnp.clip(jnp.concatenate([wd_rp, wd_y[None]]), -alpha, alpha) + d.eps_m
    w_new = w + P.DT * wd_new
    a_tgt = airmode_target(u, wd_new, v_bat, p.thrust_scale) if CFG["on"] else P.thrust_static(u, v_bat, p.thrust_scale)
    a_t = s.a_t + P.DT / p.thrust_tau * (a_tgt - s.a_t)
    s_mid = s._replace(a_t=a_t); f_b = PL.body_specific_force(s_mid, p)
    R = quat_to_matrix(s.q); acc = R @ f_b + jnp.array([0.0, 0.0, P.GRAVITY]) + d.eps_a
    v_new = s.v + P.DT * acc; p_new = s.p + P.DT * v_new
    dq = 0.5 * PL.quat_mul(s.q, jnp.concatenate([jnp.zeros(1), w_new])); q_new = s.q + P.DT * dq; q_new = q_new / jnp.linalg.norm(q_new)
    acc_f = s.acc_f + P.DT / P.ACC_FILTER_TAU * (f_b / P.GRAVITY - s.acc_f)
    return State(p=p_new, v=v_new, q=q_new, omega_b=w_new, omega_d=wd_new, a_t=a_t, acc_f=acc_f, thr_hist=s.thr_hist, q_est=s.q_est)
PL._substep = _substep

def make_step():
    return jax.jit(lambda s, a: E.step(s, a, ccfg))

CAUSE = {0: "flying", 1: "GATE", 2: "floor", 3: "diverged", 4: "wall/ceil"}
def openloop(prm, step):
    st, o = start_state(jax.random.PRNGKey(0), prm); alt = []; az = []
    for k in range(len(A_real)):
        st, o, r, term, trunc = step(st, jnp.asarray(A_real[k, 1:5], jnp.float32))
        alt.append(-float(st.s.p[2])); az.append(-float(st.s.acc_f[2]))
        if bool(term): return alt, az, CAUSE[int(st.term_cause)], k
    return alt, az, "flying", len(A_real)

def fly(seed, prm, step, steps=150):
    pol = FullPolicy(BUNDLE, seed=seed); st, o = start_state(jax.random.PRNGKey(0), prm); acts = []
    for t in range(steps):
        o = jax.device_get(o); a, _ = pol.step(unpack(o), vec_of(o["acc"], o["att"], o["flight_plan"], o["rates"]), t == 0)
        acts.append(a[0].copy())
        st, o, r, term, trunc = step(st, jnp.asarray(a[0], jnp.float32))
        if bool(term): return CAUSE[int(st.term_cause)], t * 0.01, -float(st.s.p[2]), int(E.gates_passed(st)), np.array(acts)
    return "flying", steps * 0.01, -float(st.s.p[2]), int(E.gates_passed(st)), np.array(acts)

out = {}
real_az = np.interp(A_real[:, 0], I[:, 0], I[:, 7]) / G
for lab, on, tau in [("nominal", False, 0.017), ("airmode tau17", True, 0.017), ("airmode tau60", True, 0.06)]:
    CFG["on"] = on; step = make_step(); prm = params_nom._replace(thrust_tau=jnp.asarray(tau, jnp.float32))
    alt, az, end, k = openloop(prm, step)
    sl = slice(15, k)
    print(f"[D open loop] {lab:14s}: alt@0.72s {alt[min(71,len(alt)-1)]:.2f} m, alt@0.82s {alt[min(81,len(alt)-1)]:.2f} m, mean az {np.mean(az[15:k]):.2f} g (real {real_az[15:k].mean():.2f}), end {end} @ step {k}")
    res = [fly(sd, prm, step) for sd in range(12)]
    ends = [r[0] for r in res]
    da = np.mean([np.abs(np.diff(r[4], axis=0)).mean(0) for r in res], 0)
    print(f"[C closed loop] {lab:14s}: " + ", ".join(f"{c} {ends.count(c)}" for c in sorted(set(ends))) +
          f" | G1 crashes t={[round(r[1],2) for r in res if r[0]=='GATE' and r[3]==0]} alt={[round(r[2],2) for r in res if r[0]=='GATE' and r[3]==0]} | mean|da| {da.round(3)}")
    out[lab] = dict(alt=alt, az=az, res=[r[:4] for r in res])
pickle.dump(out, open(f"{ROOT}/real_flight_tests/second_flight_20261202/thrust_identification/airmode_sim.pkl", "wb"))
