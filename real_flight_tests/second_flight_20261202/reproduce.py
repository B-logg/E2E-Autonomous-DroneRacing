import sys, numpy as np, pickle
exec(open("sim_compare.py").read().split("# ----------------------------------------------------------------- B:")[0].replace('print(f"[A]', '_=(f"[A]'))
def fly(seed, params, floor_a0=None, steps=150):
    pol = FullPolicy(BUNDLE, seed=seed); st, o = start_state(jax.random.PRNGKey(0), params); rec = []
    for t in range(steps):
        o = jax.device_get(o); a, _ = pol.step(unpack(o), vec_of(o["acc"], o["att"], o["flight_plan"], o["rates"]), t == 0)
        a = a[0].copy(); a_cmd = a.copy()
        if floor_a0 is not None: a[0] = max(a[0], floor_a0)
        rec.append(dict(t=t * 0.01, a=a_cmd, p_g=np.asarray(E.observe(st, ccfg)["info_p_g"]), alt=-float(st.s.p[2])))
        st, o, r, term, trunc = step_j(st, jnp.asarray(a, jnp.float32))
        if bool(term): return rec, int(st.term_cause), np.asarray(o["info_p_g"]), int(E.gates_passed(st))
    return rec, 0, np.asarray(o["info_p_g"]), int(E.gates_passed(st))
CAUSE = {0: "flying", 1: "GATE", 2: "floor", 3: "diverged", 4: "wall/ceiling"}
out = {}
for lab, prm, fl in [("nominal sim", params_nom, None),
                     ("real-fitted thrust (tau 100 ms + 1 g floor)", params_nom._replace(thrust_tau=jnp.asarray(0.10)), 2 * 0.31 - 1)]:
    res = [fly(sd, prm, fl) for sd in range(12)]; out[lab] = res
    print(f"\n== {lab}")
    for sd, (rec, tc, pg, g) in enumerate(res):
        k = min(len(rec) - 1, 82)
        print(f"  seed {sd:2d}: end {CAUSE[tc]:8s} at t={rec[-1]['t']:.2f}s, gates {g}, pos rel G1 at end [x {pg[0]:+.2f}, y {pg[1]:+.2f}, z {-pg[2]:+.2f} up]  "
              f"| at t=0.82: alt {rec[k]['alt']:.2f} m, x {rec[k]['p_g'][0]:+.2f}")
pickle.dump(out, open("analysis/reproduce.pkl", "wb"))
