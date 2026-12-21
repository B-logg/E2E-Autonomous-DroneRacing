import sys, numpy as np, pathlib
sys.argv=["x"]; exec(open("sim_compare.py").read().split("# ----------------------------------------------------------------- B:")[0].replace('print(f"[A]','_=(f"[A]'))
R = np.load("analysis/results.npz", allow_pickle=True); C = R["C"]; Dd = R["D"]
# 1) latent-sampling sensitivity on SIM observations (seed-0 closed-loop episode, first 96 steps)
ep = C[0][:96]
acts = []
for sd in range(20):
    pol = FullPolicy(BUNDLE, seed=sd); a_ = []
    for k, r in enumerate(ep):
        a, _ = pol.step(r["mask"], vec_of(r["acc"], r["att"], FP0, r["rates"]), k == 0); a_.append(a[0])
    acts.append(a_)
acts = np.array(acts); print("sim obs: action sd across 20 latent seeds", acts.std(0).mean(0).round(2))
# 2) argmax (mode) latents instead of sampling: jitter + outcome in sim from the fitted pose
class ModePolicy(FullPolicy):
    def step(self, mask, vec, first, mask_id=None, gumbel=None):
        return super().step(mask, vec, first, mask_id, gumbel=np.zeros((1, self.S, self.C)))
def fly_mode(seed, params, steps=300):
    pol = ModePolicy(BUNDLE); st, o = start_state(jax.random.PRNGKey(seed), params); A_ = []
    for t in range(steps):
        o = jax.device_get(o); a, _ = pol.step(unpack(o), vec_of(o["acc"], o["att"], o["flight_plan"], o["rates"]), t == 0)
        A_.append(a[0]); st, o, r, term, trunc = step_j(st, jnp.asarray(a[0]))
        if bool(term): return np.array(A_), int(E.gates_passed(st)), int(st.term_cause)
    return np.array(A_), int(E.gates_passed(st)), 0
a, g, tc = fly_mode(0, params_nom); d = np.abs(np.diff(a, axis=0)).mean(0)
print(f"argmax latents, fitted pose: {len(a)} steps, gates {g}, term {tc}, mean|Δa| {d.round(3)}")
# 3) open-loop real actions in sim: trajectory
print("\nOPEN LOOP: logged real actions applied in the simulator from the fitted pose")
g1z = -1.25
for k in range(0, len(Dd), 8):
    r = Dd[k]; p = r["info"]["info_p_w"]; pg = r["info"]["info_p_g"]
    print(f"  t={r['t']:.2f}s  sim pos x_to_G1={pg[0]:+.2f} m  y={pg[1]:+.2f}  z_rel_G1centre={pg[2]:+.2f} (NED,+down)  alt={-p[2]:.2f} m  "
          f"pitch={np.degrees(r['euler'][1]):+.1f}  acc_z={r['acc'][2]:+.2f} g  thrust={r['a_t']/9.81:.2f} g")
