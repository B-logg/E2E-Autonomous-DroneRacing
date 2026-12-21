"""b16M, ce_team44up, batched closed-loop 3-lap flights on CPU.  Records per flight: outcome, the plane
(pre / real / post) and gate of a gate termination, the drone's offset in that plane, speed, attitude,
and the world model's decoded p_g vs truth over the last 0.5 s.  Optional AIRMODE=tau (seconds) patches
the plant with the flight-2 airmode thrust model.  Usage: run.py N SEED OUT [airmode_tau]"""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, os, pickle, time, numpy as np
ROOT = str(ROOT); HC = ROOT + "/ctba_hierarchical_control"
sys.path[:0] = [HC, ROOT + "/direct_motor_control", HC + "/onboard_deployment"]
import jax, jax.numpy as jnp
jax.config.update("jax_platform_name", "cpu")
from ctba import tasks, env as E, params as P, plant as PL
from skydreamer import env as SE, track as T
from skydreamer.dynamics import quat_to_euler, quat_to_matrix
from onboard import Policy
N, SEED, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
AIR = float(sys.argv[4]) if len(sys.argv) > 4 else None
if AIR is not None:
    sys.argv = sys.argv[:1]
    src = open(ROOT + "/real_flight_tests/second_flight_20261202/thrust_identification/airmode_sim.py").read()
    exec(src.split("def _substep")[0].split("from ctba import plant as PL")[1].replace("from ctba.plant import State", "from ctba.plant import State"), globals())
    exec("def _substep" + src.split("def _substep")[1].split("PL._substep = _substep")[0], globals())
    PL._substep = _substep
ccfg = tasks.make_config("ce_team44up"); trk = ccfg.base.track
reset_b, step_b = E.batched(ccfg)
unpack_b = jax.jit(jax.vmap(SE.unpack_mask))
keys = jax.random.split(jax.random.PRNGKey(SEED), N)
st, o = reset_b(keys)
if AIR is not None:
    st = st._replace(params=st.params._replace(thrust_tau=jnp.full((N,), AIR, jnp.float32)))
pol = Policy(ROOT + "/local_only/trained_weights/onboard_bundles/b16M", seed=SEED)
done = np.zeros(N, bool); rec = [dict() for _ in range(N)]
hist = {k: [] for k in ("pg_true", "pg_dec", "a", "p", "v", "plane")}
t0 = time.time()
for t in range(2000):
    o = jax.device_get(o)
    mask = (np.asarray(unpack_b(jnp.asarray(o["mask"]))) > 0.5).astype(np.uint8) * 255
    vec = np.concatenate([o["acc"], o["att"], o["flight_plan"], o["rates"]], -1)
    a, pg = pol.step(mask, vec, np.full(N, t == 0))
    hist["pg_true"].append(np.asarray(o["info_p_g"])); hist["pg_dec"].append(pg); hist["a"].append(a.copy())
    hist["p"].append(np.asarray(st.s.p)); hist["v"].append(np.asarray(st.s.v)); hist["plane"].append(np.asarray(st.plane))
    prev_plane = np.asarray(st.plane)
    st, o, r, term, trunc = step_b(st, jnp.asarray(a, jnp.float32))
    term = np.asarray(term); gp = np.asarray(E.gates_passed(st)); cause = np.asarray(st.term_cause)
    for i in np.where(term & ~done)[0]:
        rec[i] = dict(cause=int(cause[i]), t=t, gates=int(gp[i]), plane=int(prev_plane[i]))
    done |= term | (gp >= 12)
    for i in np.where((gp >= 12) & ~np.array([bool(r_) for r_ in rec]))[0]:
        rec[i] = dict(cause=0, t=t, gates=12, plane=int(prev_plane[i]))
    if done.all(): break
    if t % 200 == 0: print(t, int(done.sum()), f"{time.time()-t0:.0f}s", flush=True)
H = {k: np.stack(v, 1) for k, v in hist.items()}
pickle.dump(dict(rec=rec, H=H, N=N, seed=SEED, air=AIR), open(OUT, "wb"))
print("done", f"{time.time()-t0:.0f}s", [r.get("cause") for r in rec])
