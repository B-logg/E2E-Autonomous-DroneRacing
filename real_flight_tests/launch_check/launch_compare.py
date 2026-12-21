"""Floor launch in the CTBA simulator (ce_team44up, eval settings): deployed 6.53M bundle (b6p53M, the real
flight) vs the 16M paper policy exported the same way. Throttle profile of the first second."""
import sys, pathlib
import numpy as np
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
HC = ROOT / "ctba_hierarchical_control"
sys.path[:0] = [str(HC), str(ROOT / "direct_motor_control"), str(HC / "onboard_deployment")]
import jax, jax.numpy as jnp
from ctba import tasks, env as E
from skydreamer import env as SE
from onboard import Policy

ccfg = tasks.make_config("ce_team44up")
ccfg = ccfg._replace(base=ccfg.base._replace(train_fraction=0.0))
reset = jax.jit(lambda k: E.reset(k, ccfg)); step = jax.jit(lambda s, a: E.step(s, a, ccfg))
BUNDLES = {"6.53M (real flight)": ROOT / "local_only/teammate_adr_ros/src/adr_control/policies/b6p53M",
           "16M (paper)": ROOT / "local_only/trained_weights/onboard_bundles/b16M"}

def fly(bundle, seed, steps=200):
    pol = Policy(bundle, seed=seed)
    s, o = reset(jax.random.PRNGKey(seed)); thr, h, vz = [], [], []
    for t in range(steps):
        o = jax.device_get(o)
        mask = (np.asarray(SE.unpack_mask(jnp.asarray(o["mask"]))) > 0.5).astype(np.uint8) * 255
        vec = np.concatenate([o["acc"], o["att"], o["flight_plan"], o["rates"]]).astype(np.float32)
        a, _ = pol.step(mask, vec, t == 0)
        a = a[0]; thr.append(a[0]); h.append(-float(s.s.p[2])); vz.append(-float(s.s.v[2]))
        s, o, r, term, trunc = step(s, jnp.asarray(a))
        if bool(term): break
    return np.array(thr), np.array(h), np.array(vz), int(E.gates_passed(s)), bool(term)

with jax.default_device(jax.devices("cpu")[0]):
    for name, b in BUNDLES.items():
        print(f"\n===== {name}")
        for seed in range(10):
            thr, h, vz, g, term = fly(b, seed)
            thr01 = (thr + 1) / 2            # throttle action [-1,1] -> stick 0..1
            full = np.where(thr01 > 0.9)[0]
            run = 0
            while run < len(thr01) and thr01[run] > 0.9: run += 1
            print(f"seed {seed}: first-step thr {thr01[0]:.2f} | consecutive >90% from t=0: {run*10:3d} ms | "
                  f">90% in first 1 s: {(thr01[:100] > 0.9).sum()*10:3d} ms | mean thr 0-0.5 s {thr01[:50].mean():.2f} | "
                  f"peak h {h.max():.2f} m, peak climb {vz.max():.1f} m/s | gates {g}{' (crash)' if term else ''}")
