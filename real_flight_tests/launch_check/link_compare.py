"""16M bundle in the CTBA sim (ce_team44up eval, floor launch) under different Jetson<->FC link timings.
imu_period: how often a new IMU sample reaches the policy (ms); age: sample age at arrival (ms, uniform);
act_period: how often the FC gets a new policy command (ms). Sim step = 10 ms; ages rounded to steps."""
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
NG = int(ccfg.base.track.pos.shape[0])
BUNDLE = ROOT / "local_only/trained_weights/onboard_bundles/b16M"
SC = {  # name: (imu_period, age_lo, age_hi, act_period)
    "A train (100 Hz, no delay)":              (10.0, 0, 0, 10.0),
    "B last flight (USB, wait ACK: 39 Hz)":    (25.6, 6, 16, 25.6),
    "C no reflash: RC no ACK wait (62.5 Hz)":  (16.0, 6, 16, 10.0),
    "D reflash interval 1 (100 Hz, 2 ms)":     (10.0, 2, 10, 10.0),
}
def fly(seed, imu_p, a_lo, a_hi, act_p, steps):
    rng = np.random.default_rng(seed + 999); pol = Policy(BUNDLE, seed=seed)
    s, o = reset(jax.random.PRNGKey(seed)); hist = []
    ph_i, ph_a = rng.uniform(0, imu_p), rng.uniform(0, act_p)
    next_i, next_a, imu, held = ph_i, ph_a, None, None
    for t in range(steps):
        o = jax.device_get(o); now = 10.0 * t
        hist.append((np.asarray(o["acc"]), np.asarray(o["att"]), np.asarray(o["rates"])))
        if imu is None: imu = hist[0]
        while next_i <= now:     # an IMU sample arrives at next_i, taken `age` ms before
            age = rng.uniform(a_lo, a_hi); k = int(np.clip(np.floor((next_i - age) / 10.0), 0, t))
            imu = hist[k]; next_i += imu_p * rng.uniform(0.95, 1.05)
        mask = (np.asarray(SE.unpack_mask(jnp.asarray(o["mask"]))) > 0.5).astype(np.uint8) * 255
        vec = np.concatenate([imu[0], imu[1], o["flight_plan"], imu[2]]).astype(np.float32)
        a, _ = pol.step(mask, vec, t == 0); a = a[0]
        if held is None: held = a
        while next_a <= now + 10.0:   # FC receives the latest command
            held = a; next_a += act_p * rng.uniform(0.95, 1.05)
        s, o, r, term, trunc = step(s, jnp.asarray(held))
        if bool(term) or bool(trunc) or (t % 50 == 0 and int(E.gates_passed(s)) >= 3 * NG): break
    return int(E.gates_passed(s)), bool(term), int(s.term_cause) if bool(term) else 0

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
ONLY = sys.argv[3] if len(sys.argv) > 3 else "ABCD"
with jax.default_device(jax.devices("cpu")[0]):
    steps = int(ccfg.base.max_steps) if hasattr(ccfg.base, "max_steps") else 2000
    print("gates per lap", NG, "max steps", steps, "flights", N, flush=True)
    for name, p in SC.items():
        if name[0] not in ONLY: continue
        g = np.array([fly(SEED0 + i, *p, steps)[0] for i in range(N)])
        print(f"{name:42s} 1 lap {np.mean(g >= NG)*100:5.1f}% | 3 laps {np.mean(g >= 3*NG)*100:5.1f}% | mean gates {g.mean():.1f}", flush=True)
