"""Second real flight (2026-12-02, b16M) vs the CTBA simulator from the same start.

A  fit the take-off pose (distance/lateral/yaw before G1, camera tilt/roll/yaw) to the GateNet mask
   the drone saw on the floor while armed;
B  replay the real observations through the deployed policy (numpy, same weights) with the full
   world-model decoder and posterior entropy;
C  fly the policy closed loop in the simulator from that pose (nominal dynamics, measured battery);
D  feed the real logged actions open loop into the simulator from that pose.
Writes analysis/results.npz + figures."""
import sys, os, json, math, pickle, pathlib
import numpy as np
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
HC = ROOT / "ctba_hierarchical_control"
sys.path[:0] = [str(HC), str(ROOT / "direct_motor_control"), str(HC / "onboard_deployment")]
import jax, jax.numpy as jnp
from ctba import tasks, env as E, params as P, plant, camera as CAM, airframe as AF
from skydreamer import env as SE, track as T
from skydreamer.dynamics import euler_to_quat, quat_to_euler, quat_to_matrix
from onboard import Policy

OUT = ROOT / "real_flight_tests/second_flight_20261202/analysis"; OUT.mkdir(exist_ok=True)
BUNDLE = ROOT / "local_only/trained_weights/onboard_bundles/b16M"
REC = pickle.load(open(ROOT / "real_flight_tests/second_flight_20261202/rec.pkl", "rb"))
T0, T1 = 67.10, 68.045               # policy active (first action .. last action)
G = 9.80665
DEG = np.pi / 180
jax.config.update("jax_platform_name", "cpu")

# ----------------------------------------------------------------- policy with full decode
class FullPolicy(Policy):
    def __init__(self, bundle, seed=0):
        super().__init__(bundle, seed)
        self.dec_keys = self.meta["dec_keys"]

    def decode(self):
        x = np.concatenate([self.stoch, self.deter], -1)
        for i in range(self.n_dec):
            x = self._dense(x, f"dec/mlp/linear{i}", f"dec/mlp/norm{i}")
        out = {}
        for k in self.dec_keys:
            y = self._lin(x, f"dec/vec/{k}/pred")
            out[k] = (np.sign(y) * (np.exp(np.abs(y)) - 1))[0] if self.meta["dec_symlog"] else y[0]
        return out

    def entropy(self):
        lg = self.last_logit[0]
        p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        p = (1 - self.unimix) * p + self.unimix / self.C
        return float((-(p * np.log(p)).sum(-1)).mean())    # nats per latent, max log(16)=2.77


def vec_of(acc, att, fp, rates):
    return np.concatenate([acc, att, fp, rates]).astype(np.float32)


# ----------------------------------------------------------------- real observations (as policy_node builds them)
I = REC["imu"]; A_real = REC["action"]; MT = REC["mask_t"][:, 0]; MK = REC["mask"]


def imu_obs(row):
    _, _, wx, wy, wz, ax, ay, az, qx, qy, qz, qw = row
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw); x, y, z, w = qx / n, qy / n, qz / n, qw / n
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = -math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return (np.array([wx, -wy, -wz], np.float32), np.array([ax, -ay, -az], np.float32) / G,
            np.array([roll, pitch], np.float32))


meta = json.loads((BUNDLE / "policy_meta.json").read_text())
FP0 = np.asarray(meta["flight_plan"]["table"][0], np.float32)
real_steps = []
for k in range(len(A_real)):
    t = A_real[k, 0] - 0.003
    j = np.searchsorted(I[:, 0], t) - 1
    m = np.searchsorted(MT, t) - 1
    rates, acc, att = imu_obs(I[j])
    real_steps.append(dict(t=A_real[k, 0], rates=rates, acc=acc, att=att, mask=MK[m], mask_id=m, action=A_real[k, 1:5]))

# ----------------------------------------------------------------- A: take-off pose from the armed-on-floor masks
trk = T.team44up_track(); spec = CAM.DEFAULT; g1 = np.asarray(trk.pos[0])
sel = (MT > 65.8) & (MT < 67.08)
real_static = (MK[sel] > 127).mean(0) > 0.5
def pose(x):
    d, y, yaw, zc, tilt, croll, cyaw = x
    q = euler_to_quat(0.0, 0.0, yaw * DEG)
    return jnp.array([g1[0] - d, g1[1] + y, -zc]), q, jnp.array([croll * DEG, tilt * DEG, cyaw * DEG])
r64 = jax.jit(jax.vmap(lambda x: CAM.render_mask(*pose(x), trk, spec, 64, 64, 0.0)))
def ious(M): return (M & real_static).sum((1, 2)) / np.maximum((M | real_static).sum((1, 2)), 1)
lo = np.array([1.2, -0.6, -12, 0.03, 20, -6, -8]); hi = np.array([2.8, 0.6, 12, 0.25, 40, 6, 8])
rng = np.random.default_rng(0); X = lo + (hi - lo) * rng.random((30000, 7)); best = None
for s0 in range(0, len(X), 3000):
    I_ = ious(np.asarray(r64(jnp.asarray(X[s0:s0 + 3000], jnp.float32))) > 0.5); k = int(I_.argmax())
    if best is None or I_[k] > best[0]: best = (I_[k], X[s0 + k])
x = best[1].copy(); step = (hi - lo) / 20
for it in range(80):
    cand = [x] + [x + sg * step * np.eye(7)[j] for j in range(7) for sg in (-1, 1)]
    I_ = ious(np.asarray(r64(jnp.asarray(np.array(cand), jnp.float32))) > 0.5); k = int(I_.argmax())
    if k == 0: step /= 2
    x = cand[k]
fit_iou = float(ious(np.asarray(r64(jnp.asarray(x[None], jnp.float32))) > 0.5)[0])
d_fit, y_fit, yaw_fit, zc_fit, tilt_fit, croll_fit, cyaw_fit = x
print(f"[A] take-off pose: {d_fit:.2f} m before G1, lateral {y_fit:+.2f} m, yaw {yaw_fit:+.1f} deg, cam tilt {tilt_fit:.1f} deg, "
      f"cam roll {croll_fit:+.1f}, cam yaw {cyaw_fit:+.1f}, IoU {fit_iou:.3f}")

# ----------------------------------------------------------------- simulator start state at that pose
ccfg = tasks.make_config("ce_team44up"); ccfg = ccfg._replace(base=ccfg.base._replace(train_fraction=0.0))
cfg = ccfg.base
V_BAT = float(np.median(REC["bat"][(REC["bat"][:, 0] > 60) & (REC["bat"][:, 0] < 67), 1]))


def start_state(key, params, img_delay=5, act_delay=1, fps=30.0):
    st, _ = E.reset(key, ccfg)
    q = euler_to_quat(0.0, 0.0, yaw_fit * DEG)
    R = quat_to_matrix(q)
    p_cam = np.array([g1[0] - d_fit, g1[1] + y_fit, 0.0])
    p_body = p_cam - np.asarray(R[:, 0]) * AF.cam_offset()
    p_w = jnp.array([p_body[0], p_body[1], -AF.rest_altitude()], jnp.float32)
    thr0 = P.throttle_for(0.0, P.battery_voltage(params, 0.0), params.thrust_scale)
    s = plant.initial(p_w, q, jnp.zeros(3), 0.0, thr0, q_est=plant.converged_estimate(q, params, jnp.zeros(2)))
    s = s._replace(acc_f=jnp.array([0.0, 0.0, -1.0]))
    c_e = jnp.array([croll_fit * DEG, tilt_fit * DEG, cyaw_fit * DEG], jnp.float32)
    st = st._replace(s=s, params=params, c_e=c_e, acc_bias=jnp.zeros(3), img_delay=jnp.array(img_delay, jnp.int32),
                     act_delay=jnp.array(act_delay, jnp.int32), cam_period=jnp.array(100.0 / fps), cam_phase=jnp.array(0.0),
                     eps_a=jnp.zeros(3), eps_m_slow=jnp.zeros(3), erode=jnp.array(False),
                     prev_dist=SE._progress_distance(cfg, p_w, st.plane, st.t_g),
                     action_buf=jnp.broadcast_to(jnp.concatenate([thr0[None], jnp.zeros(3)]), st.action_buf.shape))
    mask = CAM.render_augmented(st, cfg, ccfg.camera, False)
    st = st._replace(mask_buf=jnp.broadcast_to(mask, st.mask_buf.shape))
    return st, E.observe(st, ccfg)


params_nom = P.nominal()._replace(v_oc=jnp.asarray(V_BAT + 0.3, jnp.float32))
step_j = jax.jit(lambda s, a: E.step(s, a, ccfg))
INFO = ["info_p_w", "info_v_w", "info_att", "info_p_g", "info_thrust", "info_acc", "info_delay", "info_dyn", "info_att_err"]


def unpack(o):
    return (np.asarray(SE.unpack_mask(jnp.asarray(o["mask"]))) > 0.5).astype(np.uint8) * 255


def fly_sim(seed, params, steps=200, actions=None, policy_seed=0, img_delay=5, act_delay=1):
    pol = FullPolicy(BUNDLE, seed=policy_seed)
    st, o = start_state(jax.random.PRNGKey(seed), params, img_delay, act_delay)
    rec = []
    for t in range(steps):
        o = jax.device_get(o)
        mask = unpack(o)
        v = vec_of(o["acc"], o["att"], o["flight_plan"], o["rates"])
        a, pg = pol.step(mask, v, t == 0)
        a = a[0] if actions is None else actions[min(t, len(actions) - 1)]
        dec = pol.decode()
        rec.append(dict(t=t * 0.01, action=np.asarray(a), rates=o["rates"], acc=o["acc"], att=o["att"], mask=mask,
                        ent=pol.entropy(), dec=dec, info={k: np.asarray(o[k]) for k in INFO},
                        euler=np.asarray(quat_to_euler(st.s.q)), a_t=float(st.s.a_t)))
        st, o, r, term, trunc = step_j(st, jnp.asarray(a, jnp.float32))
        if bool(term):
            rec[-1]["term"] = int(st.term_cause); break
    return rec, int(E.gates_passed(st))


# ----------------------------------------------------------------- B: real observations through the policy
def replay_real(policy_seed):
    pol = FullPolicy(BUNDLE, seed=policy_seed); out = []
    for k, s in enumerate(real_steps):
        a, pg = pol.step(s["mask"], vec_of(s["acc"], s["att"], FP0, s["rates"]), k == 0, mask_id=s["mask_id"])
        out.append(dict(action=a[0], dec=pol.decode(), ent=pol.entropy()))
    return out


print("[B] real-observation replay (20 latent-sampling seeds)")
_bc = OUT / "B_cache.pkl"
if _bc.exists(): B = pickle.load(open(_bc, "rb"))
else:
    B = [replay_real(sd) for sd in range(20)]; pickle.dump(B, open(_bc, "wb"))
Bact = np.array([[r["action"] for r in b] for b in B])               # (20, 96, 4)
Areal = np.array([s["action"] for s in real_steps])
for c, n in enumerate(["throttle", "roll", "pitch", "yaw"]):
    corr = np.corrcoef(Bact[:, :, c].mean(0), Areal[:, c])[0, 1]
    inband = np.mean((Areal[:, c] >= Bact[:, :, c].min(0) - 0.05) & (Areal[:, c] <= Bact[:, :, c].max(0) + 0.05))
    print(f"    {n:8s}: corr(replay mean, logged) {corr:+.2f}; logged inside replay spread {inband*100:.0f}%; "
          f"replay seed-to-seed sd {Bact[:, :, c].std(0).mean():.2f}")

print("[C] closed loop in the simulator from the fitted pose (nominal dynamics, 10 latent seeds)")
C = [fly_sim(0, params_nom, 200, policy_seed=sd) for sd in range(10)]
for sd, (rec, g) in enumerate(C):
    print(f"    seed {sd}: {len(rec)} steps, gates {g}, end {rec[-1].get('term', '-')}")
print("[D] logged real actions, open loop in the simulator")
D, _ = fly_sim(0, params_nom, len(Areal), actions=Areal)
D_airmode = None

np.savez_compressed(OUT / "results.npz", allow_pickle=True,
                    real=np.array(real_steps, dtype=object), B=np.array(B, dtype=object),
                    C=np.array([c[0] for c in C], dtype=object), C_gates=np.array([c[1] for c in C]),
                    D=np.array(D, dtype=object),
                    fit=np.array([*x, fit_iou]), real_static=real_static, v_bat=V_BAT)
print("saved", OUT / "results.npz")
