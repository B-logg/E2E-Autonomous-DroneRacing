"""Paired real-vs-sim check at the take-off pose: the GateNet mask the drone saw on the floor before
the 2026-11-24 take-off (240-290 s, 1500 frames, majority) vs the CTBA renderer.  The pose (distance
before G1, lateral offset, yaw, camera height, camera tilt/roll/yaw) is fitted for the best IoU.
Two sim pipelines: (a) the policy's 64x64 point-sampled render, (b) the real chain: render at
320x240 (GateNet's size), area-average to 64x64, threshold 0.5."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys
import numpy as np
from PIL import Image

HC = f"{ROOT}/ctba_hierarchical_control"
sys.path[:0] = [HC, f"{ROOT}/direct_motor_control"]
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from ctba import camera as C, airframe as A  # noqa: E402
from skydreamer import track as T  # noqa: E402
from skydreamer.dynamics import euler_to_quat, quat_to_matrix  # noqa: E402

D = f"{ROOT}/stochgan/mask_analysis"
real = np.load(f"{D}/bag_static_majority.npy").astype(bool)
trk = T.team44up_track()
spec = C.DEFAULT
off = A.cam_offset()
g1 = np.asarray(trk.pos[0])
DEG = np.pi / 180


def pose(x):
    d, y, yaw, zc, tilt, croll, cyaw = x
    q = euler_to_quat(0.0, 0.0, yaw * DEG)
    p = jnp.array([g1[0] - d, g1[1] + y, -zc])
    return p, q, jnp.array([croll * DEG, tilt * DEG, cyaw * DEG])   # zc: camera height incl. mount


def render(x, h=64, w=64):
    p, q, ce = pose(x)
    return C.render_mask(p, q, ce, trk, spec, h, w, 0.0)


r64 = jax.jit(jax.vmap(lambda x: render(x)))
rhi = jax.jit(lambda x: render(x, 240, 320))


def area64(m):
    return np.asarray(Image.fromarray((np.asarray(m) * 255).astype(np.uint8)).resize((64, 64), Image.BOX)) >= 127.5


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


lo = np.array([1.2, -0.6, -12, 0.03, 20, -6, -8]); hi = np.array([2.6, 0.6, 12, 0.20, 40, 6, 8])
rng = np.random.default_rng(0)
X = lo + (hi - lo) * rng.random((40000, 7))
best = None
for s in range(0, len(X), 4000):
    M = np.asarray(r64(jnp.asarray(X[s:s + 4000], jnp.float32))) > 0.5
    I = (M & real).sum((1, 2)) / np.maximum((M | real).sum((1, 2)), 1)
    k = int(I.argmax())
    if best is None or I[k] > best[0]:
        best = (I[k], X[s + k])
x = best[1].copy()
step = (hi - lo) / 20
for it in range(60):                      # coordinate refinement
    cand = [x]
    for j in range(7):
        for sgn in (-1, 1):
            y = x.copy(); y[j] += sgn * step[j]; cand.append(y)
    M = np.asarray(r64(jnp.asarray(np.array(cand), jnp.float32))) > 0.5
    I = (M & real).sum((1, 2)) / np.maximum((M | real).sum((1, 2)), 1)
    k = int(I.argmax())
    if k == 0:
        step /= 2
    x = cand[k]
m64 = np.asarray(r64(jnp.asarray(x[None], jnp.float32)))[0] > 0.5
mA = area64(rhi(jnp.asarray(x, jnp.float32)))
names = ["d before G1 (m)", "lateral (m)", "yaw (deg)", "camera height (m)", "tilt (deg)", "cam roll (deg)", "cam yaw (deg)"]
print("best pose:", ", ".join(f"{n} {v:.3f}" for n, v in zip(names, x)))
print(f"IoU real vs sim 64x64 point-sampled: {iou(real, m64):.3f}  (px real {real.sum()}, sim {m64.sum()})")
print(f"IoU real vs sim 320x240 -> area 64x64: {iou(real, mA):.3f}  (px sim {mA.sum()})")
print(f"sim point vs sim area: IoU {iou(m64, mA):.3f}")
np.savez(f"{D}/fit_start_pose.npz", x=x, real=real, sim64=m64, simA=mA)
tiles = [real, m64, mA, real ^ m64]
canvas = np.full((68, 4 * 66 + 2), 90, np.uint8)
for k, t in enumerate(tiles):
    canvas[2:66, 2 + k * 66:2 + k * 66 + 64] = t * 255
Image.fromarray(canvas).resize((canvas.shape[1] * 4, canvas.shape[0] * 4), Image.NEAREST).save(f"{D}/fit_start_pose.png")
