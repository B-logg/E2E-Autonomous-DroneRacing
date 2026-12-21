"""Post-process outputs_draw0.npz: raw G vs 'band-limited' G, where G's changes are kept only within
r px of the rendered gate boundary (no new blobs away from gates, no rewriting of a scene)."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import json
import numpy as np
from scipy import ndimage

D = f"{ROOT}/stochgan/mask_analysis"
z = np.load(f"{D}/outputs_draw0.npz")
X, types = z["X"].astype(bool), z["types"]
S8 = np.ones((3, 3), bool)


def band(x, r):
    return ndimage.binary_dilation(x, S8, r) & ~ndimage.binary_erosion(x, S8, r, border_value=1)


def stats(X, Y):
    iou, fake, dele = [], [], []
    for x, y in zip(X, Y):
        if not x.any():
            continue
        iou.append((x & y).sum() / (x | y).sum())
        ly, ny = ndimage.label(y, S8)
        fake.append(sum(1 for j in range(1, ny + 1) if not (x & (ly == j)).any()))
        lx, nx = ndimage.label(x, S8)
        dele.append(sum(1 for j in range(1, nx + 1) if (y & (lx == j)).sum() < 0.1 * (lx == j).sum()) / nx)
    return dict(iou=float(np.mean(iou)), fake_per_frame=float(np.mean(fake)), deleted_blob_frac=float(np.mean(dele)))


out = {}
for e in ("ep50", "ep100", "ep150"):
    Y = z[e].astype(bool)
    out[e] = {"raw": stats(X, Y)}
    for r in (1, 2):
        B = np.stack([band(x, r) for x in X])
        Yb = np.where(B, Y, X)
        out[e][f"band{r}"] = stats(X, Yb)
        out[e][f"band{r}_by_type"] = {t: stats(X[types == t], Yb[types == t]) for t in ("whole", "partial", "closeup")}
json.dump(out, open(f"{D}/bandlimit.json", "w"), indent=1)
for e in out:
    print(e, {k: v for k, v in out[e].items() if not k.endswith("by_type")})
