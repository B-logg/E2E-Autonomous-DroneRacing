"""Where does the StochGAN v4 generator change our rendered masks?  Per scene type:
empty / whole gate(s) in view / partial (touches the border, small) / close-up (a big band
crossing the border, as when the drone passes through a gate).  Output: results.json, examples.png"""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import glob
import json
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, f"{ROOT}/stochgan/mask_analysis")
from gen import Generator, translate  # noqa: E402

H = f"{ROOT}/local_only/stochgan/training_handoff/handoff_v4"
R = f"{ROOT}/local_only/stochgan/rendered_v1/rendered"
OUT = f"{ROOT}/stochgan/mask_analysis"
S8 = np.ones((3, 3), int)

files = sorted(glob.glob(f"{R}/*.png"))
X = np.stack([(np.asarray(Image.open(f)) > 0).astype(np.uint8) for f in files])
N = len(X)


def blobs(m):
    lab, n = ndimage.label(m, S8)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        b = lab[sl] == i
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        out.append(dict(area=int(b.sum()), ext=max(y1 - y0, x1 - x0),
                        edge=bool(y0 == 0 or x0 == 0 or y1 == 64 or x1 == 64), cy=(y0 + y1) / 2 / 64))
    return lab, out


def scene_type(bl):
    if not bl:
        return "empty"
    big = max(bl, key=lambda b: b["area"])
    if not any(b["edge"] for b in bl):
        return "whole"
    if big["edge"] and (big["ext"] >= 32 or big["area"] >= 300):
        return "closeup"
    return "partial"


feat = [blobs(m) for m in X]
types = np.array([scene_type(b) for _, b in feat])


def domain(masks):
    """the handoff's domain statistics (blob extent bins, edge contact) for a set of masks"""
    allb, nonempty, frame_edge = [], 0, 0
    for m in masks:
        _, bl = blobs(m)
        if bl:
            nonempty += 1
            frame_edge += any(b["edge"] for b in bl)
        allb += bl
    ext = np.array([b["ext"] for b in allb])
    bins = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 99)]
    return dict(n=len(masks), empty_frac=1 - nonempty / len(masks), pixel_ratio=float(masks.mean()),
                blobs_per_nonempty=len(allb) / max(nonempty, 1),
                edge_frac=float(np.mean([b["edge"] for b in allb])), frame_edge_frac=frame_edge / max(nonempty, 1),
                size_frac={f"{a}-{b - 1}": float(np.mean((ext >= a) & (ext < b))) for a, b in bins})


res = {"n": N, "type_counts": {t: int((types == t).sum()) for t in ("empty", "whole", "partial", "closeup")},
       "domain_input": domain(X), "ckpt": {}}
examples = {}
for e, draws in (("ep50", 2), ("ep100", 1), ("ep150", 1)):
    G = Generator(f"{H}/{e}/G_flax.npz")
    per = {t: {"iou": [], "fake": [], "fake_big": [], "deleted_blobs": [], "removed": [], "added": []}
           for t in ("whole", "partial", "closeup")}
    per_empty_fp = []
    t0 = time.time()
    for d in range(draws):
        Y = translate(G, X, np.random.default_rng(1000 + d))
        if d == 0:
            examples[e] = Y
            res["ckpt"].setdefault(e, {})["domain_output"] = domain(Y)
        for i in range(N):
            x, y = X[i], Y[i]
            t = types[i]
            if t == "empty":
                per_empty_fp.append(int(y.any()))
                continue
            inter, uni = int((x & y).sum()), int((x | y).sum())
            laby, by = blobs(y)
            fake = [b for j, b in enumerate(by, 1) if not (x & (laby == j)).any()]
            labx, bx = feat[i]
            dele = sum(1 for j, b in enumerate(bx, 1) if (y & (labx == j)).sum() < 0.1 * b["area"])
            P = per[t]
            P["iou"].append(inter / uni); P["fake"].append(len(fake))
            P["fake_big"].append(sum(1 for b in fake if b["ext"] >= 8))
            P["deleted_blobs"].append(dele / len(bx))
            P["removed"].append(int((x & ~y.astype(bool)).sum()) / x.sum())
            P["added"].append(int((y & ~x.astype(bool)).sum()) / x.sum())
    summ = {t: {k: float(np.mean(v)) for k, v in P.items()} for t, P in per.items()}
    allf = {k: float(np.mean(sum((per[t][k] for t in per), []))) for k in per["whole"]}
    res["ckpt"][e].update(by_type=summ, all_nonempty=allf, empty_fp_frac=float(np.mean(per_empty_fp)),
                          seconds=round(time.time() - t0, 1))
    print(e, json.dumps(res["ckpt"][e]["by_type"]), "all", json.dumps(allf), flush=True)

json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/outputs_draw0.npz", X=X, types=types, **examples)

# examples: 6 frames per scene type, rows = input, ep50, ep150
rng = np.random.default_rng(0)
cols = []
for t in ("whole", "partial", "closeup"):
    cols += list(rng.choice(np.flatnonzero(types == t), 6, replace=False))
rows = [X[cols], examples["ep50"][cols], examples["ep150"][cols]]
canvas = np.full((3 * 66 + 2, len(cols) * 66 + 2), 90, np.uint8)
for r, imgs in enumerate(rows):
    for c, im in enumerate(imgs):
        canvas[2 + r * 66:2 + r * 66 + 64, 2 + c * 66:2 + c * 66 + 64] = im * 255
Image.fromarray(canvas).resize((canvas.shape[1] * 2, canvas.shape[0] * 2), Image.NEAREST).save(f"{OUT}/examples.png")
print("done", res["type_counts"])
