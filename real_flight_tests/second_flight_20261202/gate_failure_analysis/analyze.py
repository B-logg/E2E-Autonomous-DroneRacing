import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, pickle, collections, numpy as np
sys.path[:0] = [f"{ROOT}/direct_motor_control"]
from skydreamer import track as T
trk = T.team44up_track(); POS = np.asarray(trk.pos); YAW = np.asarray(trk.yaw)
CAUSE = {0: "ok", 1: "GATE", 2: "floor", 3: "diverged", 4: "wall/ceil", None: "timeout"}
SUB = {0: "pre", 1: "REAL", 2: "post"}
def Rg(y): c, s = np.cos(y), np.sin(y); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
for f in sys.argv[1:]:
    D = pickle.load(open(f, "rb")); rec, H, N = D["rec"], D["H"], D["N"]
    causes = collections.Counter(CAUSE[r.get("cause")] for r in rec)
    succ = sum(1 for r in rec if r.get("cause") == 0 and r.get("gates") == 12)
    print(f"\n=== {f}  N={N}  3-lap success {succ}/{N} = {100*succ/N:.1f}%   causes {dict(causes)}")
    rows = []
    for i, r in enumerate(rec):
        if r.get("cause") != 1: continue
        g = (r["plane"] // 3) % 4; sub = r["plane"] % 3; t = r["t"]
        p = H["p"][i, t]; v = H["v"][i, t]; loc = Rg(YAW[g]) @ (p - POS[g])
        err = np.linalg.norm(H["pg_dec"][i, max(0, t - 50):t + 1] - H["pg_true"][i, max(0, t - 50):t + 1], axis=-1).mean()
        rows.append((g, sub, r["gates"] // 4, loc, np.linalg.norm(v), err))
        da = np.abs(np.diff(H["a"][i, max(0, t - 50):t + 1], axis=0)).mean()
    by = collections.Counter((f"G{g+1}", SUB[s]) for g, s, *_ in rows)
    print("  gate terminations by (gate, plane):", dict(sorted(by.items())))
    for g, s, lap, loc, sp, err in rows:
        print(f"   G{g+1} {SUB[s]:4s} lap{lap+1}  at gate-frame x {loc[0]:+.2f} lateral {loc[1]:+.2f} up {-loc[2]:+.2f} m  speed {sp:.1f} m/s  WM p_g err (last 0.5 s) {err:.2f} m")
    # WM error baseline: all airborne steps of all flights
    ok = np.isfinite(H["pg_true"]).all(-1)
    base = []
    for i, r in enumerate(rec):
        t = r.get("t", H["p"].shape[1] - 1)
        base.append(np.linalg.norm(H["pg_dec"][i, 30:t] - H["pg_true"][i, 30:t], axis=-1))
    base = np.concatenate(base); print(f"  WM p_g error, all flights: median {np.median(base):.2f} p90 {np.percentile(base,90):.2f} m")
    da = []; sat = []
    for i, r in enumerate(rec):
        t = r.get("t", H["a"].shape[1] - 1); a = H["a"][i, 20:t]
        if len(a) > 10: da.append(np.abs(np.diff(a, axis=0)).mean(0)); sat.append((np.abs(a) > 0.9).mean(0))
    print("  mean |da|/step (thr, roll, pitch, yaw):", np.mean(da, 0).round(3), " saturated share:", np.mean(sat, 0).round(2))
    vmax = [np.linalg.norm(H["v"][i, :r.get("t", 1)], axis=-1).max() for i, r in enumerate(rec)]
    print(f"  vmax p50 {np.median(vmax):.1f} m/s")
