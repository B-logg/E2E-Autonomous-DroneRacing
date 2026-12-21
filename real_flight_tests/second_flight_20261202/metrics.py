import numpy as np, pickle
R = np.load("analysis/results.npz", allow_pickle=True)
real, B, C, D = R["real"], R["B"], R["C"], R["D"]
Areal = np.array([s["action"] for s in real]); n = len(Areal)
def jit(a):  # mean |delta| per step, roll sign flips per second, fraction saturated (|a|>0.9)
    d = np.abs(np.diff(a, axis=0)).mean(0); flips = (np.diff(np.sign(a[:, 1])) != 0).sum() / (len(a) * 0.01)
    return d, flips, (np.abs(a) > 0.9).mean(0)
print("ACTION JITTER  (mean |Δa| per 10 ms step: thr roll pitch yaw | roll sign flips/s | saturated fraction)")
d, f, s = jit(Areal); print(f"  real flight (logged)      {d.round(2)} | {f:5.1f} | {s.round(2)}")
Bact = np.array([[r['action'] for r in b] for b in B])
d, f, s = jit(Bact[0]); print(f"  real obs replay (1 seed)  {d.round(2)} | {f:5.1f} | {s.round(2)}")
for lab, sl in [("sim closed loop 0-0.95 s", slice(0, n)), ("sim closed loop 0.95-2 s", slice(n, 200))]:
    ds, fs, ss = [], [], []
    for c in C:
        a = np.array([r["action"] for r in c])[sl]
        if len(a) > 10: x = jit(a); ds.append(x[0]); fs.append(x[1]); ss.append(x[2])
    print(f"  {lab:25s} {np.mean(ds,0).round(2)} | {np.mean(fs):5.1f} | {np.mean(ss,0).round(2)}   (n={len(ds)})")
print("\nPOSTERIOR ENTROPY (nats/latent, uniform = 2.77)")
eB = np.array([[r['ent'] for r in b] for b in B]).mean(0)
eC = np.array([[r['ent'] for r in c[:n]] for c in C if len(c) >= n]).mean(0)
for a, b in [(0, 10), (10, 30), (30, 60), (60, 82), (82, 96)]:
    print(f"  steps {a:2d}-{b:2d}: real {eB[a:b].mean():.2f}   sim {eC[a:b].mean():.2f}")
print("\nLATENT-SAMPLING SENSITIVITY: action sd across 20 seeds on the SAME observations")
print("  real obs:", Bact.std(0).mean(0).round(2))
# sim: replay one sim episode's observations with 20 seeds
