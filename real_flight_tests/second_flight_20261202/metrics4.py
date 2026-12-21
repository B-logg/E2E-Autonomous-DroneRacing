import numpy as np
R = np.load("analysis/results.npz", allow_pickle=True); D = R["D"]; real = R["real"]
I = __import__("pickle").load(open("rec.pkl","rb"))["imu"]
t0 = real[0]["t"]
# real gyro on a uniform 1 ms grid (FRD deg/s) and sim gyro (open loop, same commands) on the 10 ms grid
g = np.arange(0, 0.80, 0.001)
def real_rate(ax):
    sgn = [1, -1, -1][ax]
    return np.interp(t0 + g, I[:, 0], sgn * I[:, 2 + ax]) * 180 / np.pi
sim_t = np.array([r["t"] for r in D]); n = (sim_t < 0.80).sum()
print("Lag of the real response behind the simulator's response to the SAME commands (positive = real slower)")
for ax, nm in enumerate(["roll", "pitch", "yaw"]):
    sim = np.degrees(np.array([r["rates"][ax] for r in D]))
    sim_g = np.interp(g, sim_t, sim)
    rr = real_rate(ax); best = None
    for lag_ms in range(-30, 81, 2):
        L = lag_ms
        a = sim_g[: len(g) - max(L, 0)] if L >= 0 else sim_g[-L:]
        b = rr[max(L, 0):] if L >= 0 else rr[: len(g) + L]
        m = min(len(a), len(b)); c = np.corrcoef(a[:m], b[:m])[0, 1]
        if best is None or c > best[1]: best = (L, c)
    amp = np.std(rr) / np.std(sim_g)
    print(f"  {nm:5s}: best lag {best[0]:+d} ms (corr {best[1]:.2f}), real/sim amplitude {amp:.2f}")
