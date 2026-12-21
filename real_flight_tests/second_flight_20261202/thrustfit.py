import numpy as np, pickle
Rz = np.load("analysis/results.npz", allow_pickle=True); D = Rz["D"]
REC = pickle.load(open("rec.pkl", "rb")); I = REC["imu"]; A = REC["action"]
K1, K2, VREF, G = 2.009, 3.951, 22.2, 9.80665; V = 23.4
t0 = A[0, 0]; dt = 0.001; tt = np.arange(0, 0.80, dt)
thr = np.interp(t0 + tt, A[:, 0], (A[:, 1] + 1) / 2, left=0)       # zero-order-ish
thr = np.array([(A[max(0, np.searchsorted(A[:, 0], t0 + x) - 1), 1] + 1) / 2 for x in tt])
roll_cmd = np.array([abs(A[max(0, np.searchsorted(A[:, 0], t0 + x) - 1), 2]) for x in tt])
meas = np.interp(t0 + tt, I[:, 0], I[:, 7] / G)                    # FLU z specific force (g), + up
air = tt > 0.15
def sim(tau, delay, floor=0.0, k_roll=0.0, scale=1.0):
    w = thr * V / VREF; a_star = scale * (K1 * w + K2 * w * w)
    a_star = np.maximum(a_star, floor + k_roll * roll_cmd)
    d = int(delay / dt); a_star = np.concatenate([np.zeros(d), a_star[:len(a_star) - d]])
    a = np.zeros_like(a_star)
    for i in range(1, len(a)): a[i] = a[i - 1] + dt / tau * (a_star[i] - a[i - 1])
    # FC acc LPF 25 Hz
    f = np.zeros_like(a); al = dt / (dt + 1 / (2 * np.pi * 25))
    for i in range(1, len(a)): f[i] = f[i - 1] + al * (a[i] - f[i - 1])
    return f
def rms(f): return np.sqrt(np.mean((f[air] - meas[air]) ** 2))
print(f"measured mean {meas[air].mean():.2f} g, sd {meas[air].std():.2f}")
base = sim(0.017, 0.010); print(f"sim nominal model (tau 17 ms):           mean {base[air].mean():.2f} g, sd {base[air].std():.2f}, RMS err {rms(base):.2f}")
best = min(((rms(sim(tau, 0.01)), tau) for tau in np.arange(0.02, 0.6, 0.01)))
f = sim(best[1], 0.01); print(f"slower thrust only (best tau {best[1]*1000:.0f} ms):      mean {f[air].mean():.2f}, sd {f[air].std():.2f}, RMS err {best[0]:.2f}")
best = min(((rms(sim(0.017, 0.01, fl)), fl) for fl in np.arange(0, 2.5, 0.05)))
f = sim(0.017, 0.01, best[1]); print(f"thrust floor only (best floor {best[1]:.2f} g):     mean {f[air].mean():.2f}, sd {f[air].std():.2f}, RMS err {best[0]:.2f}")
best = min(((rms(sim(0.017, 0.01, fl, kr)), fl, kr) for fl in np.arange(0, 2.0, 0.1) for kr in np.arange(0, 2.0, 0.1)))
f = sim(0.017, 0.01, best[1], best[2]); print(f"floor + |roll cmd| term (floor {best[1]:.1f} g + {best[2]:.1f} g*|roll|): mean {f[air].mean():.2f}, RMS err {best[0]:.2f}")
best = min(((rms(sim(tau, 0.01, fl)), tau, fl) for tau in np.arange(0.02, 0.3, 0.02) for fl in np.arange(0, 2.0, 0.1)))
f = sim(best[1], 0.01, best[2]); print(f"slower + floor (tau {best[1]*1000:.0f} ms, floor {best[2]:.1f} g):        mean {f[air].mean():.2f}, RMS err {best[0]:.2f}")
