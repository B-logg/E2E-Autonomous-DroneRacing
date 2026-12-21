"""alpha(t) vs motor-differential mix(t - lag), both low-passed: control effectiveness per axis."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, numpy as np
sys.path.insert(0, f"{ROOT}/ctba_hierarchical_control/system_identification")
import common
from scipy.signal import butter, filtfilt
D2R = np.pi / 180
PAT = {"roll": np.array([-1, -1, 1, 1]), "pitch": np.array([1, -1, 1, -1]), "yaw": np.array([1, -1, -1, 1])}
res = {k: [] for k in PAT}
for n in (3, 4, 5, 6, 7):
    L = common.prep(n); fs = L["fs"]; arm = L["armed"] & (L["thr"] > 0.15)
    b, a = butter(2, 12 / (fs / 2))
    g = filtfilt(b, a, L["gyro"] * D2R, axis=0); al = np.gradient(g, 1 / fs, axis=0)
    u = filtfilt(b, a, L["u"], axis=0)
    # thrust-weighted: torque ~ d(thrust)/du * du; use per-motor thrust slope K1+2K2 w
    for j, (k, pat) in enumerate(PAT.items()):
        mix = (u * pat).mean(1)
        best = None
        for lag in range(0, int(0.06 * fs), 4):
            x = mix[:len(mix) - lag] if lag else mix; y = al[lag:, j]; m = arm[lag:]
            c = np.corrcoef(x[m], y[m])[0, 1]
            if best is None or abs(c) > abs(best[0]): best = (c, lag)
        c, lag = best
        x = (mix[:len(mix) - lag] if lag else mix)[arm[lag:]]; y = al[lag:, j][arm[lag:]]
        thr = L["u"].mean(1)[lag:][arm[lag:]]
        A = np.c_[x, np.ones_like(x)]; kk, *_ = np.linalg.lstsq(A, y, rcond=None)
        res[k].append((n, c, lag / fs * 1e3, kk[0], np.std(x)))
for k, v in res.items():
    for n, c, lag, kk, sx in v:
        print(f"{k:5s} LOG{n}: corr {c:+.2f} lag {lag:4.0f} ms  alpha/mix {kk:8.0f} rad/s^2 per unit  mix sd {sx:.4f}")
