"""Manual Blackbox logs: per-motor command deviation vs body angular acceleration
-> mixer pattern and mix-per-(rad/s^2) gains.  Also check PID headers."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, numpy as np
sys.path.insert(0, f"{ROOT}/ctba_hierarchical_control/system_identification")
import common
from scipy.signal import butter, filtfilt
D2R = np.pi / 180
rows = []
for n in (3, 4, 5, 6, 7):
    L = common.prep(n); fs = L["fs"]; arm = L["armed"]
    g = L["gyro"] * D2R
    b, a = butter(2, 30 / (fs / 2)); gf = filtfilt(b, a, g, axis=0)
    al = np.gradient(gf, 1 / fs, axis=0)
    u = filtfilt(b, a, L["u"], axis=0)
    m = arm & (L["thr"] > 0.15)
    dev = u - u.mean(1, keepdims=True)
    rows.append((n, al[m][::4], dev[m][::4], u[m][::4], L))
AL = np.concatenate([r[1] for r in rows]); DV = np.concatenate([r[2] for r in rows])
X = np.c_[AL, np.ones(len(AL))]
C, *_ = np.linalg.lstsq(X, DV, rcond=None)
pred = X @ C
print("motor dev = C^T [alpha_roll, alpha_pitch, alpha_yaw, 1]  (mix units per rad/s^2)")
for i in range(4):
    r2 = 1 - np.var(DV[:, i] - pred[:, i]) / np.var(DV[:, i])
    print(f" motor{i}: roll {C[0,i]*1e3:+.3f}e-3 pitch {C[1,i]*1e3:+.3f}e-3 yaw {C[2,i]*1e3:+.3f}e-3 const {C[3,i]:+.4f}  R2 {r2:.2f}")
h = rows[0][4]["h"]
for k in ("rollPID", "pitchPID", "yawPID", "ff_weight", "dterm_lpf1_static_hz", "throttle_boost", "airmode_activate_throttle", "motor_pwm_protocol", "dshot_idle_value", "digitalIdleOffset", "thrMid", "thrExpo", "mixer_type", "use_unsynced_pwm"):
    print(k, h.get(k))
np.save(f"{ROOT}/real_flight_tests/second_flight_20261202/thrust_identification/mixC.npy", C)
# spread of alpha in logs
print("alpha p99 |rad/s^2|:", np.percentile(np.abs(AL), 99, axis=0).round(1), "max", np.abs(AL).max(0).round(1))
print("max motor range (max-min) in logs:", (rows[3][3].max(1) - rows[3][3].min(1)).max().round(3))
