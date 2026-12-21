"""2nd real flight: can Betaflight's airmode mixer explain the ~1.6 g kept while the policy
cuts throttle?  Inputs are the logged throttle command and the measured angular acceleration;
the model computes the per-motor differential the torques require, applies BF's airmode
throttle shift (mixer.c: throttle constrained to [-min(mix), 1-max(mix)], range>1 -> scaled),
sums the per-motor thrust map (K1 w + K2 w^2, identified on the manual logs) and passes it
through the identified motor lag.  Free parameters: roll/pitch inertia (yaw from geometry)."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import pickle, numpy as np
from scipy.optimize import minimize
R = pickle.load(open(f"{ROOT}/real_flight_tests/second_flight_20261202/rec.pkl", "rb"))
I = R["imu"]; A = R["action"]
K1, K2, VREF, G, M = 2.009, 3.951, 22.2, 9.80665, 0.95
V = float(np.median(R["bat"][(R["bat"][:, 0] > 60) & (R["bat"][:, 0] < 67), 1])) + 0.0
XA, YA = 0.0783, 0.09875                       # motor arm (m), CAD
# BF quad-X: 0 RR, 1 FR, 2 RL, 3 FL (FRD body: x fwd, y right)
mx = np.array([-XA, XA, -XA, XA]); my = np.array([YA, YA, -YA, -YA])
spin = np.array([1, -1, -1, 1])                 # yaw sign pattern from the manual-log fit
t0 = A[0, 0]; dt = 0.001; tt = np.arange(0.0, 0.80, dt)
def zoh(col): return np.array([A[max(0, np.searchsorted(A[:, 0], t0 + x, "right") - 1), col] for x in tt])
u_cmd = (zoh(1) + 1) / 2
# IMU: FLU gyro rad/s cols 2-4, acc m/s^2 5-7, quat 8-11 (w,x,y,z?)
ti = I[:, 0]
gy = np.stack([np.interp(t0 + tt, ti, I[:, 2 + k]) for k in range(3)], 1) * np.array([1, -1, -1])   # FRD
from scipy.signal import savgol_filter
gi = I[(ti > t0 - 0.2) & (ti < t0 + 1.0)]
gfrd = gi[:, 2:5] * np.array([1, -1, -1])
al_i = np.gradient(savgol_filter(gfrd, 5, 2, axis=0), gi[:, 0], axis=0)
al = np.stack([np.interp(t0 + tt, gi[:, 0], al_i[:, k]) for k in range(3)], 1)
meas = np.interp(t0 + tt, ti, I[:, 7]) / G       # specific force along body up, g
air = tt > 0.15

def f(w):  # specific thrust per motor contribution (g), w = command*V/VREF
    w = np.clip(w, 0, None); return K1 * w + K2 * w * w
def fp(w): return K1 + 2 * K2 * np.clip(w, 0, None)

def predict(Jxx, Jyy, Jz_k, lag=0.020, tau=0.017, delay=0.010, airmode=True, use_alpha=True):
    s = V / VREF
    # torques the measured motion needed (motors lead alpha by ~lag)
    nl = int(lag / dt); a_lead = np.concatenate([al[nl:], np.repeat(al[-1:], nl, 0)]) if use_alpha else 0 * al
    out = np.zeros(len(tt)); ueff = np.zeros(len(tt))
    for i in range(len(tt)):
        u = u_cmd[i]
        for _ in range(4):
            # per-motor thrust (N) differential needed: roll tau = sum(-my*dT)? FRD: +roll from left-side (y<0) up
            sl = M * G / 4 * fp(u * s) * s       # N per unit command at this operating point
            tr, tp, ty = Jxx * a_lead[i, 0], Jyy * a_lead[i, 1], Jz_k * a_lead[i, 2]
            dT = (-my * tr / (4 * YA * YA)) + (mx * tp / (4 * XA * XA)) + spin * ty / 4
            d = dT / max(sl, 1e-3)
            rng = d.max() - d.min()
            if rng > 1: d = d / rng; un = 0.5
            elif airmode: un = np.clip(u_cmd[i], -d.min(), 1 - d.max())
            else: un = u_cmd[i]
            if abs(un - u) < 1e-4: u = un; break
            u = un
        c = np.clip(u + d, 0, 1)
        out[i] = f(c * s).mean(); ueff[i] = u
    # motor delay + PT1, then FC acc 25 Hz
    nd = int(delay / dt); out = np.concatenate([np.full(nd, out[0]), out[:-nd]])
    a = np.zeros_like(out); a[0] = out[0]
    for i in range(1, len(a)): a[i] = a[i - 1] + dt / tau * (out[i] - a[i - 1])
    fl = np.zeros_like(a); k = dt / (dt + 1 / (2 * np.pi * 25)); fl[0] = a[0]
    for i in range(1, len(a)): fl[i] = fl[i - 1] + k * (a[i] - fl[i - 1])
    return fl, ueff

def rms(p): return np.sqrt(np.mean((p[air] - meas[air]) ** 2))
if __name__ == "__main__":
    print(f"V {V:.2f}; measured airborne mean {meas[air].mean():.2f} g sd {meas[air].std():.2f}")
    print(f"alpha p50/p90 |rad/s^2| roll {np.percentile(abs(al[air,0]),50):.0f}/{np.percentile(abs(al[air,0]),90):.0f} pitch {np.percentile(abs(al[air,1]),50):.0f}/{np.percentile(abs(al[air,1]),90):.0f} yaw {np.percentile(abs(al[air,2]),50):.0f}/{np.percentile(abs(al[air,2]),90):.0f}")
    p0, _ = predict(0, 0, 0, airmode=False, use_alpha=False)
    print(f"no airmode (current sim model): mean {p0[air].mean():.2f} RMS {rms(p0):.3f}")
    # geometric prior: box-ish 5in quad with Jetson+battery along x
    for J in [(2.0e-3, 3.5e-3), (3.0e-3, 5.0e-3), (4.0e-3, 6.5e-3)]:
        p, ue = predict(J[0], J[1], 0.0)
        print(f"airmode, Jxx {J[0]:.1e} Jyy {J[1]:.1e}: mean {p[air].mean():.2f} RMS {rms(p):.3f}  mean u_eff {ue[air].mean():.2f} vs cmd {u_cmd[air].mean():.2f}")
    best = minimize(lambda x: rms(predict(abs(x[0]) * 1e-3, abs(x[1]) * 1e-3, 0.0)[0]), [3, 5], method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-4))
    Jb = abs(best.x) * 1e-3; p, ue = predict(Jb[0], Jb[1], 0.0)
    print(f"fitted Jxx {Jb[0]:.2e} Jyy {Jb[1]:.2e}: mean {p[air].mean():.2f} RMS {rms(p):.3f}")
    np.savez(f"{ROOT}/real_flight_tests/second_flight_20261202/thrust_identification/airmode_fit.npz", tt=tt, meas=meas, nominal=p0, airmode=p, u_cmd=u_cmd, u_eff=ue, J=Jb)
