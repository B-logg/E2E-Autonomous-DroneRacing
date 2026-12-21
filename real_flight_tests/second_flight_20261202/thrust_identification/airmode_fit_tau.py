import numpy as np
from airmode_fit import *
def predict2(Jxx, Jyy, tau_up, tau_dn, delay=0.010, airmode=True):
    # target thrust per instant as in predict(), but asymmetric PT1 (spin-up / spin-down)
    s = V / VREF; nl = 20
    a_lead = np.concatenate([al[nl:], np.repeat(al[-1:], nl, 0)])
    tgt = np.zeros((len(tt), 4))
    for i in range(len(tt)):
        u = u_cmd[i]
        for _ in range(4):
            sl = M * G / 4 * fp(u * s) * s
            dT = (-my * Jxx * a_lead[i, 0] / (4 * YA * YA)) + (mx * Jyy * a_lead[i, 1] / (4 * XA * XA))
            d = dT / max(sl, 1e-3); rng = d.max() - d.min()
            if rng > 1: d = d / rng; un = 0.5
            elif airmode: un = np.clip(u_cmd[i], -d.min(), 1 - d.max())
            else: un = u_cmd[i]
            if abs(un - u) < 1e-4: u = un; break
            u = un
        tgt[i] = np.clip(u + d, 0, 1)
    nd = int(delay / dt); tgt = np.concatenate([np.repeat(tgt[:1], nd, 0), tgt[:-nd]])
    c = np.zeros_like(tgt); c[0] = tgt[0]
    for i in range(1, len(tt)):
        e = tgt[i] - c[i - 1]; tau = np.where(e > 0, tau_up, tau_dn)
        c[i] = c[i - 1] + dt / tau * e          # rotor speed ~ command, first order
    out = f(c * s).mean(1)
    fl = np.zeros_like(out); k = dt / (dt + 1 / (2 * np.pi * 25)); fl[0] = out[0]
    for i in range(1, len(out)): fl[i] = fl[i - 1] + k * (out[i] - fl[i - 1])
    return fl
print("airmode on/off x (tau_up, tau_dn) grid, J = (3e-3, 5e-3):")
res = []
for am in (False, True):
    for tu in (0.017, 0.03, 0.05):
        for td in (0.017, 0.03, 0.05, 0.08, 0.12, 0.2):
            p = predict2(3e-3, 5e-3, tu, td, airmode=am); res.append((rms(p), am, tu, td, p[air].mean(), p[air].std()))
for r in sorted(res)[:8]: print(f"  RMS {r[0]:.3f} airmode {r[1]} tau_up {r[2]*1e3:.0f} tau_dn {r[3]*1e3:.0f} ms  mean {r[4]:.2f} sd {r[5]:.2f}")
for am in (False,):
    best = sorted([r for r in res if not r[1]])[0]; print("best without airmode:", f"RMS {best[0]:.3f} tau_up {best[2]*1e3:.0f} tau_dn {best[3]*1e3:.0f} mean {best[4]:.2f}")
for J in [(2e-3, 3.5e-3), (4e-3, 6.5e-3)]:
    b = min((rms(predict2(J[0], J[1], tu, td)), tu, td) for tu in (0.017, 0.03, 0.05) for td in (0.03, 0.05, 0.08, 0.12))
    print("J", J, "best", f"RMS {b[0]:.3f} tau_up {b[1]*1e3:.0f} tau_dn {b[2]*1e3:.0f}")
