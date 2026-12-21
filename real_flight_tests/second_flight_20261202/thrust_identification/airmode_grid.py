import numpy as np, itertools
from airmode_fit import *
s = V / VREF
def targets(Jxx, Jyy, airmode=True, lead=20):
    a_lead = np.concatenate([al[lead:], np.repeat(al[-1:], lead, 0)])
    tgt = np.zeros((len(tt), 4))
    for i in range(len(tt)):
        u = u_cmd[i]
        for _ in range(5):
            sl = M * G / 4 * fp(u * s) * s
            dT = (-my * Jxx * a_lead[i, 0] / (4 * YA * YA)) + (mx * Jyy * a_lead[i, 1] / (4 * XA * XA))
            d = dT / max(sl, 1e-3); rng = d.max() - d.min()
            if rng > 1: d = d / rng; un = 0.5
            elif airmode: un = np.clip(u_cmd[i], -d.min(), 1 - d.max())
            else: un = u_cmd[i]
            if abs(un - u) < 1e-4: u = un; break
            u = un
        tgt[i] = np.clip(u + d, 0, 1)
    return tgt
def respond(tgt, tu, td, delay):
    nd = int(delay / dt); tgt = np.concatenate([np.repeat(tgt[:1], nd, 0), tgt[:len(tgt) - nd]]) if nd else tgt
    c = np.zeros_like(tgt); c[0] = tgt[0]
    for i in range(1, len(tt)):
        e = tgt[i] - c[i - 1]; c[i] = c[i - 1] + dt / np.where(e > 0, tu, td) * e
    out = f(c * s).mean(1)
    fl = np.zeros_like(out); k = dt / (dt + 1 / (2 * np.pi * 25)); fl[0] = out[0]
    for i in range(1, len(out)): fl[i] = fl[i - 1] + k * (out[i] - fl[i - 1])
    return fl
res = []
for am, (Jx, Jy) in itertools.product((False, True), [(2e-3, 3.5e-3), (3e-3, 5e-3), (4e-3, 6.5e-3)]):
    T = targets(Jx, Jy, am)
    for tu, td, de in itertools.product((0.017, 0.03, 0.05, 0.08), (0.017, 0.03, 0.05, 0.08, 0.12), (0.0, 0.01, 0.02, 0.03, 0.04, 0.06)):
        p = respond(T, tu, td, de); res.append((rms(p), am, Jx, Jy, tu, td, de, p[air].mean(), p[air].std()))
res.sort(key=lambda r: r[0])
for am in (False, True):
    print("airmode", am)
    for r in [r for r in res if r[1] == am][:5]:
        print(f"  RMS {r[0]:.3f} J ({r[2]:.0e},{r[3]:.1e}) tau_up {r[4]*1e3:.0f} tau_dn {r[5]*1e3:.0f} delay {r[6]*1e3:.0f} ms  mean {r[7]:.2f} sd {r[8]:.2f}")
    # same but restricting to identified motor lag (tau 17-30, symmetric)
    sub = [r for r in res if r[1] == am and r[4] <= 0.03 and r[5] <= 0.03]
    r = sub[0]; print(f"  [motor lag as identified, tau<=30 ms] RMS {r[0]:.3f} J ({r[2]:.0e},{r[3]:.1e}) tau {r[4]*1e3:.0f}/{r[5]*1e3:.0f} delay {r[6]*1e3:.0f}  mean {r[7]:.2f}")
