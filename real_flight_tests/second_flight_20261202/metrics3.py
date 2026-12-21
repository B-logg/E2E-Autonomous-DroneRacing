import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import numpy as np
R = np.load("analysis/results.npz", allow_pickle=True); B = R["B"]; C = R["C"]; real = R["real"]
import sys; sys.path.insert(0, f"{ROOT}/ctba_hierarchical_control")
from ctba import params as P
names = P.PARAM_NAMES
def dmean(key, b=B, n=96): return np.array([[r["dec"][key] for r in x[:n]] for x in b]).mean(0)
pw, pg, vw = dmean("info_p_w"), dmean("info_p_g"), dmean("info_v_w")
thr, acc, dyn, dly = dmean("info_thrust"), dmean("info_acc"), dmean("info_dyn"), dmean("info_delay")
print("WORLD MODEL ON REAL OBSERVATIONS (mean of 20 latent seeds)")
print(" t(s)  pos rel. G1 [x_to_plane, y, z(NED,+down)]   alt(m)   speed(m/s)   thrust est (g)   acc est (g)")
for k in [0, 10, 20, 30, 40, 50, 60, 70, 75, 80, 82, 85]:
    print(f" {real[k]['t']-real[0]['t']:.2f}  {pg[k].round(2)}   {-pw[k][2]:.2f}    {np.linalg.norm(vw[k]):.2f}        {thr[k][0]:.2f}          {acc[k].round(2)}")
print("\nreal measured acc (g, FRD) at the same steps:", [np.round(real[k]['acc'][2],2) for k in [20,40,60,80]])
# sim (closed loop seed 0) decode vs truth at similar times
c = C[0]
print("\nSIM closed loop seed0: decoded vs true")
for k in [10, 30, 50, 80]:
    r = c[k]; print(f" t={r['t']:.2f} dec p_g {r['dec']['info_p_g'].round(2)} true {r['info']['info_p_g'].round(2)} | dec thrust {r['dec']['info_thrust'][0]:.2f} true {r['info']['info_thrust'][0]:.2f}")
print("\nDYNAMICS / DELAY PARAMETERS the world model infers ([-1,1] over the training range)")
fin = dyn[60:82].mean(0)
for nm, v in zip(names, fin):
    if abs(v) > 0.4: print(f"   {nm:14s} {v:+.2f}  (range {P.RANGES[nm]})")
print("   delays [fps, action, image] ->", dly[60:82].mean(0).round(2))
csim = np.array([[r['dec']['info_dyn'] for r in x[:82]] for x in C if len(x) >= 82]).mean((0, 1))
print("   (same decode in sim from the fitted pose, nominal params; nonzero entries):", {n: round(float(v), 2) for n, v in zip(names, csim) if abs(v) > 0.4})
