import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, pickle, numpy as np
sys.path[:0] = [f"{ROOT}/direct_motor_control"]
from skydreamer import track as T
trk = T.team44up_track(); POS = np.asarray(trk.pos); YAW = np.asarray(trk.yaw)
def Rg(y): c, s = np.cos(y), np.sin(y); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
for f in sys.argv[1:]:
    D = pickle.load(open(f, "rb")); H, rec = D["H"], D["rec"]
    fl = np.where(-H["p"][:, 0, 2] < 0.15)[0]
    print(f"\n=== {f}: floor launches {len(fl)}; G1 centre up {-POS[0,2]:.2f} m, opening +-0.60")
    A = H["a"][fl, :40]
    for k, nm in enumerate(["thr", "roll", "pitch", "yaw"]):
        print(f"  {nm:5s} mean over steps 0-9: {A[:, :10, k].mean():+.2f}  | 10-19: {A[:, 10:20, k].mean():+.2f} | 20-39: {A[:, 20:40, k].mean():+.2f}   |a|>0.9 share 0-19: {(np.abs(A[:, :20, k])>0.9).mean():.2f}")
    ups, vz, crash = [], [], 0
    for i in fl:
        t_end = rec[i].get("t", H["p"].shape[1] - 1)
        loc = np.array([Rg(YAW[0]) @ (p - POS[0]) for p in H["p"][i, :min(t_end, 150)]])
        cross = np.where((loc[:-1, 0] < 0) & (loc[1:, 0] >= 0))[0]
        vz.append(-H["v"][i, :min(t_end, 100), 2].min())
        if len(cross): ups.append(-loc[cross[0], 2])
        else: crash += 1
    ups = np.array(ups)
    print(f"  height vs G1 centre at the G1 plane: mean {ups.mean():+.2f} m, p10 {np.percentile(ups,10):+.2f}, p90 {np.percentile(ups,90):+.2f}, share in upper third (>+0.2) {(ups>0.2).mean():.2f}; no crossing {crash}")
    print(f"  max climb speed in first 1 s: median {np.median(vz):.1f} m/s, max {np.max(vz):.1f}")
    rpy = []
