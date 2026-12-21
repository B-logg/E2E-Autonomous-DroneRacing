"""Figures for the 2nd real flight vs simulator analysis (analysis/*.png, analysis/masks_real_vs_sim.mp4)."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import pickle, json, collections, subprocess, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, f"{ROOT}/ctba_hierarchical_control")
from ctba import params as P

OUT = f"{ROOT}/real_flight_tests/second_flight_20261202/analysis"
R = np.load(f"{OUT}/results.npz", allow_pickle=True)
real, B, C, D = R["real"], R["B"], R["C"], R["D"]
REP = pickle.load(open(f"{OUT}/reproduce.pkl", "rb"))
REC = pickle.load(open(f"{ROOT}/real_flight_tests/second_flight_20261202/rec.pkl", "rb"))
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
CR, CS, CB, CO, GR = "#1F2328", "#2F6FDB", "#D9480F", "#2B8A3E", "#8C96A3"
t_r = np.array([s["t"] for s in real]) - real[0]["t"]; n = len(real)
Areal = np.array([s["action"] for s in real]); Bact = np.array([[r["action"] for r in b] for b in B])
names = ["Throttle", "Roll", "Pitch", "Yaw rate"]

# 1 actions ------------------------------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
c0 = np.array([r["action"] for r in C[0][:n]]); tc = np.arange(len(c0)) * 0.01
for i in range(4):
    a = ax[i]
    a.fill_between(t_r, Bact[:, :, i].min(0), Bact[:, :, i].max(0), color=CB, alpha=0.15, lw=0, label="policy on REAL obs, 20 latent seeds (range)")
    a.plot(t_r, Areal[:, i], color=CR, lw=1.8, label="real flight (logged)")
    a.plot(tc, c0[:, i], color=CS, lw=1.3, label="simulator closed loop, same start")
    a.set_ylabel(names[i]); a.set_ylim(-1.1, 1.1); a.axvline(0.82, color="#C92A2A", ls=":", lw=1)
ax[0].legend(loc="lower right", fontsize=9, ncol=3, frameon=False); ax[0].text(0.83, 0.85, "impact", color="#C92A2A", fontsize=9)
ax[-1].set_xlabel("time since policy start (s)")
fig.suptitle("Policy actions: real flight vs. the same policy on the same observations vs. the simulator", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/01_actions.png", dpi=150); plt.close(fig)

# 2 observations: real vs sim with the SAME commands (open loop) -------------------------------------------
fig, ax = plt.subplots(3, 3, figsize=(13, 8), sharex=True)
tD = np.array([r["t"] for r in D])
obs = [("rates", np.degrees, ["roll rate (deg/s)", "pitch rate (deg/s)", "yaw rate (deg/s)"]),
       ("acc", lambda x: x, ["acc x (g)", "acc y (g)", "acc z (g, FRD)"]),
       ("att", np.degrees, ["FC roll (deg)", "FC pitch (deg)", None])]
for r_, (k, f, labs) in enumerate(obs):
    for c_ in range(3):
        a = ax[r_, c_]
        if labs[c_] is None:
            a.axis("off"); continue
        a.plot(t_r, f(np.array([s[k][c_] for s in real])), color=CR, lw=1.6, label="real")
        a.plot(tD, f(np.array([r[k][c_] for r in D])), color=CB, lw=1.3, label="sim, same commands")
        a.set_title(labs[c_], fontsize=11); a.axvline(0.82, color="#C92A2A", ls=":", lw=1)
ax[0, 0].legend(frameon=False, fontsize=9)
for a in ax[-1]: a.set_xlabel("time (s)")
fig.suptitle("Policy observations: real flight vs. simulator driven by the logged real commands (open loop, same start)", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/02_observations_open_loop.png", dpi=150); plt.close(fig)

# 3 thrust ----------------------------------------------------------------------------------------------
exec(open(f"{ROOT}/real_flight_tests/second_flight_20261202/thrustfit.py").read().split("def rms")[0])
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
ax[0].step(tt, thr, color=GR, where="post"); ax[0].set_ylabel("throttle cmd (0-1)")
ax[1].plot(tt, meas, color=CR, lw=1.8, label="real (FC accelerometer)")
ax[1].plot(tt, sim(0.017, 0.010), color=CS, lw=1.2, label="simulator thrust model (tau 17 ms)")
ax[1].plot(tt, sim(0.10, 0.010, 1.0), color=CB, lw=1.6, label="fit to real: tau 100 ms + 1 g floor")
ax[1].axhline(1.0, color=GR, ls="--", lw=0.8); ax[1].set_ylabel("body-z specific force (g)"); ax[1].set_xlabel("time (s)")
ax[1].legend(frameon=False, fontsize=9); ax[1].axvline(0.82, color="#C92A2A", ls=":")
fig.suptitle("Collective thrust: the real drone keeps ~1.6 g while the policy pulses the throttle; the simulator drops to ~0 g", fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/03_thrust_model.png", dpi=150); plt.close(fig)

# 4 trajectories (side view) -------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for lab, col in [("nominal sim", CS), ("real-fitted thrust (tau 100 ms + 1 g floor)", CB)]:
    for k, (rec, tc_, pg, g) in enumerate(REP[lab]):
        x, z = [], []
        for r in rec:
            if r["t"] > 1.0 or (x and r["p_g"][0] < x[-1] - 0.5): break
            x.append(r["p_g"][0]); z.append(r["alt"])
        ax[0].plot(x, z, color=col, alpha=0.6, lw=1.2, label=lab if k == 0 else None)
pw = np.array([[r["dec"]["info_p_g"] for r in b] for b in B]).mean(0)
ax[0].plot(pw[:83, 0], -pw[:83, 2] + 1.25, color=CO, lw=2.2, ls="--", label="REAL flight as the world model decoded it")
xD = [r["info"]["info_p_g"][0] for r in D]; zD = [-r["info"]["info_p_w"][2] for r in D]
ax[0].plot(xD, zD, color=GR, lw=2, label="sim driven by the logged real commands")
for zz, lw in [(1.25 - 0.6, 3), (1.25 + 0.6, 3)]: ax[0].plot([0, 0], [zz - 0.15 if zz < 1.25 else zz, zz + 0.15 if zz > 1.25 else zz], color="#C92A2A", lw=6)
ax[0].plot([0, 0], [0, 1.25 - 0.75], color="#C92A2A", lw=2); ax[0].text(0.05, 2.05, "G1 frame", color="#C92A2A")
ax[0].scatter([0], [1.93], marker="*", s=250, color="#C92A2A", zorder=5, label="real impact (top bar, t=0.82 s)")
ax[0].set_xlim(-2.4, 0.8); ax[0].set_ylim(0, 3.4); ax[0].axhline(3.5, color="k")
ax[0].set_xlabel("distance to G1 plane (m)"); ax[0].set_ylabel("altitude (m)"); ax[0].legend(fontsize=8, frameon=False, loc="upper left")
ax[0].set_title("Side view, first 1 s from the fitted take-off pose")
# outcome bars
cnt = {lab: collections.Counter({0: "flying", 1: "gate", 2: "floor", 4: "ceiling"}[tc_] for rec, tc_, pg, g in REP[lab]) for lab in REP}
cats = ["flying", "gate", "floor", "ceiling"]; w = 0.35
for i, (lab, col) in enumerate([("nominal sim", CS), ("real-fitted thrust (tau 100 ms + 1 g floor)", CB)]):
    ax[1].bar(np.arange(4) + (i - 0.5) * w, [cnt[lab][c] for c in cats], w, color=col, label=lab)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["still flying at 1.5 s", "gate crash", "floor (take-off)", "ceiling"])
ax[1].set_ylabel("flights out of 12"); ax[1].legend(frameon=False, fontsize=9); ax[1].set_title("Outcome from the same start (12 latent seeds)")
fig.tight_layout(); fig.savefig(f"{OUT}/04_trajectories_outcomes.png", dpi=150); plt.close(fig)

# 5 world model on real data ----------------------------------------------------------------------------------
def dm(key, src): return np.array([[r["dec"][key] for r in x[:n]] for x in src]).mean(0)
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
pgB = dm("info_p_g", B); pgC = np.array([[r["dec"]["info_p_g"] for r in c[:n]] for c in C if len(c) >= n]).mean(0)
tgC = np.array([[r["info"]["info_p_g"] for r in c[:n]] for c in C if len(c) >= n]).mean(0)
for i, lab in enumerate(["x to G1 plane (m)", "lateral y (m)", "z rel. centre (m, NED +down)"]):
    ax[0, 0].plot(t_r, pgB[:, i], lw=2, label=f"real: decoded {lab}")
ax[0, 0].axhline(-0.6, color="#C92A2A", ls=":"); ax[0, 0].text(0.02, -0.68, "top bar (z = -0.6)", color="#C92A2A", fontsize=9)
ax[0, 0].set_title("World model's estimate of the real drone's position relative to G1"); ax[0, 0].legend(fontsize=8, frameon=False); ax[0, 0].set_xlabel("time (s)")
ax[0, 1].plot(t_r, dm("info_thrust", B)[:, 0], color=CB, lw=2, label="real: decoded thrust (g)")
ax[0, 1].plot(t_r, -np.array([s["acc"][2] for s in real]), color=CR, lw=1.2, label="real: measured body-z accel (g)")
ax[0, 1].plot(np.arange(n) * 0.01, np.array([[r["info"]["info_thrust"][0] for r in c[:n]] for c in C if len(c) >= n]).mean(0), color=CS, lw=1.2, label="sim closed loop: true thrust (g)")
ax[0, 1].legend(fontsize=8, frameon=False); ax[0, 1].set_title("Thrust"); ax[0, 1].set_xlabel("time (s)")
dyn = dm("info_dyn", B)[55:82].mean(0); dynC = np.array([[r["dec"]["info_dyn"] for r in c[:82]] for c in C if len(c) >= 82]).mean((0, 1))
idx = np.argsort(-np.abs(dyn))[:12]
ax[1, 0].barh(np.arange(12) + 0.2, dyn[idx], 0.4, color=CB, label="decoded on REAL flight")
ax[1, 0].barh(np.arange(12) - 0.2, dynC[idx], 0.4, color=CS, label="decoded in sim (nominal params, truth = 0)")
ax[1, 0].set_yticks(range(12)); ax[1, 0].set_yticklabels([P.PARAM_NAMES[i] for i in idx]); ax[1, 0].invert_yaxis()
for v in (-1, 1): ax[1, 0].axvline(v, color="#C92A2A", ls=":")
ax[1, 0].set_title("Dynamics the world model infers ([-1, 1] = training range)"); ax[1, 0].legend(fontsize=8, frameon=False)
eB = np.array([[r["ent"] for r in b] for b in B]).mean(0); eC = np.array([[r["ent"] for r in c[:n]] for c in C if len(c) >= n]).mean(0)
ax[1, 1].plot(t_r, eB, color=CR, lw=2, label="real observations"); ax[1, 1].plot(np.arange(n) * 0.01, eC, color=CS, lw=2, label="simulator")
ax[1, 1].set_ylim(0, 2.8); ax[1, 1].set_title("Posterior entropy per latent (nats; uniform = 2.77)"); ax[1, 1].legend(fontsize=9, frameon=False); ax[1, 1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(f"{OUT}/05_world_model_real.png", dpi=150); plt.close(fig)

# 6 jitter / sensitivity -------------------------------------------------------------------------------------------
def dd(a): return np.abs(np.diff(a, axis=0)).mean(0)
cl = np.mean([dd(np.array([r["action"] for r in c[:n]])) for c in C if len(c) >= n], 0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
w = 0.27; x = np.arange(4)
ax[0].bar(x - w, dd(Areal), w, color=CR, label="real flight"); ax[0].bar(x, dd(Bact[0]), w, color=CB, label="policy on real obs")
ax[0].bar(x + w, cl, w, color=CS, label="simulator closed loop")
ax[0].set_xticks(x); ax[0].set_xticklabels(names); ax[0].set_ylabel("mean |Δaction| per 10 ms step"); ax[0].legend(frameon=False, fontsize=9)
ax[0].set_title("Jitter is the same in the simulator: the policy is bang-bang")
ax[1].bar(x - 0.2, Bact.std(0).mean(0), 0.4, color=CR, label="real observations")
simsd = np.array([0.31, 0.37, 0.19, 0.13])
ax[1].bar(x + 0.2, simsd, 0.4, color=CS, label="sim observations")
ax[1].set_xticks(x); ax[1].set_xticklabels(names); ax[1].set_ylabel("action sd across 20 latent samples")
ax[1].set_title("Same observations, different latent sample -> different action"); ax[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/06_jitter_sensitivity.png", dpi=150); plt.close(fig)

# 7 evaluation failures by gate -------------------------------------------------------------------------------------
ev = json.load(open(f"{ROOT}/local_only/trained_weights/ctba_snapshots/step_000016000000/evaluation_ctba_3lap_s30k.json"))
byg = collections.Counter(["G1", "G2", "G3", "G4"][e["gates"] % 4] for e in ev if e["cause"] == 1)
fl = collections.Counter(e["gates"] // 4 + 1 for e in ev if not e["success"] and e["cause"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(list(byg.keys()), [byg[k] for k in byg], color=[CB if k == "G3" else GR for k in byg])
ax[0].set_title("16M, 600 flights: gate crashes by the gate being approached"); ax[0].set_ylabel("crashes")
ax[1].bar([f"lap {k}" for k in sorted(fl)][:3], [fl[k] for k in sorted(fl)][:3], color=GR)
ax[1].set_title("Failures by lap (flat: per-gate hazard, not drift)")
fig.tight_layout(); fig.savefig(f"{OUT}/07_eval_failures.png", dpi=150); plt.close(fig)

# 8 masks video: real vs sim(same commands) vs sim(closed loop) ------------------------------------------------------
import os
fr = f"{OUT}/_frames"; os.makedirs(fr, exist_ok=True)
for k in range(n):
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    for a, img, t in [(ax[0], real[k]["mask"], "real GateNet mask"), (ax[1], D[min(k, len(D) - 1)]["mask"], "sim, same commands"),
                      (ax[2], C[0][min(k, len(C[0]) - 1)]["mask"], "sim, closed loop")]:
        a.imshow(img, cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=10); a.axis("off")
    fig.suptitle(f"t = {t_r[k]:.2f} s   real action thr {Areal[k,0]:+.2f} roll {Areal[k,1]:+.2f} pitch {Areal[k,2]:+.2f}", fontsize=10)
    fig.savefig(f"{fr}/{k:03d}.png", dpi=90); plt.close(fig)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "20", "-i", f"{fr}/%03d.png", "-c:v", "h264_videotoolbox", "-b:v", "3M",
                "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", f"{OUT}/08_masks_real_vs_sim.mp4"], check=True)
print("figures done")
