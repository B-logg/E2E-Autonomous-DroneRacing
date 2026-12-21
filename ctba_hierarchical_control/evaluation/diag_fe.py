#!/usr/bin/env python3
"""Why does a checkpoint fail the fine-tune test `fe`?  Flies it like evaluation/evaluate.py
(every flight from the floor before G1, the stage's randomization) and, per flight, records
what was drawn -- motor lag up/down, top-end thrust, thrust scale, inertias, action/image
delay, camera tilt, launch distance/offset -- and where it ended: which gate it was
approaching, which lap, the cause, and the airframe's position in that gate's frame.

Prints the success rate by tercile of every drawn quantity (what the failures depend on),
failures by gate and lap, and where gate hits happen relative to the opening (above /
below / beside).  Writes diag_<stage>_<laps>lap<tag>.json (per flight) next to the checkpoint.

`--range name=lo,hi` (repeatable) narrows one parameter of the stage's profile, for an
ablation: e.g. `--range thrust_tau=0.017,0.04 --range thrust_tau_dn=0.017,0.04`.
`--launch d_lo,d_hi,y_half,yaw_half` and `--tilt lo,hi` replace the launch / camera tilt.

    python evaluation/diag_fe.py --logdir <snapshot> [--stage fe] [--laps 3] [--episodes 200]

Only reads the checkpoint; safe to run beside a training run (set
XLA_PYTHON_CLIENT_PREALLOCATE=false so it does not grab the GPU's memory).
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("hc_evaluate", HERE / "evaluation" / "evaluate.py")
hc_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc_eval)          # sets sys.path for dreamerv3 / ctba / skydreamer
sys.path.insert(0, str(HERE))

DRAWN = ("thrust_tau", "thrust_tau_dn", "thrust_top", "thrust_scale", "j_roll", "j_pitch")


def rollout(agent, ccfg, episodes, laps, seed, chunk=64):
    import jax
    import jax.numpy as jnp

    from ctba import env as E, params as P
    from skydreamer import hardware
    from ctba import airframe

    reset_b, step_b = E.batched(ccfg)
    tr = ccfg.base.track
    n = tr.n_gates
    with jax.transfer_guard("allow"):
        pos, yaw, vis = np.asarray(tr.pos), np.asarray(tr.yaw), np.asarray(tr.visible)
        inner_half = float(np.asarray(tr.inner)[0]) / 2
    gates_def = [(pos[g], float(yaw[g]), bool(vis[g])) for g in range(n)]
    pts = airframe.footprint()
    rot = [np.array([[np.cos(y), np.sin(y), 0.0], [-np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]]) for y in yaw]
    out = []
    with jax.transfer_guard("allow"):
        done = 0
        while done < episodes:
            b = min(chunk, episodes - done)
            st, obs = reset_b(jax.random.split(jax.random.key(seed + done), b))
            prm = {k: np.asarray(getattr(st.params, k)) for k in DRAWN}
            air = np.asarray(st.params.air_gain)
            adel, idel = np.asarray(st.act_delay), np.asarray(st.img_delay)
            tilt = np.degrees(np.asarray(st.c_e)[:, 1])
            p0 = np.asarray(st.s.p)
            carry = agent.init_policy(b)
            alive, finished = np.ones(b, bool), np.zeros(b, bool)
            steps = np.zeros(b, int)
            first = np.ones(b, bool)
            tp, tq = [], []
            for t in range(ccfg.base.max_steps):
                o = {k: (np.asarray(v).astype(np.uint8) if k == "mask" else np.asarray(v).astype(np.float32))
                     for k, v in obs.items() if not k.startswith("log/")}
                o.update(reward=np.zeros(b, np.float32), is_first=first.copy(),
                         is_last=np.zeros(b, bool), is_terminal=np.zeros(b, bool))
                carry, act, _ = agent.policy(carry, o, mode="eval")
                first[:] = False
                live = alive & ~finished
                st2, obs2, _, term, _ = step_b(st, jnp.asarray(np.asarray(act["action"], np.float32)))
                hold = jnp.asarray(~live)
                sel = lambda x, y: jnp.where(hold.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)  # noqa: E731
                st = jax.tree.map(sel, st, st2)
                obs = jax.tree.map(sel, obs, obs2)
                tp.append(np.asarray(st.s.p)); tq.append(np.asarray(st.s.q))
                gates = np.asarray(E.gates_passed(st))
                terminated = np.asarray(term) & live
                steps = np.where(live, t + 1, steps)
                finished |= live & ~terminated & (gates >= laps * n)
                alive &= ~terminated
                if (finished | ~alive).all():
                    break
            causes = np.asarray(st.term_cause)
            gates = np.asarray(E.gates_passed(st))
            tp, tq = np.stack(tp, 1), np.stack(tq, 1)
            for i in range(b):
                ok_phys, ev = hardware.check_flight(tp[i], tq[i], gates_def, int(steps[i]), P.CONTROL_DT,
                                                    opening=inner_half, points=pts)
                bad = [e for e in ev if not e[4]]
                g_next = int(gates[i]) % n
                end = tp[i, max(int(steps[i]) - 1, 0)]
                loc = rot[g_next] @ (end - pos[g_next])           # x along the gate normal, y right, z down
                l0 = rot[0] @ (p0[i] - pos[0])
                alt_max = float(-tp[i, :min(int(steps[i]), 150), 2].min())     # highest point, first 1.5 s
                out.append(dict(
                    success=bool(finished[i]) and ok_phys, sim_success=bool(finished[i]),
                    cause=hc_eval.CAUSES[int(causes[i])] if not finished[i] else "finished",
                    phys_fail=None if not bad else int(bad[0][1]),
                    gates=int(gates[i]), next_gate=g_next, lap=int(gates[i]) // n,
                    end_local=[float(loc[0]), float(loc[1]), float(-loc[2])],
                    duration=float(steps[i] * P.CONTROL_DT), alt_max_1p5s=alt_max,
                    act_delay=int(adel[i]), img_delay=int(idel[i]), tilt_deg=float(tilt[i]),
                    air_gain=float(air[i]), launch_d=float(-l0[0]), launch_y=float(l0[1]),
                    **{k: float(prm[k][i]) for k in DRAWN}))
            done += b
            print(f"  {done}/{episodes}", flush=True)
    return out, inner_half


def report(recs, inner_half):
    lines = []
    succ = np.array([r["success"] for r in recs], float)
    lines.append(f"{len(recs)} flights, success {100 * succ.mean():.1f}%")
    lines.append("\nsuccess by tercile of each drawn quantity (low / mid / high third; value ranges in brackets):")
    for k in DRAWN + ("act_delay", "img_delay", "tilt_deg", "launch_d", "launch_y"):
        v = np.array([r[k] for r in recs], float)
        if np.ptp(v) < 1e-9:
            continue
        if k.endswith("_delay"):
            row = "  ".join(f"{int(u)}: {100 * succ[v == u].mean():4.0f}% (n={int((v == u).sum())})"
                            for u in np.unique(v))
        else:
            edges = np.quantile(v, [0, 1 / 3, 2 / 3, 1])
            cells = []
            for j in range(3):
                m = (v >= edges[j]) & ((v <= edges[j + 1]) if j == 2 else (v < edges[j + 1]))
                cells.append(f"{100 * succ[m].mean():4.0f}% [{edges[j]:.3g}-{edges[j + 1]:.3g}]")
            row = "  ".join(cells)
        lines.append(f"  {k:14s} {row}")
    fails = [r for r in recs if not r["success"]]
    lines.append(f"\nfailures ({len(fails)}) by cause: {dict(collections.Counter(r['cause'] for r in fails))}")
    lines.append("failures by the gate being approached (lap 1 / 2 / 3):")
    by = collections.Counter((r["next_gate"], r["lap"]) for r in fails if r["cause"] != "finished")
    for g in sorted({g for g, _ in by}):
        lines.append(f"  G{g + 1}: " + "  ".join(f"lap{lp + 1} {by.get((g, lp), 0)}" for lp in range(3)))
    hits = [r for r in fails if r["cause"] == "hit a gate"]
    if hits:
        x = np.array([r["end_local"][0] for r in hits]); y = np.array([r["end_local"][1] for r in hits])
        z = np.array([r["end_local"][2] for r in hits])
        lines.append(f"\ngate hits ({len(hits)}), airframe position in that gate's frame at the end "
                     f"(opening half-width {inner_half:.2f} m):")
        lines.append(f"  along the normal x: before plane {int((x < 0).sum())}, after {int((x >= 0).sum())}, "
                     f"|x| median {np.median(np.abs(x)):.2f} m")
        lines.append(f"  above the opening {int((z > inner_half).sum())}, below {int((z < -inner_half).sum())}, "
                     f"beside {int(((np.abs(y) > inner_half) & (np.abs(z) <= inner_half)).sum())}, "
                     f"inside the opening's square {int(((np.abs(y) <= inner_half) & (np.abs(z) <= inner_half)).sum())}")
        lines.append(f"  height vs centre: median {np.median(z):+.2f} m, lateral |y| median {np.median(np.abs(y)):.2f} m")
        per_gate = collections.defaultdict(list)
        for r in hits:
            per_gate[r["next_gate"]].append(r["end_local"])
        for g in sorted(per_gate):
            a = np.array(per_gate[g])
            lines.append(f"  G{g + 1} ({len(a)}): x median {np.median(a[:, 0]):+.2f}, y median {np.median(a[:, 1]):+.2f}, "
                         f"height median {np.median(a[:, 2]):+.2f}")
    alt = np.array([r["alt_max_1p5s"] for r in recs])
    lines.append(f"\nhighest point in the first 1.5 s: median {np.median(alt):.2f} m, p90 {np.percentile(alt, 90):.2f} m")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", type=pathlib.Path, required=True)
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--stage", default="fe", choices=["fe", "fs", "f1", "f2", "r1", "r2", "r3", "g1", "gs", "h1", "h2", "g1r", "h3", "g1rn", "gsn"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--range", action="append", default=[], metavar="NAME=LO,HI")
    ap.add_argument("--launch", default=None, metavar="D_LO,D_HI,Y_HALF,YAW_HALF")
    ap.add_argument("--tilt", default=None, metavar="LO,HI")
    args = ap.parse_args()

    import jax
    from ctba import params as P, tasks
    from ctba.embodied import Ctba

    ccfg_probe = tasks.make_config(f"{args.stage}_{args.track}")
    for spec in args.range:
        name, val = spec.split("=")
        lo, hi = (float(x) for x in val.split(","))
        assert name in P.PARAM_NAMES, name
        P.PROFILES[ccfg_probe.profile] = {**P.PROFILES[ccfg_probe.profile], name: (lo, hi)}

    task = f"{args.stage}_{args.track}"
    env = Ctba(task)
    agent, cfg = hc_eval._sd_eval().build_agent(args.logdir, env)
    try:
        dev = jax.devices("cpu")[0]
    except RuntimeError:
        dev = jax.devices()[0]
    with jax.default_device(dev), jax.transfer_guard("allow"):
        ccfg = tasks.make_config(task, max_steps=cfg.env.ctba.max_steps)
        base = ccfg.base._replace(train_fraction=0.0)
        if args.launch:
            d_lo, d_hi, yh, yawh = (float(x) for x in args.launch.split(","))
            base = base._replace(launch=(d_lo, d_hi, yh, yawh, base.launch[4]))
        ccfg = ccfg._replace(base=base)
        if args.tilt:
            lo, hi = (float(x) for x in args.tilt.split(","))
            ccfg = ccfg._replace(camera=ccfg.camera._replace(tilt_range=(lo, hi)))
    recs, inner_half = rollout(agent, ccfg, args.episodes, args.laps, args.seed)
    head = (f"diag {args.logdir}  stage {args.stage}  {args.laps} lap(s)  seed {args.seed}  "
            f"ranges {args.range or '-'}  launch {args.launch or 'stage'}  tilt {args.tilt or 'stage'}")
    text = head + "\n" + report(recs, inner_half)
    print(text)
    name = f"diag_{args.stage}_{args.laps}lap{args.tag}"
    (args.logdir / f"{name}.txt").write_text(text + "\n")
    (args.logdir / f"{name}.json").write_text(json.dumps(recs) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
