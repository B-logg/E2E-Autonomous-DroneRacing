#!/usr/bin/env python3
"""Score a CTBA checkpoint in simulation on the real test: stage `ce` (the
whole airframe against the real opening), every flight launched from the floor
before G1, the plant randomized as in training.

Each flight is also checked after the fact with skydreamer.hardware.check_flight
on our CAD footprint (props, arms, shell, stands, camera): every point that
crosses a gate plane must do so inside the opening.  Success = the simulator's
own verdict AND that check, for `--laps` laps.

    python evaluation/evaluate.py --logdir <run> [--episodes 200] [--laps 1] [--track team44up]
                               [--stage ceg]   (ceg: masks through StochGAN, $STOCHGAN_WEIGHTS)
                               [--stage fe|fs|f1|f2]  (real-flight fine-tune: its test, stress test,
                                                       training stages; ctba.tasks)
                               [--argmax]      (posterior latent = its most likely class instead of
                                                a sample: the deploy-side option, FINETUNE_PLAN.md)

Besides success it reports how the policy flies (FINETUNE_PLAN.md targets): mean |a_t - a_{t-1}|
per action, the share of saturated outputs (|a| > 0.9), roll-sign flips per second, and where
floor launches cross G1's plane relative to its centre.  A machine-readable summary goes to
<name>_summary.json next to the text report.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
SKYDREAMER = pathlib.Path(os.environ.get("SKYDREAMER", HERE.parent / "direct_motor_control")).expanduser()
sys.path.insert(0, str(SKYDREAMER / "third_party" / "dreamerv3"))
sys.path.insert(0, str(HERE))

CAUSES = {0: "survived", 1: "hit a gate", 2: "hit the floor", 3: "diverged", 4: "wall or ceiling"}


def _sd_eval():
    spec = importlib.util.spec_from_file_location("sd_evaluate", SKYDREAMER / "evaluation" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rollout(agent, ccfg, episodes, laps, seed, chunk=64):
    import jax
    import jax.numpy as jnp

    from ctba import airframe, env as E, params as P
    from skydreamer import hardware

    reset_b, step_b = E.batched(ccfg)
    tr = ccfg.base.track
    n_gates = tr.n_gates
    with jax.transfer_guard("allow"):
        pos, yaw, vis = np.asarray(tr.pos), np.asarray(tr.yaw), np.asarray(tr.visible)
    gates_def = [(pos[g], float(yaw[g]), bool(vis[g])) for g in range(n_gates)]
    pts = airframe.footprint()
    with jax.transfer_guard("allow"):
        inner_half = float(np.asarray(tr.inner)[0]) / 2
    out = []
    with jax.transfer_guard("allow"):
        done_total = 0
        while done_total < episodes:
            b = min(chunk, episodes - done_total)
            st, obs = reset_b(jax.random.split(jax.random.key(seed + done_total), b))
            carry = agent.init_policy(b)
            alive, finished = np.ones(b, bool), np.zeros(b, bool)
            steps = np.zeros(b, int)
            vmax = np.zeros(b)
            first = np.ones(b, bool)
            tp, tq, ta, tl = [], [], [], []
            for t in range(ccfg.base.max_steps):
                o = {k: (np.asarray(v).astype(np.uint8) if k == "mask" else np.asarray(v).astype(np.float32))
                     for k, v in obs.items() if not k.startswith("log/")}
                o.update(reward=np.zeros(b, np.float32), is_first=first.copy(),
                         is_last=np.zeros(b, bool), is_terminal=np.zeros(b, bool))
                carry, act, _ = agent.policy(carry, o, mode="eval")
                first[:] = False
                a = jnp.asarray(np.asarray(act["action"], np.float32))
                live = alive & ~finished
                ta.append(np.clip(np.asarray(act["action"], np.float32), -1.0, 1.0)); tl.append(live.copy())
                st2, obs2, _, term, _ = step_b(st, a)
                hold = jnp.asarray(~live)
                sel = lambda x, y: jnp.where(hold.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)  # noqa: E731
                st = jax.tree.map(sel, st, st2)
                obs = jax.tree.map(sel, obs, obs2)
                p, q, v = np.asarray(st.s.p), np.asarray(st.s.q), np.asarray(st.s.v)
                tp.append(p); tq.append(q)
                gates = np.asarray(E.gates_passed(st))
                terminated = np.asarray(term) & live
                vmax = np.where(live, np.maximum(vmax, np.linalg.norm(v, axis=-1)), vmax)
                steps = np.where(live, t + 1, steps)
                finished |= live & ~terminated & (gates >= laps * n_gates)
                alive &= ~terminated
                if (finished | ~alive).all():
                    break
            causes = np.asarray(st.term_cause)
            gates = np.asarray(E.gates_passed(st))
            tp, tq = np.stack(tp, 1), np.stack(tq, 1)
            ta, tl = np.stack(ta, 1), np.stack(tl, 1)
            g1_rot = np.array([[np.cos(yaw[0]), np.sin(yaw[0]), 0.0], [-np.sin(yaw[0]), np.cos(yaw[0]), 0.0],
                               [0.0, 0.0, 1.0]])
            for i in range(b):
                n_live = int(tl[i].sum())
                acts = ta[i, :n_live]
                if n_live > 2:
                    da = np.abs(np.diff(acts, axis=0)).mean(0)
                    sat = (np.abs(acts) > 0.9).mean(0)
                    flips = float((np.diff(np.sign(acts[:, 1])) != 0).sum() / (n_live * P.CONTROL_DT))
                else:
                    da, sat, flips = np.zeros(4), np.zeros(4), 0.0
                loc = (tp[i, :max(n_live, 1)] - pos[0]) @ g1_rot.T     # G1 frame: x normal, y right, z down
                cross = np.flatnonzero((loc[:-1, 0] < 0.0) & (loc[1:, 0] >= 0.0))
                g1 = None if not len(cross) else dict(up=float(-loc[cross[0] + 1, 2]), lat=float(loc[cross[0] + 1, 1]))
                ok_phys, ev = hardware.check_flight(tp[i], tq[i], gates_def, int(steps[i]), P.CONTROL_DT,
                                                    opening=inner_half, points=pts)
                bad = [e for e in ev if not e[4]]
                out.append(dict(success=bool(finished[i]) and ok_phys, sim_success=bool(finished[i]),
                                cause=int(causes[i]), gates=int(gates[i]), duration=float(steps[i] * P.CONTROL_DT),
                                vmax=float(vmax[i]),
                                phys_fail=None if not bad else dict(gate=bad[0][1], off=bad[0][3]),
                                da=[float(x) for x in da], sat=[float(x) for x in sat], roll_flips_per_s=flips,
                                g1=g1))
            done_total += b
            print(f"  {done_total}/{episodes}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", type=pathlib.Path, required=True)
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stage", default="ce", choices=["ce", "ceg", "fe", "fs", "f1", "f2", "r1", "r2", "r3", "g1", "gs", "h1", "h2", "g1r", "h3", "g1rn", "gsn"],
                    help="ce: rendered masks (the curriculum's test); ceg: the same through StochGAN; "
                         "fe / fs: the real-flight fine-tune's test / stress test; f1 / f2: its training stages")
    ap.add_argument("--argmax", action="store_true",
                    help="posterior latents at their most likely class (no sampling) while flying")
    args = ap.parse_args()

    import jax
    from ctba import tasks
    from ctba.embodied import Ctba

    if args.argmax:
        from dreamerv3 import rssm as _rssm
        _orig_dist = _rssm.RSSM._dist

        def _argmax_dist(self, logits):
            out = _orig_dist(self, logits)
            out.sample = lambda seed, shape=(): out.pred()
            return out
        _rssm.RSSM._dist = _argmax_dist

    task = f"{args.stage}_{args.track}"
    env = Ctba(task)
    agent, cfg = _sd_eval().build_agent(args.logdir, env)
    # DreamerV3 pins jax_platforms to its `jax.platform` (cuda on the server), so the
    # cpu backend may not exist once the agent is built; the config is cheap anywhere.
    try:
        dev = jax.devices("cpu")[0]
    except RuntimeError:
        dev = jax.devices()[0]
    with jax.default_device(dev), jax.transfer_guard("allow"):
        ccfg = tasks.make_config(task, max_steps=cfg.env.ctba.max_steps)
        ccfg = ccfg._replace(base=ccfg.base._replace(train_fraction=0.0))   # every flight from the floor
    recs = rollout(agent, ccfg, args.episodes, args.laps, args.seed)

    n = len(recs)
    succ = np.mean([r["success"] for r in recs])
    sim = np.mean([r["sim_success"] for r in recs])
    causes = collections.Counter(CAUSES[r["cause"]] for r in recs if not r["sim_success"])
    phys = collections.Counter(f"G{r['phys_fail']['gate'] + 1}" for r in recs if r["phys_fail"])
    se = np.sqrt(succ * (1 - succ) / n)
    lines = [
        f"CTBA evaluation: {args.logdir}  task {task}  {args.laps} lap(s)  {n} flights (seed {args.seed})",
        f"  success (sim and airframe check): {100 * succ:.1f}% +- {100 * 1.96 * se:.1f}",
        f"  success in the simulator alone:   {100 * sim:.1f}%",
        f"  sim failures: {dict(causes)}",
        f"  airframe outside the opening at: {dict(phys)}",
        f"  gates passed mean {np.mean([r['gates'] for r in recs]):.1f}, top speed p50 "
        f"{np.median([r['vmax'] for r in recs]):.1f} m/s",
    ]
    da = np.array([r["da"] for r in recs]).mean(0)
    sat = np.array([r["sat"] for r in recs]).mean(0)
    flips = float(np.mean([r["roll_flips_per_s"] for r in recs]))
    g1 = np.array([r["g1"]["up"] for r in recs if r["g1"]])
    g1_line = (f"  G1 crossing height vs centre: mean {g1.mean():+.2f} m, |.| p90 {np.percentile(np.abs(g1), 90):.2f} m, "
               f"within +-0.15 m {100 * (np.abs(g1) <= 0.15).mean():.0f}%, upper third (> +0.2 m) "
               f"{100 * (g1 > 0.2).mean():.0f}%  ({len(g1)} crossings)") if len(g1) else "  G1 crossing: none"
    lines += [
        f"  mean |a_t - a_t-1| (thr, roll, pitch, yaw): {np.round(da, 3).tolist()}  (target <= 0.05)",
        f"  saturated |a| > 0.9 share: {np.round(sat, 2).tolist()},  roll sign flips {flips:.1f} /s",
        g1_line,
    ]
    text = "\n".join(lines)
    print(text)
    name = (f"evaluation_ctba_{args.laps}lap{'' if args.stage == 'ce' else '_' + args.stage}"
            f"{'_argmax' if args.argmax else ''}{args.tag}")
    (args.logdir / f"{name}.txt").write_text(text + "\n")
    (args.logdir / f"{name}.json").write_text(json.dumps(recs))
    summary = dict(logdir=str(args.logdir), stage=args.stage, laps=args.laps, episodes=n, seed=args.seed,
                   argmax=bool(args.argmax), success=float(succ), sim_success=float(sim),
                   causes=dict(causes), phys=dict(phys), da=da.tolist(), da_mean=float(da.mean()),
                   sat=sat.tolist(), roll_flips_per_s=flips,
                   g1_up_mean=float(g1.mean()) if len(g1) else None,
                   g1_within_015=float((np.abs(g1) <= 0.15).mean()) if len(g1) else None,
                   vmax_p50=float(np.median([r["vmax"] for r in recs])))
    (args.logdir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
