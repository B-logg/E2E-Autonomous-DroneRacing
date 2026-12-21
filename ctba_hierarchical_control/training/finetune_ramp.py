#!/usr/bin/env python3
"""Fine-tune ramp from the A-stage policy (2026-12-04).

Why: the first real-flight fine-tune (training/finetune_real.py) improved through stage A
(f1 3 laps 56% at 1M -> 63% at 2M) and then broke in stage B, which changed everything at
once (full plant, 2.5x shaping, 2x actsmooth, wide launch and tilt, G3 and recent-failure
starts): at 4M the agent flew f1 at 11% and fe at 17-19% (2M: 23%), whichever single fe
condition was added (evaluation/diag_fe.py).  This run restarts from the 2M snapshot, keeps
every A setting, and moves only the conditions toward fe, in steps:

  segment   steps (cumulative)   task   conditions (ctba.tasks r1-r3; shaping, lr, actsmooth = A's)
  prefill   0     -> 0.2M        r1     train_ratio 0: the 2M policy fills a fresh replay
  R1        0.2M  -> 1.2M        r1     airmode 0.25-0.75, motor lag <= 60 ms, top 0.80-1.1
  R2        1.2M  -> 2.2M        r2     airmode 0.5-1, lag <= 80 ms, top 0.75-1.1, launch/tilt halfway
  R3        2.2M  -> 4.2M        r3     fe's conditions (airmode 1, lag <= 100 ms, top 0.7-1.1, ...)

Every 0.5M (0.7M, 1.2M, ... 4.2M): a snapshot, f1 3 laps and fe 3 laps (--eval-episodes, 100).
Guard: f1 is what the source flew well; if it falls GUARD_ONCE below the source's f1 at one
point, or GUARD_TWICE below at two points in a row, the run stops there (stage B's failure
would have been caught at its first evaluation).  The source itself is scored the same way
first, so every number compares like with like.

Final: the two best points by fe (the source included, so the result is never worse than
the start) are re-flown on fe 3 laps with --final-episodes; the higher wins.  The winner is
also flown on fs (stress) 3 laps and fe 3 laps --argmax.  -> RAMP_REPORT.md, snapshots/best.

--control (2026-12-05): the ramp stopped at its first point (0.7M: f1 66% -> 38%, fe 23% -> 8%)
although r1 is a small step from f1, and the training metrics showed the world model fitting
normally while the episode score fell from the first update.  The control repeats exactly the
same restart (2M snapshot, fresh replay, 0.2M prefill, A's flags) with f1's conditions unchanged:
CONTROL_POINTS, the same scoring and guard, no final.  f1 holding -> the conditions are the
cause even in small steps; f1 falling as well -> restarting from 2M on a fresh replay is.

    python training/finetune_ramp.py --source <2M snapshot of the first fine-tune> --logdir <new run>
        [--replay-size 2.5e6] [--eval-episodes 100] [--final-episodes 300] [--steps-scale 1]
        [--dry-run] [dreamerv3 flags...]
Re-running with the same --logdir resumes where it stopped.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import pickle
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from finetune_real import (COMMON, LR_AB, SMOOTH_A, MAIN, State, checkpoint_folder,  # noqa: E402
                           evaluate, fmt, snapshot_now, train_segment)

sys.path.insert(0, str(HERE))

FLAGS = COMMON + LR_AB + SMOOTH_A
PREFILL = 0.2e6
POINTS = [(0.7e6, "r1"), (1.2e6, "r1"), (1.7e6, "r2"), (2.2e6, "r2"),
          (2.7e6, "r3"), (3.2e6, "r3"), (3.7e6, "r3"), (4.2e6, "r3")]
CONTROL_POINTS = [(0.7e6, "f1"), (1.2e6, "f1")]
GUARD_ONCE = 0.20       # f1 drop vs the source that stops the run at once
GUARD_TWICE = 0.10      # f1 drop vs the source that stops it at two points in a row


def check_source(source: pathlib.Path) -> pathlib.Path:
    """The source must already carry the fine-tune's decoder heads (35 info_dyn columns):
    it is used as is -- its delay and thrust columns were learned in stage A."""
    from ctba import params as P
    ck = checkpoint_folder(source)
    data = pickle.loads((ck / "agent.pkl").read_bytes())
    widths = {v.shape[-1] for k, v in data["params"].items() if "info_dyn/pred" in k}
    if widths != {len(P.PARAM_NAMES)}:
        sys.exit(f"{ck}: info_dyn has {sorted(widths)} columns, the env {len(P.PARAM_NAMES)} -- "
                 "pass a snapshot of the first fine-tune (finetune_real.py), not the 16M curriculum agent")
    return ck


def guard_hit(f1_ref, f1s) -> str | None:
    if f1_ref is None or not f1s or f1s[-1] is None:
        return None
    if f1_ref - f1s[-1] >= GUARD_ONCE:
        return f"f1 {100 * f1s[-1]:.0f}% is {100 * GUARD_ONCE:.0f}+ points below the source's {100 * f1_ref:.0f}%"
    if len(f1s) >= 2 and f1s[-2] is not None and all(f1_ref - s >= GUARD_TWICE for s in f1s[-2:]):
        return (f"f1 {100 * f1s[-2]:.0f}% then {100 * f1s[-1]:.0f}%: {100 * GUARD_TWICE:.0f}+ points below "
                f"the source's {100 * f1_ref:.0f}% twice in a row")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=pathlib.Path, help="2M snapshot of the first fine-tune (first start only)")
    ap.add_argument("--logdir", required=True, type=pathlib.Path)
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--size", default="size12m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay-size", type=float, default=float(os.environ.get("CTBA_REPLAY_SIZE", 2.5e6)))
    ap.add_argument("--steps-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--final-episodes", type=int, default=300)
    ap.add_argument("--eval-seed", type=int, default=20000)
    ap.add_argument("--control", action="store_true",
                    help="f1 only (CONTROL_POINTS), no final: is the drop the conditions or the restart?")
    ap.add_argument("--dry-run", action="store_true")
    args, extra = ap.parse_known_args()
    if not MAIN.exists() and not args.dry_run:
        sys.exit(f"{MAIN} missing: run ./run.sh --setup first")
    logdir = args.logdir.expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    st = State(logdir)
    st.d.setdefault("points", [])
    sc, E, tag = args.steps_scale, args.eval_episodes, f"_n{args.eval_episodes}"
    if st.d.setdefault("control", args.control) != args.control:
        sys.exit(f"{logdir} was started {'with' if st.d['control'] else 'without'} --control: resume it the same way")
    points, pre_task = (CONTROL_POINTS, "f1") if args.control else (POINTS, "r1")

    def score(snap: pathlib.Path) -> dict:
        return dict(snapshot=str(snap), f1=evaluate(args, snap, "f1", 3, E, tag=tag),
                    fe=evaluate(args, snap, "fe", 3, E, tag=tag))

    # ---- the source: weights as they are, scored on the same tests
    first = None
    if not (logdir / "ckpt" / "latest").exists():
        if args.source is None and "source" not in st.d:
            sys.exit("first start needs --source <2M snapshot of the first fine-tune>")
        src = args.source.expanduser().resolve() if args.source else pathlib.Path(st.d["source"])
        first = check_source(src) if not args.dry_run else src
        st.d.setdefault("source", str(src))
        st.save()
    if "source_eval" not in st.d:
        src = pathlib.Path(st.d["source"])
        st.d["source_eval"] = score(src)
        st.save()
        s = st.d["source_eval"]
        st.note(f"source {src.name}: f1 3 laps {fmt(s['f1'])}; fe 3 laps {fmt(s['fe'])}")
    f1_ref = st.d["source_eval"]["f1"].get("success")

    # ---- prefill
    if "prefill" not in st.d["done"]:
        st.note(f"segment prefill: {pre_task} -> {PREFILL * sc:,.0f} steps (no updates)")
        rc = train_segment(args, extra, logdir, pre_task, PREFILL * sc, FLAGS + ["--run.train_ratio", "0"], first)
        if rc != 0:
            st.note(f"prefill exited {rc}; re-run the same command to resume")
            return rc
        st.d["done"].append("prefill")
        st.save()
    first = None

    # ---- R1-R3 in 0.5M chunks, each scored, guarded on f1
    done_steps = {p["step"] for p in st.d["points"]}
    for steps, task in points:
        if st.d.get("stopped"):
            break
        target = int(steps * sc)
        if target in done_steps:
            continue
        st.note(f"segment {task}: -> {target:,} steps")
        rc = train_segment(args, extra, logdir, task, target, FLAGS, None)
        if rc != 0:
            st.note(f"segment {task} exited {rc}; re-run the same command to resume")
            return rc
        snap = snapshot_now(logdir) if not args.dry_run else logdir
        r = score(snap)
        r.update(step=target, task=task)
        st.d["points"].append(r)
        st.save()
        st.note(f"{task} at {target:,}: f1 3 laps {fmt(r['f1'])}; fe 3 laps {fmt(r['fe'])}")
        why = guard_hit(f1_ref, [p["f1"].get("success") for p in st.d["points"]])
        if why:
            st.d["stopped"] = f"at {target:,}: {why}"
            st.note(f"GUARD: {st.d['stopped']} -- stopped; the final picks from what was scored")

    if args.control:
        st.note("control done: compare f1 with the source's above (no final)")
        return 0

    # ---- final: two best by fe (source included), re-flown on more flights
    if "final" not in st.d:
        cands = [dict(st.d["source_eval"], step=0, task="source")] + st.d["points"]
        ok = [c for c in cands if c["fe"].get("success") is not None]
        ok.sort(key=lambda c: (c["fe"]["success"], c["f1"].get("success") or 0.0), reverse=True)
        finals = []
        for c in ok[:2]:
            r = evaluate(args, pathlib.Path(c["snapshot"]), "fe", 3, args.final_episodes,
                         tag=f"_n{args.final_episodes}")
            finals.append(dict(c, fe_final=r))
        finals.sort(key=lambda c: (c["fe_final"].get("success") or 0.0), reverse=True)
        win = finals[0] if finals else cands[0]
        wdir = pathlib.Path(win["snapshot"])
        res = dict(winner=str(wdir), winner_step=win["step"], winner_task=win["task"],
                   fe_final={c["snapshot"]: c["fe_final"] for c in finals},
                   fs_3lap=evaluate(args, wdir, "fs", 3, E, tag=tag),
                   fe_3lap_argmax=evaluate(args, wdir, "fe", 3, E, tag=tag, argmax=True))
        st.d["final"] = res
        st.save()
        best = logdir / "snapshots" / "best"
        best.parent.mkdir(parents=True, exist_ok=True)
        if best.is_symlink() or best.exists():
            best.unlink()
        if not args.dry_run:
            best.symlink_to(wdir.resolve())
        write_report(logdir, st, args)
        st.note(f"done. winner {wdir} (snapshots/best); report: RAMP_REPORT.md")
    return 0


def write_report(logdir: pathlib.Path, st: State, args):
    d = st.d
    s = d["source_eval"]
    lines = ["# Fine-tune ramp: result", "", f"source: {d.get('source')}", "",
             f"## Every point ({args.eval_episodes} flights each, 3 laps, seed {args.eval_seed})", "",
             "| step | stage | f1 | fe |", "|---|---|---|---|",
             f"| source | - | {fmt(s['f1'])} | {fmt(s['fe'])} |"]
    for p in d["points"]:
        lines.append(f"| {p['step']:,} | {p['task']} | {fmt(p['f1'])} | {fmt(p['fe'])} |")
    if d.get("stopped"):
        lines.append(f"\nguard stop {d['stopped']}")
    f = d["final"]
    lines += ["", "## Final", "", f"winner: `{f['winner']}` (step {f['winner_step']:,}, {f['winner_task']}; snapshots/best)", ""]
    for snap, r in f["fe_final"].items():
        lines.append(f"- fe 3 laps, {r.get('episodes')} flights, {snap}: {fmt(r)}")
    lines += [f"- fs 3 laps (stress): {fmt(f['fs_3lap'])}", f"- fe 3 laps --argmax: {fmt(f['fe_3lap_argmax'])}", "",
              "Deploy with the usual export (onboard_deployment/export_policy.py) from snapshots/best.",
              "If fe --argmax beats fe, run the onboard policy with argmax latents.", ""]
    (logdir / "RAMP_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
