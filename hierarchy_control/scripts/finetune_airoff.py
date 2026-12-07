#!/usr/bin/env python3
"""Fine-tune from the 16M agent for the drone with Betaflight AIRMODE off (2026-12-05).

Why: every continuation of the first fine-tune's 2M agent degraded within 0.5M steps -- stage
B (f1 63% -> 11%), the ramp's r1 (66% -> 38%) and a control that changed no condition at all
(66% -> 45%) -- while the same settings started from the 16M agent had improved (stage A:
f1 56% at 1M, 63% at 2M).  Airmode was the largest single factor left: the 2M agent flew fe
25% with it and 52% without (scripts/diag_fe.py, 100 flights), and the 2nd real flight's crash
came from its thrust floor.  The FC's AIRMODE is switched off, so this run trains on:

  task g1 (ctba.tasks): fe's conditions (motor lag up to 100 ms, top 0.7-1.1, launch 1.5-2.6 m,
  camera tilt 25-40 deg, delays 1-3 / 4-8 steps) with the plain thrust map (air_gain 0), and
  stage A's settings (f1's shaping, lr 1e-5, actent 1e-4, actsmooth 0.02, batch length 256).

  segment   steps (cumulative)
  reference -                    the 2M agent of the first fine-tune scored on g1 (a candidate)
  prefill   0     -> 0.2M        train_ratio 0: the 16M agent (widened heads) fills the replay
  train     0.2M  -> 4.2M        one replay throughout; a snapshot + g1 3 laps every 0.5M

Stop: from the 4th point (2.2M) on, two points in a row STOP_DROP below the best so far end
the training (stage A peaked at 2M; nothing is gained by flying a run down further).
Final: the two best by g1 (the reference included) re-flown on g1 with --final-episodes; the
winner also on gs (stress, airmode off) and g1 --argmax.  -> AIROFF_REPORT.md, snapshots/best.

    python scripts/finetune_airoff.py --source <16M snapshot> --logdir <new run>
        [--ref <2M snapshot>] [--replay-size 2.5e6] [--eval-episodes 100] [--final-episodes 300]
        [--steps-scale 1] [--dry-run] [dreamerv3 flags...]
Re-running with the same --logdir resumes where it stopped.

2026-12-06 options (run.sh --finetune-floor):
  --train-stage h1   train on h1 = g1 with 60% floor launches (g1 starts 70% of its episodes
                     mid-air; the airoff run's 3.7M lost most on lap 1 after the floor launch).
                     Scoring stays on g1 (evaluations launch from the floor either way).
  --argmax           score every point and the final with argmax latents (how it will fly); the
                     winner's extra check is then the sampled policy.
  --until 2.7e6      last point (the airoff run peaked at 1.7M and stopped at 3.7M).
  The reference then defaults to the airoff run's winner (logdir/ctba-airoff-*/snapshots/best).

2026-12-07 (run.sh --finetune-delay): --train-stage h2 --score-stage g1r -- h1 and g1 with the
  image delay drawn from 5-7 steps (the real camera's) instead of 4-8.  The winner is also flown
  on g1 (4-8) for comparison with the earlier runs.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from finetune_real import (COMMON, LR_AB, SMOOTH_A, MAIN, State, evaluate, fmt,  # noqa: E402
                           prepare_weights, snapshot_now, train_segment)

TASK = "g1"
STRESS = "gs"
FLAGS = COMMON + LR_AB + SMOOTH_A
PREFILL = 0.2e6
POINTS = [0.7e6 + 0.5e6 * i for i in range(8)]      # 0.7M ... 4.2M
STOP_DROP = 0.15
MIN_POINTS = 4


def should_stop(scores) -> str | None:
    """Two points in a row STOP_DROP below the best so far, once MIN_POINTS are scored."""
    s = [x for x in scores if x is not None]
    if len(scores) < MIN_POINTS or len(s) < 3 or scores[-1] is None or scores[-2] is None:
        return None
    best = max(s)
    if all(best - x >= STOP_DROP for x in scores[-2:]):
        return (f"{100 * scores[-2]:.0f}% then {100 * scores[-1]:.0f}%, both {100 * STOP_DROP:.0f}+ points "
                f"below the best {100 * best:.0f}%")
    return None


def default_ref(logdir: pathlib.Path, train_stage: str = TASK) -> pathlib.Path | None:
    if train_stage == TASK:     # the airoff run: the first fine-tune's 2M agent
        hits = sorted(logdir.parent.glob("ctba-real-*/snapshots/step_000002000000"))
    else:                       # later runs: the airoff run's winner
        hits = sorted(h for h in logdir.parent.glob("ctba-airoff-*/snapshots/best") if h.exists())
    return hits[-1].resolve() if hits else None


def points(until: float) -> list:
    return [p for p in POINTS if p <= until + 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=pathlib.Path, help="16M snapshot (first start only)")
    ap.add_argument("--ref", type=pathlib.Path, help="2M snapshot of the first fine-tune (default: found next to --logdir)")
    ap.add_argument("--logdir", required=True, type=pathlib.Path)
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--size", default="size12m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay-size", type=float, default=float(os.environ.get("CTBA_REPLAY_SIZE", 2.5e6)))
    ap.add_argument("--steps-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--final-episodes", type=int, default=300)
    ap.add_argument("--eval-seed", type=int, default=20000)
    ap.add_argument("--train-stage", default=TASK, choices=[TASK, "h1", "h2"], help="stage trained on")
    ap.add_argument("--score-stage", default=TASK, choices=[TASK, "g1r"], help="stage every point is scored on")
    ap.add_argument("--argmax", action="store_true", help="score with argmax latents")
    ap.add_argument("--until", type=float, default=POINTS[-1], help="last point (steps)")
    ap.add_argument("--dry-run", action="store_true")
    args, extra = ap.parse_known_args()
    if not MAIN.exists() and not args.dry_run:
        sys.exit(f"{MAIN} missing: run ./run.sh --setup first")
    logdir = args.logdir.expanduser().resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    st = State(logdir)
    st.d.setdefault("points", [])
    for k, v in (("train_stage", args.train_stage), ("argmax", args.argmax), ("score_stage", args.score_stage)):
        if st.d.setdefault(k, v) != v:
            sys.exit(f"{logdir} was started with {k}={st.d[k]}; resume it with the same option")
    st.save()
    sc, E, tag, AM = args.steps_scale, args.eval_episodes, f"_n{args.eval_episodes}", args.argmax
    TRAIN, SCORE = args.train_stage, args.score_stage

    # ---- weights: the 16M agent with the fine-tune's decoder heads
    first = None
    if not (logdir / "ckpt" / "latest").exists():
        if args.source is None and "source" not in st.d:
            sys.exit("first start needs --source <16M snapshot>")
        src = args.source.expanduser().resolve() if args.source else pathlib.Path(st.d["source"])
        first = prepare_weights(src, logdir / "init_ckpt") if not args.dry_run else src
        st.d.setdefault("source", str(src))
        st.save()

    # ---- reference: the first fine-tune's 2M agent on the same test (it competes in the final)
    if "ref_eval" not in st.d:
        ref = args.ref.expanduser().resolve() if args.ref else default_ref(logdir, TRAIN)
        if ref is None:
            st.d["ref_eval"] = None
            st.note("no reference (2M snapshot) found; pass --ref to score it")
        else:
            st.d["ref_eval"] = dict(snapshot=str(ref), g1=evaluate(args, ref, SCORE, 3, E, tag=tag, argmax=AM))
            st.save()
            st.note(f"reference {ref}: {SCORE} 3 laps {fmt(st.d['ref_eval']['g1'])}")

    # ---- prefill
    if "prefill" not in st.d["done"]:
        st.note(f"segment prefill: {TRAIN} -> {PREFILL * sc:,.0f} steps (no updates)")
        rc = train_segment(args, extra, logdir, TRAIN, PREFILL * sc, FLAGS + ["--run.train_ratio", "0"], first)
        if rc != 0:
            st.note(f"prefill exited {rc}; re-run the same command to resume")
            return rc
        st.d["done"].append("prefill")
        st.save()

    # ---- training, scored every 0.5M
    done_steps = {p["step"] for p in st.d["points"]}
    for steps in points(args.until):
        if st.d.get("stopped"):
            break
        target = int(steps * sc)
        if target in done_steps:
            continue
        st.note(f"segment {TRAIN}: -> {target:,} steps")
        rc = train_segment(args, extra, logdir, TRAIN, target, FLAGS, None)
        if rc != 0:
            st.note(f"segment {TRAIN} exited {rc}; re-run the same command to resume")
            return rc
        snap = snapshot_now(logdir) if not args.dry_run else logdir
        r = dict(snapshot=str(snap), step=target, g1=evaluate(args, snap, SCORE, 3, E, tag=tag, argmax=AM))
        st.d["points"].append(r)
        st.save()
        st.note(f"{target:,}: {SCORE} 3 laps {fmt(r['g1'])}")
        why = should_stop([p["g1"].get("success") for p in st.d["points"]])
        if why:
            st.d["stopped"] = f"at {target:,}: {why}"
            st.note(f"STOP: {st.d['stopped']} -- the final picks from what was scored")

    # ---- final: two best by g1 (reference included), re-flown on more flights
    if "final" not in st.d:
        cands = ([dict(st.d["ref_eval"], step=None)] if st.d.get("ref_eval") else []) + st.d["points"]
        ok = [c for c in cands if c["g1"].get("success") is not None]
        ok.sort(key=lambda c: c["g1"]["success"], reverse=True)
        finals = []
        for c in ok[:2]:
            r = evaluate(args, pathlib.Path(c["snapshot"]), SCORE, 3, args.final_episodes,
                         tag=f"_n{args.final_episodes}", argmax=AM)
            finals.append(dict(c, g1_final=r))
        finals.sort(key=lambda c: (c["g1_final"].get("success") or 0.0), reverse=True)
        if not finals:
            st.note("no scored candidate: nothing to pick")
            return 1
        win = finals[0]
        wdir = pathlib.Path(win["snapshot"])
        st.d["final"] = dict(winner=str(wdir), winner_step=win["step"],
                             g1_final={c["snapshot"]: c["g1_final"] for c in finals},
                             gs_3lap=evaluate(args, wdir, STRESS, 3, E, tag=tag, argmax=AM),
                             g1_3lap_other=evaluate(args, wdir, SCORE, 3, E, tag=tag, argmax=not AM))
        if SCORE != TASK:
            st.d["final"]["g1_full"] = evaluate(args, wdir, TASK, 3, E, tag=tag, argmax=AM)
        st.save()
        best = logdir / "snapshots" / "best"
        best.parent.mkdir(parents=True, exist_ok=True)
        if best.is_symlink() or best.exists():
            best.unlink()
        if not args.dry_run:
            best.symlink_to(wdir.resolve())
        write_report(logdir, st, args)
        st.note(f"done. winner {wdir} (snapshots/best); report: AIROFF_REPORT.md")
    return 0


def write_report(logdir: pathlib.Path, st: State, args):
    d = st.d
    S = d.get("score_stage", TASK)
    am, other = ("argmax latents", "sampled latents") if d.get("argmax") else ("sampled latents", "argmax latents")
    lines = ["# Fine-tune for airmode off: result", "", f"source: {d.get('source')}",
             f"trained on: {d.get('train_stage', TASK)}; scored on {S} with {am}", "",
             f"## Every point ({args.eval_episodes} flights each, {S} 3 laps, seed {args.eval_seed})", "",
             f"| step | {S} |", "|---|---|"]
    if d.get("ref_eval"):
        lines.append(f"| reference ({d['ref_eval']['snapshot']}) | {fmt(d['ref_eval']['g1'])} |")
    for p in d["points"]:
        lines.append(f"| {p['step']:,} | {fmt(p['g1'])} |")
    if d.get("stopped"):
        lines.append(f"\nstopped {d['stopped']}")
    f = d["final"]
    step = "reference" if f["winner_step"] is None else f"step {f['winner_step']:,}"
    lines += ["", "## Final", "", f"winner: `{f['winner']}` ({step}; snapshots/best)", ""]
    for snap, r in f["g1_final"].items():
        lines.append(f"- {S} 3 laps, {r.get('episodes')} flights, {snap}: {fmt(r)}")
    lines += [f"- {STRESS} 3 laps (stress, airmode off): {fmt(f['gs_3lap'])}",
              f"- {S} 3 laps, {other}: {fmt(f.get('g1_3lap_other', f.get('g1_3lap_argmax')))}"]
    if f.get("g1_full"):
        lines.append(f"- {TASK} 3 laps (image delay 4-8), {am}: {fmt(f['g1_full'])}")
    lines += ["",
              "Fly it only with AIRMODE off on the FC (`feature -AIRMODE`, no AIR mode on a switch).",
              "Deploy with the usual export (deploy/export_policy.py) from snapshots/best.", ""]
    (logdir / "AIROFF_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
