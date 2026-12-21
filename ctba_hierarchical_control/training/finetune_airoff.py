#!/usr/bin/env python3
"""Fine-tune from the 16M agent for the drone with Betaflight AIRMODE off (2026-12-05).

Why: every continuation of the first fine-tune's 2M agent degraded within 0.5M steps -- stage
B (f1 63% -> 11%), the ramp's r1 (66% -> 38%) and a control that changed no condition at all
(66% -> 45%) -- while the same settings started from the 16M agent had improved (stage A:
f1 56% at 1M, 63% at 2M).  Airmode was the largest single factor left: the 2M agent flew fe
25% with it and 52% without (evaluation/diag_fe.py, 100 flights), and the 2nd real flight's crash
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

    python training/finetune_airoff.py --source <16M snapshot> --logdir <new run>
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

2026-12-08 (run.sh --finetune-finish): --finish continues a finished run from its last checkpoint
  (same replay and task) with stage C's settings, lr 2e-6 and actent 3e-5 instead of 1e-5 / 1e-4:
  the airoff, floor and delay runs all swung 54-72% between points at lr 1e-5, while the earlier
  training runs gained most when they dropped to phase 3 (run 6: 33% -> 69%).  Scored every 0.25M
  up to --until; the stop rule as above.  Final: the run's winner (its final-episodes score is
  reused) against the two best new points, re-flown on --final-episodes.  The run's own results
  stay as they were; this adds finetune_real.json["finish"], FINISH_REPORT.md, snapshots/best_finish.

2026-12-08 (run.sh --finetune-noair): --noair continues the same way on h3 = h2 with Betaflight's mixer
  as it works with AIRMODE off (params.noair_thrust: thrust kept and torque lost where the mix clips at
  low throttle), at the run's lr 1e-5, scored on g1rn (g1r with that mixer).  The plain map hid it:
  the delay run's 1.7M agent flew g1r 67.7% and the same flights with the mixer 55.3%.  The run's
  winner is re-flown on g1rn for the final.  -> finetune_real.json["noair"], NOAIR_REPORT.md,
  snapshots/best_noair.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from finetune_real import (COMMON, LR_AB, LR_C, SMOOTH_A, MAIN, State, evaluate, fmt,  # noqa: E402
                           prepare_weights, snapshot_now, train_segment)

TASK = "g1"
STRESS = "gs"
FLAGS = COMMON + LR_AB + SMOOTH_A
# --finish (2026-12-08): FINETUNE_PLAN.md's stage C -- phase 3's learning rate and entropy, nothing
# else changed (same task, smoothness, replay) -- from where a finished run stopped
FLAGS_C = COMMON + LR_C + SMOOTH_A
FINISH_EVERY = 0.25e6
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


def finish_points(start: float, until: float, every: float = FINISH_EVERY) -> list:
    """Stage C's scoring points after `start` (steps), every `every`, up to `until`."""
    n = int((until - start) / every + 1e-6)
    return [start + every * (i + 1) for i in range(max(n, 0))]


def finish_should_stop(scores, best_before: float) -> str | None:
    """Two new points in a row STOP_DROP below the best so far (the run's own points included)."""
    s = [x for x in scores if x is not None]
    if len(scores) < 2 or scores[-1] is None or scores[-2] is None:
        return None
    best = max(s + [best_before])
    if all(best - x >= STOP_DROP for x in scores[-2:]):
        return (f"{100 * scores[-2]:.0f}% then {100 * scores[-1]:.0f}%, both {100 * STOP_DROP:.0f}+ points "
                f"below the best {100 * best:.0f}%")
    return None


# continuations of a finished run from its last checkpoint (same replay): what each one changes
VARIANTS = {
    "finish": dict(label="C", what="stage C: lr 2e-6, actent 3e-5", train=None, score=None, stress=STRESS,
                   flags=FLAGS_C, report="FINISH_REPORT.md", best="best_finish", run_best=True),
    # 2026-12-08: Betaflight's mixer as it works with AIRMODE off (ctba.tasks h3 / g1rn / gsn) at the
    # run's own lr; the run's winner is re-flown on the new test (its scores are the plain map's)
    "noair": dict(label="N", what="AIRMODE-off mixer (params.noair_thrust), lr 1e-5", train="h3",
                  score="g1rn", stress="gsn", flags=FLAGS, report="NOAIR_REPORT.md", best="best_noair",
                  run_best=False),
}


def finish(args, extra, logdir: pathlib.Path, st: State, kind: str = "finish") -> int:
    """Continue a finished run from its last checkpoint as VARIANTS[kind] says (module docstring)."""
    V = VARIANTS[kind]
    if "final" not in st.d or not (logdir / "ckpt" / "latest").exists():
        sys.exit(f"--{kind} continues a finished run; {logdir} has no final or no checkpoint")
    sc, E, tag, AM = args.steps_scale, args.eval_episodes, f"_n{args.eval_episodes}", st.d["argmax"]
    TRAIN, SCORE = V["train"] or st.d["train_stage"], V["score"] or st.d["score_stage"]
    earlier = [p["step"] for p in st.d["points"]] + [p["step"] for k in VARIANTS if k != kind
                                                     for p in st.d.get(k, {}).get("points", [])]
    if not args.dry_run and kind not in st.d:
        # where the checkpoint really is (another continuation may have trained past its last point)
        from snapshot_ckpt import latest_complete, read_step
        earlier.append(read_step(latest_complete(logdir / "ckpt")))
    f = st.d.setdefault(kind, dict(points=[], start=max(earlier), flags=" ".join(V["flags"]),
                                   train=TRAIN, score=SCORE))
    st.save()
    best_before = max(p["g1"].get("success") or 0.0 for p in st.d["points"]) if V["run_best"] else 0.0
    done_steps = {p["step"] for p in f["points"]}
    L = V["label"]
    for steps in finish_points(f["start"], args.until * sc, FINISH_EVERY * sc):
        if f.get("stopped"):
            break
        target = int(round(steps))
        if target in done_steps:
            continue
        st.note(f"segment {L} {TRAIN} ({V['what']}): -> {target:,} steps")
        rc = train_segment(args, extra, logdir, TRAIN, target, V["flags"], None)
        if rc != 0:
            st.note(f"segment {L} exited {rc}; re-run the same command to resume")
            return rc
        snap = snapshot_now(logdir) if not args.dry_run else logdir
        r = dict(snapshot=str(snap), step=target, g1=evaluate(args, snap, SCORE, 3, E, tag=tag, argmax=AM))
        f["points"].append(r)
        st.save()
        st.note(f"{L} {target:,}: {SCORE} 3 laps {fmt(r['g1'])}")
        why = finish_should_stop([p["g1"].get("success") for p in f["points"]], best_before)
        if why:
            f["stopped"] = f"at {target:,}: {why}"
            st.note(f"STOP {L}: {f['stopped']} -- the final picks from what was scored")
    st.save()

    if "final" not in f:
        prev = st.d["final"]
        win_prev = prev["winner"]
        if V["score"] is None:      # scored as the run was: its final score stands
            prev_r = prev["g1_final"][win_prev]
        else:
            prev_r = evaluate(args, pathlib.Path(win_prev), SCORE, 3, args.final_episodes,
                              tag=f"_n{args.final_episodes}", argmax=AM)
        cands = [dict(snapshot=win_prev, step=prev["winner_step"], g1_final=prev_r)]
        ok = [p for p in f["points"] if p["g1"].get("success") is not None]
        ok.sort(key=lambda c: c["g1"]["success"], reverse=True)
        for c in ok[:2]:
            r = evaluate(args, pathlib.Path(c["snapshot"]), SCORE, 3, args.final_episodes,
                         tag=f"_n{args.final_episodes}", argmax=AM)
            cands.append(dict(c, g1_final=r))
        cands.sort(key=lambda c: (c["g1_final"].get("success") or 0.0), reverse=True)
        win = cands[0]
        wdir = pathlib.Path(win["snapshot"])
        f["final"] = dict(winner=str(wdir), winner_step=win["step"], new=win["snapshot"] != win_prev,
                          g1_final={c["snapshot"]: c["g1_final"] for c in cands})
        if f["final"]["new"]:
            f["final"].update(gs_3lap=evaluate(args, wdir, V["stress"], 3, E, tag=tag, argmax=AM),
                              g1_3lap_other=evaluate(args, wdir, SCORE, 3, E, tag=tag, argmax=not AM))
            plain = st.d["score_stage"] if V["score"] else (TASK if SCORE != TASK else None)
            if plain:
                f["final"]["g1_full"] = dict(stage=plain, r=evaluate(args, wdir, plain, 3, E, tag=tag, argmax=AM))
        st.save()
        best = logdir / "snapshots" / V["best"]
        best.parent.mkdir(parents=True, exist_ok=True)
        if best.is_symlink() or best.exists():
            best.unlink()
        if not args.dry_run:
            best.symlink_to(wdir.resolve())
        write_finish_report(logdir, st, args, kind)
        st.note(f"done {L}. winner {wdir} (snapshots/{V['best']}); report: {V['report']}")
    return 0


def write_finish_report(logdir: pathlib.Path, st: State, args, kind: str = "finish"):
    V = VARIANTS[kind]
    d, f = st.d, st.d[kind]
    S, T = f.get("score", d.get("score_stage", TASK)), f.get("train", d.get("train_stage"))
    am, other = ("argmax latents", "sampled latents") if d.get("argmax") else ("sampled latents", "argmax latents")
    lines = [f"# {V['what']}, after the run's own final", "",
             f"continued from step {f['start']:,} (the run's last checkpoint, same replay), trained on {T}, "
             f"scored on {S} with {am}", f"flags: `{f.get('flags', '')}`", "",
             f"## Every point ({args.eval_episodes} flights each, 3 laps, seed {args.eval_seed})", "",
             "| step | stage | success |", "|---|---|---|"]
    for p in d["points"]:
        lines.append(f"| {p['step']:,} (the run) | {d.get('score_stage', TASK)} | {fmt(p['g1'])} |")
    for p in f["points"]:
        lines.append(f"| {p['step']:,} ({V['label']}) | {S} | {fmt(p['g1'])} |")
    if f.get("stopped"):
        lines.append(f"\nstopped {f['stopped']}")
    fin = f["final"]
    lines += ["", f"## Final ({S})", "",
              f"winner: `{fin['winner']}` (step {fin['winner_step']:,}; snapshots/{V['best']})"
              + ("" if fin["new"] else " -- the run's own winner stays best"), ""]
    for snap, r in fin["g1_final"].items():
        lines.append(f"- {S} 3 laps, {r.get('episodes')} flights, {snap}: {fmt(r)}")
    if fin["new"]:
        lines += [f"- {V['stress']} 3 laps (stress): {fmt(fin['gs_3lap'])}",
                  f"- {S} 3 laps, {other}: {fmt(fin['g1_3lap_other'])}"]
        if fin.get("g1_full"):
            lines.append(f"- {fin['g1_full']['stage']} 3 laps, {am}: {fmt(fin['g1_full']['r'])}")
    lines += ["", "Fly it only with AIRMODE off on the FC (`feature -AIRMODE`, no AIR mode on a switch).",
              f"Deploy with the usual export (onboard_deployment/export_policy.py) from snapshots/{V['best']}.", ""]
    (logdir / V["report"]).write_text("\n".join(lines))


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
    ap.add_argument("--finish", action="store_true",
                    help="continue a finished run with stage C's settings to --until (module docstring)")
    ap.add_argument("--noair", action="store_true",
                    help="continue a finished run on h3 (Betaflight's AIRMODE-off mixer) to --until, scored on g1rn")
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
    if args.finish and args.noair:
        sys.exit("--finish and --noair are separate continuations; pick one")
    if args.finish or args.noair:
        return finish(args, extra, logdir, st, "noair" if args.noair else "finish")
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
              "Deploy with the usual export (onboard_deployment/export_policy.py) from snapshots/best.", ""]
    (logdir / "AIROFF_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
