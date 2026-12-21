#!/usr/bin/env python3
"""Fly a checkpoint with Betaflight's mixer as it works with AIRMODE off (2026-12-08); evaluation only.

The training plant with air_gain 0 (stages g1, h1, h2, g1r, gs) gives exactly the static thrust map
of the throttle, and the identified roll/pitch acceleration at any throttle.  Both come from logs
flown with AIRMODE on.  With AIRMODE off, Betaflight's mixer (mixer.c, applyMixerAdjustment, BF 4.4)
adds the roll/pitch mix to the throttle without moving the throttle (below half throttle) and clips
every motor to [0, 1].  At low throttle the motors that should slow down cannot, so:
  - the airframe keeps thrust while the attitude loop works hard: the motors that speed up are not
    balanced by the others (from zero throttle ~0.4 g at the 2nd flight's median roll acceleration,
    114 rad/s^2, ~1 g at its p90, 227 rad/s^2);
  - when the mix is clipped, less of the asked torque is produced (the roll/pitch acceleration is
    scaled by achieved / asked torque).
The mix is computed as params.airmode_thrust does (same motor layout, inertias, linearized slope;
that model matched the 2nd flight's 1.62 g with AIRMODE on), only without the throttle shift
(params.noair_thrust; the stages h3 / g1rn / gsn train and score with it directly).

This script replaces ctba.plant._substep in its own process, then runs evaluation/evaluate.py with the
same options and `_noair` added to the tag.  Training code and running trainings are untouched.

    python evaluation/diag_noair.py --logdir <snapshot> --stage g1r --laps 3 --episodes 300 --argmax --tag _n300
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("hc_evaluate", HERE / "evaluation" / "evaluate.py")
hc_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc_eval)          # sets sys.path for dreamerv3 / ctba / skydreamer
sys.path.insert(0, str(HERE))

from ctba import params as P, plant  # noqa: E402


noair_mix = P.noair_thrust          # the mixer (params.noair_thrust; stages h3 / g1rn / gsn train / score with it)
_PLANT_SUBSTEP = plant._substep
TRACED = [0]       # how often JAX traced the patched substep: 0 after a run = the patch was not used


def _substep_noair(s: plant.State, i, cmd, p: P.CtbaParams, d: plant.Disturbance, noair: bool = True) -> plant.State:
    """ctba.plant._substep with the AIRMODE-off mixer, whatever the stage says."""
    TRACED[0] += 1
    return _PLANT_SUBSTEP(s, i, cmd, p, d, True)


def main() -> int:
    plant._substep = _substep_noair
    argv = sys.argv[1:]
    if "--tag" in argv:
        i = argv.index("--tag")
        argv[i + 1] = "_noair" + argv[i + 1]
    else:
        argv += ["--tag", "_noair"]
    sys.argv = [sys.argv[0]] + argv
    print("plant: Betaflight mixer with AIRMODE off (evaluation/diag_noair.py)", flush=True)
    rc = hc_eval.main()
    if TRACED[0] == 0:
        print("ERROR: the patched substep was never traced; these results are the training plant's", flush=True)
        return 1
    print(f"patched substep traced {TRACED[0]} time(s)", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
