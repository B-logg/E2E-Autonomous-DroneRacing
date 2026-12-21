# Fine-tune ramp: result

source: hierarchy_control/logdir/ctba-real-team44up-20261203-005439/snapshots/step_000002000000

## Every point (100 flights each, 3 laps, seed 20000)

| step | stage | f1 | fe |
|---|---|---|---|
| source | - | 66.0%, |da| 0.045, G1 within +-0.15 m 71% | 23.0%, |da| 0.049, G1 within +-0.15 m 66% |
| 700,000 | r1 | 38.0%, |da| 0.054, G1 within +-0.15 m 71% | 8.0%, |da| 0.057, G1 within +-0.15 m 53% |

guard stop at 700,000: f1 38% is 20+ points below the source's 66%

## Final

winner: `hierarchy_control/logdir/ctba-real-team44up-20261203-005439/snapshots/step_000002000000` (step 0, source; snapshots/best)

- fe 3 laps, 300 flights, hierarchy_control/logdir/ctba-real-team44up-20261203-005439/snapshots/step_000002000000: 23.7%, |da| 0.050, G1 within +-0.15 m 61%
- fe 3 laps, 300 flights, hierarchy_control/logdir/ctba-ramp-team44up-20261204-171913/snapshots/step_000000700000: 9.7%, |da| 0.057, G1 within +-0.15 m 57%
- fs 3 laps (stress): 0.0%, |da| 0.049, G1 within +-0.15 m 49%
- fe 3 laps --argmax: 22.0%, |da| 0.058, G1 within +-0.15 m 66%

Deploy with the usual export (deploy/export_policy.py) from snapshots/best.
If fe --argmax beats fe, run the onboard policy with argmax latents.
