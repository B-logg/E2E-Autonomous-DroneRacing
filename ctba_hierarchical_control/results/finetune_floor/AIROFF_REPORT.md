# Fine-tune for airmode off: result

source: hierarchy_control/logdir/ctba-team44up-20261118-042813/snapshots/step_000016000000
trained on: h1; scored with argmax latents

## Every point (100 flights each, g1 3 laps, seed 20000)

| step | g1 |
|---|---|
| reference (hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000001700000) | 62.0%, |da| 0.056, G1 within +-0.15 m 64% |
| 700,000 | 40.0%, |da| 0.059, G1 within +-0.15 m 57% |
| 1,200,000 | 54.0%, |da| 0.052, G1 within +-0.15 m 69% |
| 1,700,000 | 57.0%, |da| 0.053, G1 within +-0.15 m 65% |
| 2,200,000 | 54.0%, |da| 0.054, G1 within +-0.15 m 65% |
| 2,700,000 | 61.0%, |da| 0.055, G1 within +-0.15 m 75% |
| 3,200,000 | 54.0%, |da| 0.059, G1 within +-0.15 m 69% |
| 3,700,000 | 48.0%, |da| 0.054, G1 within +-0.15 m 76% |
| 4,200,000 | 54.0%, |da| 0.056, G1 within +-0.15 m 67% |

## Final

winner: `hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000001700000` (reference; snapshots/best)

- g1 3 laps, 300 flights, hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000001700000: 60.7%, |da| 0.056, G1 within +-0.15 m 63%
- g1 3 laps, 300 flights, hierarchy_control/logdir/ctba-floor-team44up-20261206-122046/snapshots/step_000002700000: 56.3%, |da| 0.054, G1 within +-0.15 m 65%
- gs 3 laps (stress, airmode off): 51.0%, |da| 0.053, G1 within +-0.15 m 68%
- g1 3 laps, sampled latents: 64.0%, |da| 0.046, G1 within +-0.15 m 68%

Fly it only with AIRMODE off on the FC (`feature -AIRMODE`, no AIR mode on a switch).
Deploy with the usual export (deploy/export_policy.py) from snapshots/best.
