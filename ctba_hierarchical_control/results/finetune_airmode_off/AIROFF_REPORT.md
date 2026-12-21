# Fine-tune for airmode off: result

source: hierarchy_control/logdir/ctba-team44up-20261118-042813/snapshots/step_000016000000

## Every point (100 flights each, g1 3 laps, seed 20000)

| step | g1 |
|---|---|
| reference (2M of the first fine-tune) | 45.0%, |da| 0.048, G1 within +-0.15 m 60% |
| 700,000 | 54.0%, |da| 0.047, G1 within +-0.15 m 70% |
| 1,200,000 | 48.0%, |da| 0.044, G1 within +-0.15 m 77% |
| 1,700,000 | 64.0%, |da| 0.046, G1 within +-0.15 m 68% |
| 2,200,000 | 55.0%, |da| 0.050, G1 within +-0.15 m 71% |
| 2,700,000 | 54.0%, |da| 0.049, G1 within +-0.15 m 71% |
| 3,200,000 | 47.0%, |da| 0.050, G1 within +-0.15 m 65% |
| 3,700,000 | 43.0%, |da| 0.047, G1 within +-0.15 m 60% |

stopped at 3,700,000: 47% then 43%, both 15+ points below the best 64%

## Final

winner: `hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000001700000` (step 1,700,000; snapshots/best)

- g1 3 laps, 300 flights, hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000001700000: 54.7%, |da| 0.045, G1 within +-0.15 m 66%
- g1 3 laps, 300 flights, hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000002200000: 52.3%, |da| 0.049, G1 within +-0.15 m 64%
- gs 3 laps (stress, airmode off): 32.0%, |da| 0.043, G1 within +-0.15 m 66%
- g1 3 laps --argmax: 62.0%, |da| 0.056, G1 within +-0.15 m 64%

Fly it only with AIRMODE off on the FC (`feature -AIRMODE`, no AIR mode on a switch).
Deploy with the usual export (deploy/export_policy.py) from snapshots/best.
