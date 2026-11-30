# Full-system test summary

Eight scripted sessions (S01 to S08) recorded with the app running on a real phone, by the two
held-out drivers (Vanessa: S01 to S04, Mahitha: S05 to S08). Neither driver was used for training.
Each session follows a written event script (mirror checks, eye closures, yawns, nods, gaze-aways,
PERCLOS build-up, phone, drinking, smoking, face touch, and stretches of normal driving).
The app's exported event logs were matched to the scripts with `eval/match_events.py`.

| Session | Driver | Condition | Mode |
|---|---|---|---|
| S01 | Vanessa | day, no glasses | Full (rules + Model A) |
| S02 | Vanessa | day, clear glasses | Full |
| S03 | Vanessa | night, no glasses | Full |
| S04 | Vanessa | night, sunglasses | Full |
| S05 | Mahitha | day, sunglasses | Rules only (Model A not run) |
| S06 | Mahitha | day, no glasses | Rules only |
| S07 | Mahitha | night, no glasses | Rules only |
| S08 | Mahitha | night, sunglasses | Rules only |

The cloud verifier (Model B) was not reachable during these sessions, so every alert used the
on-device message. Gemini is evaluated separately on its 51-event test set (`results/gemini/`).

## Headline numbers

| Metric | Result |
|---|---|
| Drowsiness events caught (yawn, nod, PERCLOS, long eye closure) | **15 / 24** |
| Yawns | **6 / 6** |
| Gaze-away | **5 / 6** |
| Nods | 4 / 6 |
| PERCLOS build-up | 4 / 6 |
| Long eye closure | 1 / 6 |
| Mirror checks correctly ignored (no alert) | **8 / 8** |
| Drowsiness alerts that fell inside a scripted drowsiness window | 28 / 39 (0.72) |
| Median detection delay (caught events) | **2.3 s** |
| Frame rate (median, p10 to p90) | 18.8 fps (18.1 to 36.1) |
| Activity events caught (S01 to S04, Model A on) | 1 / 11 |
| False alarms in scripted normal-driving stretches | 18 in S01 to S04 (14 from Model A); **0 in S05 to S08** |

Overall recall over all 54 scripted alert events is 21 / 54. Thirteen of those were activity
events in S05 to S08 where Model A was not running (`not_run`); excluding them, recall is 21 / 41.

## Where misses come from

`failure_sources.png` breaks the 33 misses down by stage:

| Stage | Count | Meaning |
|---|---|---|
| not_run | 13 | Model A was off in S05 to S08, so activities could not be detected |
| wrong_class | 10 | Model A ran but predicted another activity |
| unknown | 8 | no alert for that event; 4 are long eye closures, and 5 of the 8 are in the night-with-sunglasses sessions |
| rule_threshold | 2 | the signal moved, but stayed just under the threshold |

By condition, recall was highest in daylight with clear glasses (4 / 7) and lowest at night with
sunglasses (1 / 13), where the eyes are not visible and eye-based alerts pause by design
(`by_condition.csv`). Mount A and mount B performed about the same (0.38 vs 0.36).

## What we changed or learned

* Drowsiness rules transfer well to new drivers: yawns, gaze and nods work out of the box with
  per-driver calibration, and mirror checks never trigger an alert.
* Model A is the main source of false alarms and misses on new drivers (test accuracy 0.40),
  which is why activity alerts stay at Level 1 and never escalate on their own.
* Long eye closure is the weakest rule; when Model A raised an activity alert at the same
  moment, the eye-closure alert did not appear. With sunglasses at night the app reports
  "eye tracking limited" instead of guessing.

## Files

| File | Content |
|---|---|
| `matched_events.csv` | every scripted event with detected / delay / failed stage |
| `classified_alerts.csv` | every alert the app raised, matched to the script window it fell in |
| `by_condition.csv` | recall by lighting/eyewear condition and by phone mount |
| `failure_sources.png` | misses by failure stage |
| `test_cases.md` | the 15 system test cases with expected and observed behaviour |

Scripts: `eval/match_events.py`, `eval/calculate_delay.py`, `eval/calculate_fps.py`,
`eval/calculate_precision.py`, `eval/failure_sources.py`.
