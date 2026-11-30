# System test cases

Each case was acted out in the scripted sessions S01 to S08 (two held-out drivers, four lighting
and eyewear conditions, two phone mounts). "Result" counts the scripted events the app handled
as expected. Data: `matched_events.csv`, `classified_alerts.csv`, `by_condition.csv`.

| # | Test case | Expected behaviour | Result | Notes |
|---|---|---|---|---|
| 1 | Yawn | Level 1 voice alert | **6 / 6** | caught in every condition |
| 2 | Gaze away from the road (> 2 s) | Level 1 "eyes back on the road" | **5 / 6** | one miss at night with sunglasses |
| 3 | Mirror check (about 1 s) | No alert | **8 / 8** | the gaze guard ignores short glances |
| 4 | Head nod | Level 2 alert | 4 / 6 | both misses at night with sunglasses (one just under the pitch threshold) |
| 5 | PERCLOS build-up (slow, heavy blinking) | Level 2 alert | 4 / 6 | both misses at night with sunglasses |
| 6 | Long eye closure (> 1 s) | Level 3 alarm + red flash | 1 / 6 | weakest rule; in S01 to S04 a competing Model A alert often appeared instead |
| 7 | Phone use | Level 1 activity alert | 0 / 2 run | 4 more not run (Model A off in S05 to S08) |
| 8 | Drinking from a cup | Level 1 activity alert | 1 / 3 run | 3 not run |
| 9 | Smoking pose | Level 1 activity alert | 0 / 3 run | 3 not run; predicted as another activity |
| 10 | Rubbing or touching the face | Level 1 activity alert | 0 / 3 run | 3 not run; predicted as another activity |
| 11 | Normal driving stretches | No alert | 0 false alarms in S05 to S08 | 18 in S01 to S04, 14 of them from Model A |
| 12 | Sunglasses | Eye alerts pause, "eye tracking limited" shown, head and hand checks continue | Works | night with sunglasses has the lowest recall (1 / 13) |
| 13 | Clear glasses, daylight | Normal operation | 4 / 7 recall | best condition |
| 14 | Phone mount position (A vs B) | Similar results | 0.38 vs 0.36 recall | mount does not matter much |
| 15 | Cloud unavailable | Every alert still fires with the on-device message | **139 / 139** alerts fired locally | Model B evaluated separately on 51 test events |

Median delay from event start to alert: 2.3 s. Median frame rate: 18.8 fps.
