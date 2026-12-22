# IEEE-CIS rebuild: agreed plan

Work stops for review after each phase. This records decisions made before the
later phases are built.

## Phase 1: data

Load, join and split, as described in [the data notes](ieee_cis_data.md).
Columns are read as `float32` or `category`.

## Phase 2: models

- Proxy customer: `card1`, `addr1`, and day minus `D1`. A row missing any part
  gets no shared history. The key is never a feature.
- Encoders, imputers and population statistics fit on training folds only.
  History features use strictly earlier rows and no fraud labels.
- `TransactionID` and raw `TransactionDT` are not inputs. No target encoding.
- Category lists are rebuilt from each training fold, and unseen values become
  unknown. The lists created at load time cover the whole file.
- The host lists `card1` to `card6`, `addr1`, `addr2` and `id_12` to `id_38`
  as categorical. Those loaded as `float32` need an explicit encoding choice.
- Compare rules, Logistic Regression, XGBoost and LightGBM with 3
  expanding-window folds and 7-day gaps. Trial budget: 8, 30 and 30.
- Model family and ablations are chosen by cross-validation inside train.
  History features stay if they add at least 0.01 PR-AUC.
- The ablation runs separately for the full and the serving model. The full
  model's result does not decide whether serving keeps `D1` and server history.
- Time one fit before the search. If the whole search would take more than two
  hours on the 8 GB Mac, stop and report it so it can run on a remote machine.
- Validation: earlier half for Platt calibration, later half for thresholds.
- The serving model has no `C`, `V` or `M` inputs, no `D` input except `D1`,
  and no hour of day. `D1` is read as "days since card first seen", which is an
  assumption.

## Phase 3: evaluation

Freeze the config, then run test once. Simulated assumptions:

| Assumption | Default | Range |
| --- | --- | --- |
| Review capacity | 5% | 1% to 5% |
| Cost per review | $5 | $1 to $10 |
| False decline cost | $25 | $10 to $100 |
| Fraud loss, times amount | 1.0 | 1.0 to 2.0 |
| Fraud caught in review | 80% | 70% to 100% |

### Rules fixed before the test period was scored

- The models are the ones fitted on train, with the Platt values and thresholds
  in `configs/ieee_selected.json`. Nothing is refitted on validation.
- Full and serving LightGBM are the results. Rules, Logistic Regression and
  XGBoost are reported for context and choose nothing.
- Sensitivity changes one assumption at a time. Thresholds for each value are
  picked on validation and saved in `configs/ieee_scenarios.json`.
- A proxy customer is "seen" if its key has a row in the train period. Rows with
  a missing key form a third group.
- Intervals come from 1,000 resamples of proxy customers, seed 42.
- `fraud-ieee-evaluate score` scores the test period and refuses to run twice.
- It runs on the Mac, not Kaggle: the thresholds came from Mac fits, and the run
  stops unless each model reproduces its validation scores.

## Phase 4: product

Move the API, reason codes, demo, Docker and CI to the serving model. Delete the
synthetic code and tests, keeping its reports in `docs/history/synthetic/`.

Done as follows. The server computes no history features. Reason codes come from
LightGBM's per-row contributions and are limited to `TransactionAmt`, `card4`,
`card6`, the two email domains, `DeviceType` and `DeviceInfo`. The model is saved
as LightGBM text plus JSON, so nothing is unpickled. The synthetic monitoring and
latency benchmark were removed with the pipeline they depended on.

## Phase 2 rules, fixed before any score

Folds are inside train. Fit on the first 40%, 60% and 80% of train rows and
score the next 20% each time, after dropping the first 7 days of that block.

The 8, 30 and 30 trial budget applies to the full model and again to the serving
model. Tree count is a searched parameter. Nothing early-stops.

The serving model has these 20 caller fields: `TransactionAmt`, `ProductCD`,
`card1` to `card6`, `addr1`, `addr2`, `dist1`, `dist2`, `P_emaildomain`,
`R_emaildomain`, `DeviceType`, `DeviceInfo`, `id_30`, `id_31`, `id_33` and `D1`.

History is limited to what a server can keep: prior count, prior mean amount,
amount divided by that mean, and seconds since the previous transaction.

Ablations reuse the parameters tuned with all columns, for the family with the
best cross-validation score.

- Full model: with and without history.
- Serving model: no `D1` or history; `D1` only; `D1` and history. History is
  kept if the third beats the first by 0.01 PR-AUC. The second shows how much
  of the gain is `D1` alone. If history fails that test but `D1` alone passes it
  against the first, only `D1` is kept.

The rules baseline scores a row by how many of these it meets: amount above the
fold's 95th percentile; amount over 3 times the prior mean; previous transaction
under an hour ago; no prior transaction; purchaser and recipient email domains
differ.

Validation results are reported and never used to choose a model. The earlier
half fits the calibrator, the later half the thresholds.

## Change after Phase 2 scores

The serving model keeps `D1` and drops the four history features. The rule above
would have kept them: `D1` and history beat neither by more than 0.01. This was
decided after seeing the cross-validation scores (0.299 with history, 0.297 with
`D1` only) and before the test period was scored. `serving_history` in
`configs/ieee_model.toml` records it. The server in Phase 4 therefore keeps no
per-customer state.

## Where Phase 2 runs

The full search was estimated at 2.5 hours on the 8 GB Mac, so it runs in a
private Kaggle script kernel: [`scripts/kaggle_phase2.py`](../scripts/kaggle_phase2.py),
with internet on and the `ieee-fraud-detection` competition attached. It runs
the same commands, trial budget, folds and columns under Python 3.13.7. Phase 3
refits from `configs/ieee_selected.json` and should run in the same environment.

The history change was applied without repeating the search: the Kaggle run's
fit results were copied into `data/processed/ieee-cis/fits/` and
`fraud-ieee-train run --allow-long` was rerun on the Mac, which refits only the
final models. Cross-validation numbers are therefore from Kaggle and validation
numbers from the Mac. The full LightGBM came out the same on both; full Logistic
Regression and XGBoost moved by up to 0.004 PR-AUC.
