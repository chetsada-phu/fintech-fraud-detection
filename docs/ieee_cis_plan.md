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

## Phase 4: product

Move the API, reason codes, demo, Docker and CI to the serving model. Delete the
synthetic code and tests, keeping its reports in `docs/history/synthetic/`.
