# Payment fraud risk decisioning

A portfolio project that scores a card-not-present payment and returns
`approve`, `review` or `decline`, trained on the IEEE-CIS Fraud Detection data
from Kaggle. It is not production-ready: the costs are simulated, the data is one
public data set, and nobody has operated it.

## Results

The test period was scored once, after the config was frozen. 99,546 rows,
fraud rate 3.44% (the PR-AUC of random ranking). Brackets are 95% bootstrap
intervals over proxy customers.

| LightGBM | Full (research only) | Serving (the API) |
| --- | --- | --- |
| PR-AUC | 0.512 (0.480 to 0.545) | 0.215 (0.193 to 0.240) |
| ROC-AUC | 0.897 | 0.831 |
| Recall, top 5% of scores | 55.3% | 37.0% |
| Precision, top 5% of scores | 38.0% | 25.4% |
| Review share at the frozen thresholds | 5.62% | 5.61% |
| Simulated cost per 1,000 ($5,174 approving all) | $2,943 | $4,120 |

- The serving model is clearly weaker than the full one. It uses 20 fields a
  caller could supply; the full model also uses the vendor's C, D, M and V
  columns.
- Both send more than the 5% review capacity on test, because the thresholds are
  fixed score cuts. The API does not enforce capacity.
- For proxy customers not seen in training, serving PR-AUC is 0.136 (fraud rate
  2.73%).

[Test report](docs/ieee_cis_test_report.md) ·
[model report](docs/ieee_cis_model_report.md) ·
[data notes and limitations](docs/ieee_cis_data.md) ·
[plan and rules](docs/ieee_cis_plan.md) ·
[architecture](docs/architecture.md)

## Set up

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[dev]"
```

## Try it without Kaggle data

This builds a model from made-up rows. It shows that the code runs; its scores
mean nothing.

```bash
python scripts/make_fixture_data.py /tmp/fraud-fixture
fraud-ieee-model --data-dir /tmp/fraud-fixture
uvicorn fraud_detection.serving.api:create_scored_app --factory
```

Open `http://127.0.0.1:8000/analyst-demo`.

## Reproduce on the real data

Accept the competition rules on Kaggle, then put `train_transaction.csv` and
`train_identity.csv` in `data/raw/ieee-cis/`. Data, scores and models are
ignored by Git and must not be committed.

```bash
fraud-ieee-data                # join and split report
fraud-ieee-train prepare       # fold matrices, test rows excluded
fraud-ieee-train run --allow-long
fraud-ieee-evaluate freeze     # sensitivity thresholds, from validation
fraud-ieee-evaluate score      # test period; refuses to run twice
fraud-ieee-evaluate report
fraud-ieee-model               # the served model, in models/ieee_serving/
```

The full search takes hours on a laptop. It ran in a private Kaggle kernel
([script](scripts/kaggle_phase2.py)). Peak memory for data preparation was about
4.4 GB. See the [plan](docs/ieee_cis_plan.md) for which published numbers came
from which machine.

## API

`POST /scored-decisions` takes `transaction_id`, `TransactionAmt` and
`ProductCD`, plus any of `card1` to `card6`, `addr1`, `addr2`, `dist1`, `dist2`,
`P_emaildomain`, `R_emaildomain`, `DeviceType`, `DeviceInfo`, `id_30`, `id_31`,
`id_33` and `D1`. Unknown values can be left out. Other fields are rejected.

The response has the calibrated score, the decision, reason codes, both
thresholds and the model version.

The server computes no history features and keeps no state. `D1` is read as
whole days since the card was first seen. That is an assumption about a vendor
column, and scores are unreliable if a caller defines it differently.

Reason codes name a readable field that raised this model score: amount, card
network or type, email domain, device type or device info. They are not causes.
Masked columns never produce one, even when they moved the score most. If no
readable field raised it, the code is `RISK_SCORE_REVIEW` or
`RISK_SCORE_DECLINE`.

## Container

The image holds code only. Mount a locally built model; see the
[runbook](docs/container_runbook.md).

## Checks

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

CI runs these on Python 3.11 to 3.13 without Kaggle data, then builds a model
from made-up rows and sends a request to the container.

## Earlier synthetic work

The first version used generated data with 40 frauds. Its reports are kept in
[docs/history/synthetic](docs/history/synthetic/README.md). Their scores cannot
be compared with the ones above.

## Not included

There is no drift or outcome monitoring, latency benchmark, authentication or
label feedback for this model.
