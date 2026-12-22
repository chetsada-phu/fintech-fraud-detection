# Architecture

```text
train_transaction.csv + train_identity.csv
  -> left join, split by time 60/20/20 with 7-day buffers   (ieee/data.py)
  -> history features and fold-fitted encoders              (ieee/features.py)
  -> cross-validation inside train, calibration and
     thresholds on validation                               (ieee/train.py, report.py)
  -> test scored once                                       (ieee/evaluate.py)

configs/ieee_selected.json + the train period
  -> fraud-ieee-model -> models/ieee_serving/{model.txt, model.json}
  -> FastAPI: validate, encode, score, calibrate, decide, explain   (serving/)
```

The served model is LightGBM on the 20 caller fields, fitted on the train period
only so that the calibration and thresholds chosen on validation still apply.
`model.txt` is LightGBM's text format and `model.json` holds the encoder, the
Platt values, the thresholds and the model's SHA-256. The server refuses a model
file that does not match. Nothing is unpickled. The checksum catches accidental
changes, not a deliberate replacement of both files.

History features were evaluated and are not served, so the server keeps no
per-customer state. See [the plan](ieee_cis_plan.md) for that decision.

Both model files are derived from the competition data. They stay out of Git and
out of the image.
