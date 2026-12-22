# IEEE-CIS data notes

The modelling rebuild uses the Kaggle
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) data,
provided by Vesta. Only the labelled files are used: `train_transaction.csv`
and `train_identity.csv`. The competition test files have no labels.

## Getting the files

Download the two files under the competition's rules and put them in
`data/raw/ieee-cis/`. That folder is ignored by Git. No rows, samples or derived
data may be committed; test fixtures are made up.

```bash
fraud-ieee-data --data-dir data/raw/ieee-cis
```

The command left-joins identity onto transactions, fails if the row count
changes, and writes [the data report](ieee_cis_data_report.md).

## Split

Rows are ordered by `TransactionDT` and cut at 60% and 80% of the row count.
Equal timestamps stay together. The first 7 days of validation and of test are
dropped into a buffer, so those two partitions hold less than 20% each. Buffer
rows are never trained or scored on. Past-only history features may still use
them, because they happened before the row being scored and no label is read.

`TransactionDT` counts seconds from a reference date that is not published, so
it does not give a clock time or a calendar date.

The buffer only separates the periods. It does not reproduce real label delay:
the host treats a transaction as legitimate after 120 days without a report,
which is far longer than 7 days.

## Labels spread across linked transactions

The competition host's description of the labelling, as quoted in the
[discussion thread](https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203#588953),
is that a reported chargeback is labelled fraud, and so are later transactions directly
linked to it by user account, email address or billing address. As a result:

- an `isFraud=1` row is not always a separately confirmed fraud;
- one customer can contribute many positive rows, so rows are not independent;
- scores on customers already seen in training may look better than scores on
  new customers, which is why the two are reported separately; and
- fraud that was never reported is labelled legitimate.

## Columns we cannot verify

The `C`, `D` and `V` columns are computed by Vesta and their definitions are
masked. We cannot check that each value used only information available when the
transaction happened. Results that depend on them carry that risk.
