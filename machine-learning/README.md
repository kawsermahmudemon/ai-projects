# Tables

Give it a CSV file and the name of the column to predict. It trains three models, compares them fairly and reports how
well the best one does on rows it has never seen.

| Example | Best model | Test result | Simple guess |
| --- | --- | --- | --- |
| Titanic, who survived | Gradient boosting | 81.0% accuracy | 61.5% |
| Iris, which species | Logistic regression | 93.3% accuracy | 33.3% |
| Diabetes, progression after a year | Ridge regression | Typical error 53.8 points | 73.2 points |

## Use it

```bash
python -m automl train table.csv --target price --out model.joblib
python -m automl predict model.joblib new_rows.csv --out predictions.csv
python machine-learning/examples/titanic.py
```

Only open model files that you trust. A joblib file can run code when it is loaded, which is why the web app lets you
download models but never upload them.

## How it works

1. **Clean.** Columns that cannot help are left out, and the report says why: row numbers, constants, names and codes.
2. **Split.** A fifth of the rows is set aside before anything is learned from the data.
3. **Compare.** A linear model, a random forest and gradient boosting are scored by 5-fold cross-validation. Filling gaps,
   scaling and encoding happen inside each fold, so no information leaks from the rows used for checking.
4. **Test.** Only the winner is tried on the rows set aside, next to a baseline that always gives the same answer.
5. **Explain.** Each column is shuffled in turn. The more the score drops, the more the model depended on that column.

One of the tests trains on random labels and checks that the score is no better than a coin flip. A leaking pipeline would
fail it.

`examples/titanic.py` shows what hand-made features add. A passenger's title and family size raise the test accuracy from
81.0% to 83.8%. With 179 test rows that is five more correct answers, so it is a hint and not proof.

## Limits

The web version takes up to 10,000 rows and the command line up to 50,000. Dates and free text are not turned into
features. Rows are split at random, which is wrong for time series: there the test rows should come after the training rows.
