# Credit risk model

Predicts the probability that a loan defaults, using logistic regression on the
[Kaggle credit risk dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (32,581 loans).

```bash
python train.py
python score.py --age 28 --income 55000 --home RENT --emp-length 4 --intent MEDICAL --amount 12000 --prior-default N --history-years 5
python -m pytest
```

## Results (8,103 held-out loans)

| Metric | Value |
|---|---|
| AUC | 0.813 (5-fold on training data: 0.815 ± 0.009) |
| KS statistic | 0.480 |
| Average predicted default rate | 21.8% (actual: 21.9%) |
| Defaults found in the riskiest 20% of loans | 55.5% |

![Charts](reports/charts.png)

- **AUC**: the chance that a random defaulter is ranked riskier than a random good borrower.
- **KS**: the largest gap between the cumulative curves of good and bad loans.

## Decisions worth explaining in an interview

**Loan grade and interest rate are left out.** The lender sets them after assessing the borrower, so a
model that uses them partly copies the lender's own risk model. Including them raises AUC to 0.875 and
KS to 0.616, which looks better but would not be available when scoring a new application.

**No class weights.** They would inflate the predicted probabilities, and a lender prices loans from them.

**Cleaning.** Removes 165 duplicates and ages over 100, and blanks impossible job lengths (such as
123 years at age 22).

## Limits

- The data has no dates, so the split is random. A real lender would test on later loans.
- It only contains loans that were granted, so rejected applicants are not represented.
- Loan amount, income and loan-to-income overlap, so don't read their coefficients one at a time.
- `person_age` is a feature. Many countries restrict using age in lending; check before real use.
