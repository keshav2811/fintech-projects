# Fraud detection model

Finds fraudulent card payments in the
[Kaggle credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
284,807 transactions, of which 492 are fraud.

```bash
python train.py       # about 2 minutes
python -m pytest
```

## Method

1. **Split by time**: train on the first 60%, choose on the next 20%, test once on the last 20%.
2. **Compare four models** on the validation slice. Accuracy is useless here (flagging nothing scores
   99.8%), so they are ranked by average precision.
3. **Choose the threshold by cost**: a missed fraud costs its amount, and each alert costs 5 to review.
   Both assumptions are at the top of `train.py`.

| Model | Average precision (validation) |
|---|---|
| Logistic, no weights | 0.624 |
| Logistic, class weights | 0.753 |
| Random forest, class weights | 0.775 |
| **Gradient boosting, class weights (chosen)** | **0.778** |

## Results (56,746 later transactions, 74 frauds)

| | Default threshold (0.5) | Cost-based threshold (0.915) |
|---|---|---|
| Alerts | 76 | 61 |
| Frauds caught (recall) | 58 (78%) | 53 (72%) |
| Alerts that are fraud (precision) | 76% | 87% |
| Total cost (7,728 with no model) | **3,015** | 3,197 |

Average precision is 0.795, against 0.001 for random guessing.

![Charts](reports/charts.png)

**The cost-based threshold did not win.** It was slightly cheaper on validation (4,725 against 4,794) but
6% more expensive on the test period. With only 57 validation frauds, one large missed payment can move
the best threshold. The result is reported as it came out, because re-tuning on the test set would make
the numbers meaningless. Both thresholds cut cost by about 60%.

## Limits

- Two days of data from 2013. Fraud patterns change, so a live model needs regular retraining.
- V1-V28 are anonymised, so individual alerts cannot be explained in business terms.
- The top two models are effectively tied at this sample size.
