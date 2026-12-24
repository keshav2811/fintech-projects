# Three fintech projects

| Project | What it does | Result on unseen data |
|---|---|---|
| [1. Credit risk model](1-credit-risk-model) | Predicts loan default with logistic regression | AUC 0.813, KS 0.480 |
| [2. Fraud detection model](2-fraud-detection-model) | Finds fraud in highly imbalanced card data | 72% of frauds caught, 87% of alerts correct |
| [3. Payments ledger API](3-payments-ledger-api) | Double-entry ledger with safe retries | 24 tests on real PostgreSQL |

## Run everything

With Docker installed:

```bash
docker compose up --build
```

Open http://localhost:8000. One page lets you score a loan, adjust the fraud alert threshold and move
money through the ledger. API docs are at http://localhost:8000/docs. The trained models are included,
so there is nothing to download first.

Without Docker, using Python 3.12 or newer and any PostgreSQL 14+ database:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export DATABASE_URL=postgresql://user:password@localhost:5432/ledger
uvicorn server:app --app-dir web
```

## Retrain the models

```bash
python scripts/download_data.py    # about 105 MB, no Kaggle login needed
cd 1-credit-risk-model && python train.py
cd ../2-fraud-detection-model && python train.py
```

## Tests

GitHub Actions runs every test on each push, and checks that the containers build and start. To run them
yourself, see the README in each folder; `web` has tests too and needs a database.

Local demo only: there is no login, so don't expose it to the internet.

The project ideas come from an Instagram reel by @nishantaqc. The code here was written from the
short descriptions in its caption, not from the author's own guide.

`2-fraud-detection-model/sample_transactions.csv` holds 100 rows of the ULB Machine Learning Group's
[credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
