# Payments ledger API

A payments backend built with FastAPI and PostgreSQL. Every movement of money is recorded as equal debits
and credits, and retrying a request never moves money twice.

## Run

```bash
docker compose up --build      # API docs: http://localhost:8000/docs
```

Without Docker, point it at any PostgreSQL 14+ database (tables are created on startup):

```bash
export DATABASE_URL=postgresql://user:password@localhost:5432/ledger
uvicorn app.main:app
```

Tests need a database too. They use a temporary schema and remove it afterwards:

```bash
docker compose up -d db
python -m pytest               # or set TEST_DATABASE_URL
```

## Try it

```bash
curl -X POST localhost:8000/accounts -H "Idempotency-Key: acct-1" \
  -H "Content-Type: application/json" -d '{"name": "Asha", "currency": "INR"}'

# Amounts are in paise: 150000 = INR 1,500.00. Run this twice: the balance moves once.
curl -X POST localhost:8000/deposits -H "Idempotency-Key: dep-1" \
  -H "Content-Type: application/json" -d '{"account_id": "<id>", "amount": 150000}'
```

| Endpoint | Purpose |
|---|---|
| `POST /accounts` | Open a customer account |
| `GET /accounts/{id}`, `GET /accounts/{id}/entries` | Balance and statement |
| `POST /deposits`, `/withdrawals`, `/transfers` | Move money |
| `POST /transactions/{id}/reversal` | Undo a transaction, once |
| `GET /transactions/{id}` | One transaction with its entries |
| `GET /trial-balance` | Recheck every balance from the entries |

## How it stays correct

**Double entry.** A customer's balance is money we owe them (a liability); cash is an asset.

| | Debit | Credit |
|---|---|---|
| Deposit | Cash | Customer |
| Withdrawal | Customer | Cash |
| Transfer | Sender | Receiver |

**The database enforces the rules**, so a bug in the API cannot break the books. PostgreSQL refuses a
transaction whose debits and credits differ, a negative balance, and any edit to past entries.

**Idempotency.** The key is saved in the same database transaction as the money, so both happen or neither
does. If two identical requests arrive together, the second waits and gets the first one's response.
Reusing a key for a different request returns 409. A failed request does not use up its key.

**Concurrency.** Accounts are locked in a fixed order, so opposite transfers cannot deadlock. The tests
send 20 identical requests at once, 20 transfers competing for one balance, and 100 opposite transfers.

**Whole numbers only.** Amounts are integers in minor units, because floats lose paise.

## Before real use

This is a portfolio project: it has no login or permissions, rate limits, or real bank connection. The
password in `docker-compose.yml` is for local use only. Every deposit locks the same cash account, so a
high-volume system would split it into several.
