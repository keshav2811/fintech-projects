"""Runs against a real PostgreSQL, because the guarantees live in the database.

Each run uses its own temporary schema, removed at the end.
Set TEST_DATABASE_URL (default: the docker compose database).
"""
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

BASE = os.environ.get("TEST_DATABASE_URL", "postgresql://ledger:ledger@localhost:5432/ledger")
SCHEMA = f"test_{uuid.uuid4().hex[:12]}"
URL = f"{BASE}{'&' if '?' in BASE else '?'}options=-csearch_path%3D{SCHEMA}"
os.environ["DATABASE_URL"] = URL
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def api():
    with psycopg.connect(BASE, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {SCHEMA}")
        try:
            with TestClient(app) as client:
                yield client
        finally:
            admin.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


@pytest.fixture(autouse=True)
def books_always_balance(api):
    yield
    assert api.get("/trial-balance").json()["balanced"] is True


def post(api, path, body, key=None):
    return api.post(path, json=body, headers={"Idempotency-Key": key or str(uuid.uuid4())})


def account(api, funds=0, currency="INR"):
    r = post(api, "/accounts", {"name": "Test", "currency": currency})
    assert r.status_code == 201
    if funds:
        assert post(api, "/deposits",
                    {"account_id": r.json()["id"], "amount": funds}).status_code == 201
    return r.json()["id"]


def balance(api, id_):
    return api.get(f"/accounts/{id_}").json()["balance"]


def send(api, a, b, amount, key=None):
    return post(api, "/transfers",
                {"from_account_id": a, "to_account_id": b, "amount": amount}, key)


def test_transfer_writes_a_debit_and_a_credit(api):
    a, b = account(api, 1000), account(api)
    r = send(api, a, b, 300)
    assert r.status_code == 201
    assert r.json()["entries"] == [
        {"account_id": a, "direction": "debit", "amount": 300},
        {"account_id": b, "direction": "credit", "amount": 300}]
    assert (balance(api, a), balance(api, b)) == (700, 300)


def test_withdrawal(api):
    a = account(api, 1000)
    assert post(api, "/withdrawals", {"account_id": a, "amount": 400}).status_code == 201
    assert balance(api, a) == 600


def test_overdraft_is_rejected_and_the_key_can_be_retried(api):
    a, b = account(api, 100), account(api)
    r = send(api, a, b, 101, key="retry-after-topup")
    assert (r.status_code, r.json()["error"]["code"]) == (422, "insufficient_funds")
    assert (balance(api, a), balance(api, b)) == (100, 0)
    post(api, "/deposits", {"account_id": a, "amount": 50})
    assert send(api, a, b, 101, key="retry-after-topup").status_code == 201


def test_same_key_replays_the_first_response(api):
    a, b = account(api, 1000), account(api)
    first, second = send(api, a, b, 100, "same"), send(api, a, b, 100, "same")
    assert first.json() == second.json()
    assert "Idempotent-Replayed" not in first.headers
    assert second.headers["Idempotent-Replayed"] == "true"
    assert balance(api, a) == 900


def test_same_key_with_a_different_request_is_rejected(api):
    a, b = account(api, 1000), account(api)
    send(api, a, b, 100, "reused")
    r = send(api, a, b, 200, "reused")
    assert (r.status_code, r.json()["error"]["code"]) == (409, "idempotency_key_reused")


def test_twenty_simultaneous_retries_move_money_once(api):
    a, b = account(api, 1000), account(api)
    with ThreadPoolExecutor(20) as pool:
        rs = list(pool.map(lambda _: send(api, a, b, 100, "stampede"), range(20)))
    assert {r.status_code for r in rs} == {201}
    assert len({r.json()["id"] for r in rs}) == 1
    assert balance(api, a) == 900


def test_simultaneous_spending_cannot_overdraw(api):
    a, b = account(api, 500), account(api)
    with ThreadPoolExecutor(20) as pool:
        codes = [r.status_code for r in pool.map(lambda _: send(api, a, b, 100), range(20))]
    assert (codes.count(201), codes.count(422)) == (5, 15)
    assert (balance(api, a), balance(api, b)) == (0, 500)


def test_opposite_transfers_do_not_deadlock(api):
    a, b = account(api, 10_000), account(api, 10_000)
    with ThreadPoolExecutor(20) as pool:
        rs = list(pool.map(lambda i: send(api, *((a, b) if i % 2 else (b, a)), 10), range(100)))
    assert {r.status_code for r in rs} == {201}
    assert (balance(api, a), balance(api, b)) == (10_000, 10_000)


def test_reversal_works_once(api):
    a, b = account(api, 1000), account(api)
    tx = send(api, a, b, 300).json()["id"]
    r = post(api, f"/transactions/{tx}/reversal", {})
    assert (r.status_code, r.json()["reverses_id"]) == (201, tx)
    assert (balance(api, a), balance(api, b)) == (1000, 0)
    again = post(api, f"/transactions/{tx}/reversal", {})
    assert (again.status_code, again.json()["error"]["code"]) == (409, "already_reversed")
    nested = post(api, f"/transactions/{r.json()['id']}/reversal", {})
    assert nested.json()["error"]["code"] == "cannot_reverse_reversal"


def test_currency_mismatch_same_account_and_unknown_account(api):
    a = account(api, 100)
    usd = account(api, currency="USD")
    assert send(api, a, usd, 10).json()["error"]["code"] == "currency_mismatch"
    assert send(api, a, a, 10).json()["error"]["code"] == "same_account"
    assert send(api, a, str(uuid.uuid4()), 10).status_code == 404


@pytest.mark.parametrize("amount", [0, -5, 10.5, "100", True, 10**12 + 1])
def test_bad_amounts_are_rejected(api, amount):
    assert post(api, "/deposits",
                {"account_id": str(uuid.uuid4()), "amount": amount}).status_code == 422


def test_idempotency_key_is_required(api):
    assert api.post("/accounts", json={"name": "x", "currency": "INR"}).status_code == 422


def test_entries_are_paginated(api):
    a = account(api)
    for n in (1, 2, 3):
        post(api, "/deposits", {"account_id": a, "amount": n})
    page = api.get(f"/accounts/{a}/entries?limit=2").json()
    assert [e["amount"] for e in page["entries"]] == [3, 2]
    rest = api.get(f"/accounts/{a}/entries?limit=2&before={page['next_before']}").json()
    assert [e["amount"] for e in rest["entries"]] == [1]
    assert rest["next_before"] is None


# --- The database refuses bad data even if the API is bypassed ---------------
def test_database_rejects_unbalanced_and_empty_transactions(api):
    a = account(api, 100)
    for add_entry in (True, False):
        with pytest.raises(psycopg.errors.CheckViolation, match="not balanced"):
            with psycopg.connect(URL) as conn:
                tx = conn.execute("INSERT INTO transactions (kind) VALUES ('deposit') "
                                  "RETURNING id").fetchone()[0]
                if add_entry:
                    conn.execute("INSERT INTO entries (transaction_id, account_id, direction, "
                                 "amount) VALUES (%s, %s, 'credit', 50)", (tx, a))
    assert balance(api, a) == 100


@pytest.mark.parametrize("sql", [
    "UPDATE entries SET amount = 1", "DELETE FROM entries", "TRUNCATE entries",
    "UPDATE transactions SET description = 'x'", "DELETE FROM transactions"])
def test_history_cannot_be_changed(api, sql):
    account(api, 100)
    with pytest.raises(psycopg.errors.RestrictViolation, match="append-only"):
        with psycopg.connect(URL) as conn:
            conn.execute(sql)
