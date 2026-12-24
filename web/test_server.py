"""Needs a database, like the ledger tests. Uses a temporary schema."""
import os
import sys
import uuid
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

BASE = os.environ.get("TEST_DATABASE_URL", "postgresql://ledger:ledger@localhost:5432/ledger")
SCHEMA = f"test_{uuid.uuid4().hex[:12]}"
os.environ["DATABASE_URL"] = f"{BASE}{'&' if '?' in BASE else '?'}options=-csearch_path%3D{SCHEMA}"
sys.path.insert(0, str(Path(__file__).parent))
from server import app  # noqa: E402

LOAN = {"age": 28, "income": 55000, "home": "RENT", "years_in_job": 4, "purpose": "MEDICAL",
        "amount": 12000, "prior_default": False, "credit_history_years": 5}


@pytest.fixture(scope="module")
def web():
    with psycopg.connect(BASE, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {SCHEMA}")
        try:
            with TestClient(app) as client:
                yield client
        finally:
            admin.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


def test_page_and_ledger_are_served(web):
    assert "Fintech projects" in web.get("/").text
    assert web.get("/health").json() == {"status": "ok"}


def test_bigger_loan_is_riskier(web):
    small = web.post("/api/credit/score", json=LOAN).json()
    large = web.post("/api/credit/score", json={**LOAN, "amount": 30000}).json()
    assert large["default_probability"] > small["default_probability"]
    assert large["score"] < small["score"]
    assert web.post("/api/credit/score", json={**LOAN, "income": 0}).status_code == 422


def test_fraud_threshold(web):
    strict = web.get("/api/fraud/threshold?threshold=0.99").json()
    loose = web.get("/api/fraud/threshold?threshold=0.1").json()
    assert loose["alerts"] > strict["alerts"] and loose["recall"] >= strict["recall"]
    assert web.get("/api/fraud/threshold").json()["frauds"] == 74
    assert web.get("/api/fraud/threshold?threshold=2").status_code == 422


def test_random_transaction(web):
    assert 0 <= web.get("/api/fraud/random").json()["fraud_score"] <= 1
