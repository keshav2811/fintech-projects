"""HTTP layer for the payments ledger. Interactive docs are at /docs."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.responses import JSONResponse
from psycopg import errors
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from . import ledger

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://ledger:ledger@localhost:5432/ledger")
SCHEMA = (Path(__file__).parent / "schema.sql").read_text()


@asynccontextmanager
async def lifespan(app):
    with ConnectionPool(DATABASE_URL, min_size=1, max_size=10,
                        kwargs={"row_factory": dict_row}) as pool:
        with pool.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(727001)")  # one worker migrates at a time
            conn.execute(SCHEMA)
        app.state.pool = pool
        yield


app = FastAPI(title="Payments Ledger API", version="1.0.0", lifespan=lifespan)


# --- Request bodies ---------------------------------------------------------
class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


# strict: rejects 10.5, "100" and true instead of quietly converting them
Amount = Annotated[int, Field(strict=True, gt=0, le=10**12,
                              description="Minor units, e.g. 150000 = INR 1,500.00")]
Description = Annotated[str, Field(max_length=200, pattern=r"^[^\x00]*$")]


class NewAccount(Body):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[^\x00]+$")
    currency: str = Field(pattern="^[A-Z]{3}$", examples=["INR"])


class Movement(Body):
    account_id: UUID
    amount: Amount
    description: Description = ""


class Transfer(Body):
    from_account_id: UUID
    to_account_id: UUID
    amount: Amount
    description: Description = ""


class Reversal(Body):
    description: Description = ""


# --- Plumbing ---------------------------------------------------------------
def error(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status)


@app.exception_handler(ledger.LedgerError)
def ledger_error(_, e):
    return error(e.status, e.code, e.message)


@app.exception_handler(errors.CheckViolation)
def check_violation(_, e):
    if e.diag.constraint_name == "no_overdraft":
        return error(422, "insufficient_funds", "The account balance is too low")
    return error(500, "ledger_rule_violation", "The ledger rejected this transaction")


@app.exception_handler(errors.UniqueViolation)
def unique_violation(_, e):
    if e.diag.constraint_name == "transactions_reverses_id_key":
        return error(409, "already_reversed", "This transaction was already reversed")
    return error(500, "conflict", "Unexpected conflict")


def database(request: Request):
    return request.app.state.pool


Pool = Annotated[ConnectionPool, Depends(database)]
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200,
                            description="Unique per operation. Reuse it when retrying.")]


def write(pool, response, key, operation, payload, action):
    with pool.connection() as conn:  # commits on success, rolls back on any error
        result, replayed = ledger.idempotent(conn, key, operation, payload, lambda: action(conn))
    if replayed:
        response.headers["Idempotent-Replayed"] = "true"
    return result


# --- Endpoints --------------------------------------------------------------
@app.post("/accounts", status_code=201)
def create_account(body: NewAccount, key: Key, pool: Pool, response: Response):
    return write(pool, response, key, "account", body.model_dump(mode="json"),
                 lambda c: ledger.create_account(c, body.name, body.currency))


@app.get("/accounts/{account_id}")
def get_account(account_id: UUID, pool: Pool):
    with pool.connection() as conn:
        return ledger.get_account(conn, account_id)


@app.get("/accounts/{account_id}/entries")
def list_entries(account_id: UUID, pool: Pool,
                 limit: Annotated[int, Query(ge=1, le=100)] = 50,
                 before: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None):
    with pool.connection() as conn:
        return ledger.list_entries(conn, account_id, limit, before)


@app.post("/deposits", status_code=201)
def deposit(body: Movement, key: Key, pool: Pool, response: Response):
    return write(pool, response, key, "deposit", body.model_dump(mode="json"),
                 lambda c: ledger.deposit(c, body.account_id, body.amount, body.description))


@app.post("/withdrawals", status_code=201)
def withdraw(body: Movement, key: Key, pool: Pool, response: Response):
    return write(pool, response, key, "withdrawal", body.model_dump(mode="json"),
                 lambda c: ledger.withdraw(c, body.account_id, body.amount, body.description))


@app.post("/transfers", status_code=201)
def transfer(body: Transfer, key: Key, pool: Pool, response: Response):
    return write(pool, response, key, "transfer", body.model_dump(mode="json"),
                 lambda c: ledger.transfer(c, body.from_account_id, body.to_account_id,
                                           body.amount, body.description))


@app.get("/transactions/{transaction_id}")
def get_transaction(transaction_id: UUID, pool: Pool):
    with pool.connection() as conn:
        return ledger.get_transaction(conn, transaction_id)


@app.post("/transactions/{transaction_id}/reversal", status_code=201)
def reverse(transaction_id: UUID, body: Reversal, key: Key, pool: Pool, response: Response):
    payload = {"transaction_id": str(transaction_id), **body.model_dump(mode="json")}
    return write(pool, response, key, "reversal", payload,
                 lambda c: ledger.reverse(c, transaction_id, body.description))


@app.get("/trial-balance")
def trial_balance(pool: Pool):
    with pool.connection() as conn:
        return ledger.trial_balance(conn)


@app.get("/health")
def health(pool: Pool):
    with pool.connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ok"}
