"""Ledger operations. Each function runs inside the caller's database transaction."""
import hashlib
import json


class LedgerError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def idempotent(conn, key, operation, payload, action):
    """Run `action` once per key. Returns (response, replayed).

    The key is inserted in the same database transaction as the money movement,
    so both are saved or neither is. If two identical requests arrive together,
    the second waits on the primary key until the first commits, then replays
    its response. A request that fails leaves no key, so it can be retried.
    """
    request_hash = hashlib.sha256(
        json.dumps([operation, payload], sort_keys=True).encode()).hexdigest()
    claimed = conn.execute(
        "INSERT INTO idempotency_keys (key, request_hash) VALUES (%s, %s) "
        "ON CONFLICT (key) DO NOTHING RETURNING key", (key, request_hash)).fetchone()
    if not claimed:
        saved = conn.execute("SELECT request_hash, response FROM idempotency_keys WHERE key = %s",
                             (key,)).fetchone()
        if saved["request_hash"] != request_hash:
            raise LedgerError(409, "idempotency_key_reused",
                              "This Idempotency-Key was already used for a different request")
        return saved["response"], True
    response = action()
    conn.execute("UPDATE idempotency_keys SET response = %s WHERE key = %s",
                 (json.dumps(response), key))
    return response, False


def _account_json(row):
    return {"id": str(row["id"]), "name": row["name"], "type": row["type"],
            "currency": row["currency"], "balance": row["balance"],
            "created_at": row["created_at"].isoformat()}


def create_account(conn, name, currency):
    return _account_json(conn.execute(
        "INSERT INTO accounts (name, type, currency) VALUES (%s, 'liability', %s) RETURNING *",
        (name, currency)).fetchone())


def get_account(conn, account_id):
    row = conn.execute("SELECT * FROM accounts WHERE id = %s", (account_id,)).fetchone()
    if not row:
        raise LedgerError(404, "account_not_found", f"Account {account_id} does not exist")
    return _account_json(row)


def _wallet(conn, account_id):
    """A customer account. System accounts can't be moved directly through the API."""
    row = conn.execute("SELECT * FROM accounts WHERE id = %s AND NOT is_system",
                       (account_id,)).fetchone()
    if not row:
        raise LedgerError(404, "account_not_found", f"Account {account_id} does not exist")
    return row


def _cash_account(conn, currency):
    conn.execute(
        "INSERT INTO accounts (name, type, currency, is_system) VALUES (%s, 'asset', %s, true) "
        "ON CONFLICT (currency) WHERE is_system DO NOTHING", (f"Cash {currency}", currency))
    return conn.execute("SELECT * FROM accounts WHERE is_system AND currency = %s",
                        (currency,)).fetchone()


def _post(conn, kind, description, lines, reverses_id=None):
    """Write one transaction. `lines` is a list of (account_id, direction, amount)."""
    # Lock in a fixed order so two opposite transfers cannot deadlock.
    conn.execute("SELECT id FROM accounts WHERE id = ANY(%s) ORDER BY id FOR UPDATE",
                 ([line[0] for line in lines],))
    tx = conn.execute(
        "INSERT INTO transactions (kind, description, reverses_id) VALUES (%s, %s, %s) "
        "RETURNING id", (kind, description, reverses_id)).fetchone()
    for account_id, direction, amount in lines:
        conn.execute("INSERT INTO entries (transaction_id, account_id, direction, amount) "
                     "VALUES (%s, %s, %s, %s)", (tx["id"], account_id, direction, amount))
    return get_transaction(conn, tx["id"])


def deposit(conn, account_id, amount, description):
    wallet = _wallet(conn, account_id)
    cash = _cash_account(conn, wallet["currency"])
    return _post(conn, "deposit", description,
                 [(cash["id"], "debit", amount), (wallet["id"], "credit", amount)])


def withdraw(conn, account_id, amount, description):
    wallet = _wallet(conn, account_id)
    cash = _cash_account(conn, wallet["currency"])
    return _post(conn, "withdrawal", description,
                 [(wallet["id"], "debit", amount), (cash["id"], "credit", amount)])


def transfer(conn, from_id, to_id, amount, description):
    if from_id == to_id:
        raise LedgerError(422, "same_account", "Cannot transfer to the same account")
    source, target = _wallet(conn, from_id), _wallet(conn, to_id)
    if source["currency"] != target["currency"]:
        raise LedgerError(422, "currency_mismatch", "Both accounts must use the same currency")
    return _post(conn, "transfer", description,
                 [(source["id"], "debit", amount), (target["id"], "credit", amount)])


def reverse(conn, transaction_id, description):
    original = get_transaction(conn, transaction_id)
    if original["kind"] == "reversal":
        raise LedgerError(422, "cannot_reverse_reversal", "A reversal cannot be reversed")
    swap = {"debit": "credit", "credit": "debit"}
    lines = [(e["account_id"], swap[e["direction"]], e["amount"]) for e in original["entries"]]
    return _post(conn, "reversal", description, lines, reverses_id=transaction_id)


def get_transaction(conn, transaction_id):
    tx = conn.execute("SELECT * FROM transactions WHERE id = %s", (transaction_id,)).fetchone()
    if not tx:
        raise LedgerError(404, "transaction_not_found",
                          f"Transaction {transaction_id} does not exist")
    entries = conn.execute("SELECT account_id, direction, amount FROM entries "
                           "WHERE transaction_id = %s ORDER BY id", (transaction_id,)).fetchall()
    return {"id": str(tx["id"]), "kind": tx["kind"], "description": tx["description"],
            "reverses_id": str(tx["reverses_id"]) if tx["reverses_id"] else None,
            "created_at": tx["created_at"].isoformat(),
            "entries": [{**e, "account_id": str(e["account_id"])} for e in entries]}


def list_entries(conn, account_id, limit, before):
    get_account(conn, account_id)
    rows = conn.execute(
        "SELECT id, transaction_id, direction, amount, created_at FROM entries "
        "WHERE account_id = %s AND (%s::bigint IS NULL OR id < %s) ORDER BY id DESC LIMIT %s",
        (account_id, before, before, limit)).fetchall()
    return {"entries": [{**r, "transaction_id": str(r["transaction_id"]),
                         "created_at": r["created_at"].isoformat()} for r in rows],
            "next_before": rows[-1]["id"] if len(rows) == limit else None}


def trial_balance(conn):
    """Recompute everything from entries and compare it with the stored balances."""
    rows = conn.execute("""
        SELECT a.currency,
               coalesce(sum(t.debits), 0)::bigint  AS debits,
               coalesce(sum(t.credits), 0)::bigint AS credits,
               count(*) FILTER (WHERE a.balance <> CASE a.type
                   WHEN 'asset' THEN coalesce(t.debits - t.credits, 0)
                   ELSE coalesce(t.credits - t.debits, 0) END) AS mismatched_accounts
          FROM accounts a
          LEFT JOIN (SELECT account_id,
                            coalesce(sum(amount) FILTER (WHERE direction = 'debit'), 0)  AS debits,
                            coalesce(sum(amount) FILTER (WHERE direction = 'credit'), 0) AS credits
                       FROM entries GROUP BY account_id) t ON t.account_id = a.id
         GROUP BY a.currency ORDER BY a.currency""").fetchall()
    ok = all(r["debits"] == r["credits"] and r["mismatched_accounts"] == 0 for r in rows)
    return {"balanced": ok, "currencies": rows}
