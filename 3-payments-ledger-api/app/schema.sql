-- The database, not just the API, enforces the accounting rules.
-- Amounts are whole minor units (paise, cents). Never floats.

CREATE TABLE IF NOT EXISTS accounts (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    -- 'asset':     money we hold (our bank account). Debits increase it.
    -- 'liability': money we owe  (customer wallets).  Credits increase it.
    type        text NOT NULL CHECK (type IN ('asset', 'liability')),
    currency    char(3) NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    is_system   boolean NOT NULL DEFAULT false,
    balance     bigint NOT NULL DEFAULT 0,          -- maintained by trigger
    created_at  timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT no_overdraft CHECK (balance >= 0)
);
-- One system cash account per currency.
CREATE UNIQUE INDEX IF NOT EXISTS one_cash_account_per_currency
    ON accounts (currency) WHERE is_system;

CREATE TABLE IF NOT EXISTS transactions (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kind         text NOT NULL CHECK (kind IN ('deposit', 'withdrawal', 'transfer', 'reversal')),
    description  text NOT NULL DEFAULT '',
    reverses_id  uuid UNIQUE REFERENCES transactions (id),  -- UNIQUE: reverse only once
    created_at   timestamptz NOT NULL DEFAULT now(),
    CHECK ((kind = 'reversal') = (reverses_id IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS entries (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id  uuid NOT NULL REFERENCES transactions (id),
    account_id      uuid NOT NULL REFERENCES accounts (id),
    direction       text NOT NULL CHECK (direction IN ('debit', 'credit')),
    amount          bigint NOT NULL CHECK (amount > 0),
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS entries_by_account ON entries (account_id, id DESC);
CREATE INDEX IF NOT EXISTS entries_by_transaction ON entries (transaction_id);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    key           text PRIMARY KEY,
    request_hash  text NOT NULL,
    response      json,
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- Every new entry moves its account's balance.
CREATE OR REPLACE FUNCTION apply_entry() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE accounts
       SET balance = balance + CASE
           WHEN (type = 'asset') = (NEW.direction = 'debit') THEN NEW.amount
           ELSE -NEW.amount END
     WHERE id = NEW.account_id;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER entries_apply AFTER INSERT ON entries
    FOR EACH ROW EXECUTE FUNCTION apply_entry();

-- At commit, each transaction must balance: debits = credits, in one currency.
CREATE OR REPLACE FUNCTION check_balanced() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    tx uuid := (to_jsonb(NEW) ->> CASE TG_TABLE_NAME WHEN 'entries' THEN 'transaction_id'
                                                 ELSE 'id' END)::uuid;
    n int; net numeric; currencies int;
BEGIN
    SELECT count(*), coalesce(sum(CASE e.direction WHEN 'debit' THEN e.amount ELSE -e.amount END), 0),
           count(DISTINCT a.currency)
      INTO n, net, currencies
      FROM entries e JOIN accounts a ON a.id = e.account_id
     WHERE e.transaction_id = tx;
    IF n < 2 OR net <> 0 OR currencies <> 1 THEN
        RAISE EXCEPTION 'transaction % is not balanced', tx USING ERRCODE = 'check_violation';
    END IF;
    RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS entries_balanced ON entries;
CREATE CONSTRAINT TRIGGER entries_balanced AFTER INSERT ON entries
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_balanced();
DROP TRIGGER IF EXISTS transactions_balanced ON transactions;
CREATE CONSTRAINT TRIGGER transactions_balanced AFTER INSERT ON transactions
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_balanced();

-- History is append-only. Mistakes are fixed with a reversal.
CREATE OR REPLACE FUNCTION forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only', TG_TABLE_NAME USING ERRCODE = 'restrict_violation';
END $$;
CREATE OR REPLACE TRIGGER entries_immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON entries
    FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();
CREATE OR REPLACE TRIGGER transactions_immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON transactions
    FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();
