"""Запросы и правильные ответы для проверочных дней (фолдов). Фолд k сдвинут на k суток назад, фолд 0 это тест.

Правило запросов взял из теста: для каждой тройки (пользователь, микрокатегория, регион) берётся последнее
активное объявление, которое он смотрел за 6 часов до cutoff. Таргет: объявления той же группы, по которым
он впервые написал в следующие 24 часа.
"""
from .data import DAY, HOUR

ANCHOR_WINDOW = 6 * HOUR
HORIZON = 24 * HOUR
RID_STEP = 100_000_000  # rid = fold * RID_STEP + номер запроса


def fold_cutoff(fold: int) -> int:
    return -fold * DAY


def create_tables(con) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            fold INTEGER, rid BIGINT, user_id INTEGER, anchor INTEGER, t_a INTEGER,
            mc INTEGER, reg INTEGER, loc INTEGER, cutoff INTEGER)
    """)
    con.execute("CREATE TABLE IF NOT EXISTS targets (fold INTEGER, rid BIGINT, item_id INTEGER)")


def build_test_fold(con) -> None:
    create_tables(con)
    con.execute("DELETE FROM requests WHERE fold = 0")
    con.execute("""
        CREATE OR REPLACE TABLE test_rid AS
        SELECT request_id, row_number() OVER (ORDER BY request_id) - 1 AS rid FROM test_requests
    """)
    con.execute("""
        INSERT INTO requests
        SELECT 0, t.rid, r.user_id, r.anchor, r.t_a, c.mc, c.reg, c.loc, 0
        FROM test_requests r JOIN test_rid t USING (request_id) JOIN catalog c ON c.item_id = r.anchor
    """)


def build_fold(con, fold: int) -> dict:
    """Запросы и таргеты фолда по тому же правилу, что и в тесте."""
    assert fold >= 1
    create_tables(con)
    c = fold_cutoff(fold)
    con.execute(f"DELETE FROM requests WHERE fold = {fold}")
    con.execute(f"DELETE FROM targets WHERE fold = {fold}")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE fold_req AS
        SELECT row_number() OVER (ORDER BY user_id, anchor) - 1 + {fold * RID_STEP} AS rid, *
        FROM (
            SELECT v.user_id, v.item_id AS anchor, v.t AS t_a, k.mc, k.reg, k.loc
            FROM (
                SELECT user_id, item_id, max(ts) AS t FROM events
                WHERE et = 0 AND ts >= {c - ANCHOR_WINDOW} AND ts < {c}
                GROUP BY 1, 2
            ) v
            JOIN catalog k USING (item_id)
            QUALIFY row_number() OVER (PARTITION BY v.user_id, k.mc, k.reg ORDER BY v.t DESC, v.item_id) = 1
        )
    """)
    # таргет: первое сообщение в [cutoff, cutoff + 24 ч), только по допустимым объявлениям
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE fold_tgt AS
        SELECT r.rid, m.item_id
        FROM fold_req r
        JOIN (
            SELECT user_id, item_id FROM events
            WHERE et = 2 AND ts >= {c} AND ts < {c + HORIZON}
            GROUP BY 1, 2
        ) m USING (user_id)
        JOIN catalog k ON k.item_id = m.item_id AND k.mc = r.mc AND k.reg = r.reg
        WHERE m.item_id <> r.anchor
          AND NOT EXISTS (
              SELECT 1 FROM events e
              WHERE e.user_id = m.user_id AND e.item_id = m.item_id AND e.et = 2 AND e.ts < {c})
    """)
    con.execute(f"""
        INSERT INTO requests
        SELECT {fold}, rid, user_id, anchor, t_a, mc, reg, loc, {c} FROM fold_req
        WHERE rid IN (SELECT rid FROM fold_tgt)
    """)
    con.execute(f"INSERT INTO targets SELECT {fold}, rid, item_id FROM fold_tgt")
    n_req, n_users = con.execute("SELECT count(*), count(DISTINCT user_id) FROM fold_req").fetchall()[0]
    n_pos_req, n_tgt = con.execute("SELECT count(DISTINCT rid), count(*) FROM fold_tgt").fetchall()[0]
    return dict(fold=fold, requests=n_req, users=n_users, requests_with_target=n_pos_req, targets=n_tgt)
