"""Инференс на тесте (фолд 0) по частям и запись ответов."""
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa

from . import candidates, features, ranker

TOP_K = 10


def score_features(con, table: str, models, columns: list[str], threads: int) -> pa.Table:
    """Скор ранкера для всех строк таблицы признаков. Читаю порциями (~1M строк), чтобы не держать
    всю таблицу в памяти. fetch_df_chunk отдаёт те же типы, что и .df() при обучении, так что скоры совпадают."""
    res = con.execute(f"SELECT {', '.join(['rid', 'item_id'] + columns)} FROM {table}")
    rids, items, scores = [], [], []
    while not (df := res.fetch_df_chunk(500)).empty:
        rids.append(df["rid"].to_numpy())
        items.append(df["item_id"].to_numpy())
        scores.append(ranker.predict(models, ranker.matrix(df, columns), threads))
    return pa.table({"rid": np.concatenate(rids), "item_id": np.concatenate(items),
                     "score": np.concatenate(scores)})


def predict_fold(con, fold: int, models, columns: list[str], sizes: dict, chunk_size: int, threads: int,
                 scorer=None, log=print) -> None:
    """Топ-10 для всех запросов фолда в pred_{fold}. Иду кусками по rid: на каждом куске строю
    кандидатов и признаки, потом скорю их ранкером."""
    lo, hi = con.execute(f"SELECT min(rid), max(rid) + 1 FROM requests WHERE fold = {fold}").fetchall()[0]
    con.execute(f"CREATE OR REPLACE TABLE pred_{fold} (rid BIGINT, item_id INTEGER, pos INTEGER)")
    for start in range(lo, hi, chunk_size):
        chunk = (start, min(start + chunk_size, hi))
        candidates.build(con, fold, sizes, chunk=chunk)
        if scorer is not None:
            scorer.score(con, fold)
        features.build(con, fold, with_target=False, sasrec=scorer is not None)
        tbl = score_features(con, f"feat_{fold}", models, columns, threads)
        con.register("chunk_pred", tbl)
        con.execute(f"""
            INSERT INTO pred_{fold}
            SELECT rid, item_id, pos FROM (
                SELECT rid, item_id,
                       row_number() OVER (PARTITION BY rid ORDER BY score DESC, item_id) AS pos
                FROM chunk_pred
            ) WHERE pos <= {TOP_K}
        """)
        con.unregister("chunk_pred")
        log(f"  часть {chunk}: {tbl.num_rows} кандидатов")


def fill_short_lists(con, fold: int) -> int:
    """Если кандидатов меньше 10 (бывает при крошечном пуле), добиваю список популярным из той же
    микрокатегории и региона. На тесте таких ~200 из 539K, но пустая позиция в NDCG всё равно даёт 0."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE need AS
        SELECT r.rid, r.user_id, r.anchor, r.mc, r.reg, coalesce(c.n, 0) AS n
        FROM requests r LEFT JOIN (SELECT rid, count(*) AS n FROM pred_{fold} GROUP BY rid) c USING (rid)
        WHERE r.fold = {fold} AND coalesce(c.n, 0) < {TOP_K}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE grp_top AS
        SELECT k.item_id, k.mc, k.reg, row_number() OVER (
            PARTITION BY k.mc, k.reg ORDER BY coalesce(p.p, 0) DESC, k.item_id) AS gpos
        FROM catalog k LEFT JOIN pop_{fold} p USING (item_id)
        WHERE (k.mc, k.reg) IN (SELECT mc, reg FROM need)
        QUALIFY gpos <= {3 * TOP_K}
    """)
    con.execute(f"""
        INSERT INTO pred_{fold}
        SELECT rid, item_id, n + row_number() OVER (PARTITION BY rid ORDER BY gpos) AS pos
        FROM (
            SELECT q.rid, q.n, g.item_id, g.gpos FROM need q
            JOIN grp_top g ON g.mc = q.mc AND g.reg = q.reg
            WHERE g.item_id <> q.anchor
              AND NOT EXISTS (SELECT 1 FROM excl_{fold} e WHERE e.user_id = q.user_id AND e.item_id = g.item_id)
              AND NOT EXISTS (SELECT 1 FROM pred_{fold} x WHERE x.rid = q.rid AND x.item_id = g.item_id)
        )
        QUALIFY pos <= {TOP_K}
    """)
    return con.execute("SELECT count(*) FROM need").fetchall()[0][0]


def write_answers(con, out_dir: Path) -> dict[str, str]:
    """answer.csv только с публичными запросами (requests.parquet), answer_extra.csv со всеми."""
    rows = con.execute("""
        SELECT t.request_id, tr.is_public,
               coalesce(string_agg(p.item_id::VARCHAR, ' ' ORDER BY p.pos), '') AS item_ids
        FROM test_requests tr
        JOIN test_rid t USING (request_id)
        LEFT JOIN pred_0 p ON p.rid = t.rid
        GROUP BY ALL
        ORDER BY t.request_id
    """).fetchall()
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, public_only in (("answer.csv", True), ("answer_extra.csv", False)):
        path = out_dir / name
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write("request_id,item_ids\n")
            for request_id, is_public, item_ids in rows:
                if is_public or not public_only:
                    fh.write(f"{request_id},{item_ids}\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def check_answers(con, path: Path, public_only: bool) -> dict:
    """Проверяю формат: все запросы на месте, не больше 10 id без повторов, только допустимые объявления."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ans AS
        SELECT request_id, coalesce(item_ids, '') AS item_ids FROM read_csv('{path}', header = true,
            columns = {{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE expected AS
        SELECT * FROM test_requests {"WHERE is_public" if public_only else ""}
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE ans_items AS
        SELECT request_id, item::INTEGER AS item_id FROM (
            SELECT request_id, unnest(string_split(item_ids, ' ')) AS item FROM ans
        ) WHERE item <> ''
    """)
    q = {
        "rows": "SELECT count(*) FROM ans",
        "expected_rows": "SELECT count(*) FROM expected",
        "missing": "SELECT count(*) FROM expected WHERE request_id NOT IN (SELECT request_id FROM ans)",
        "extra": "SELECT count(*) FROM ans WHERE request_id NOT IN (SELECT request_id FROM expected)",
        "max_len": "SELECT coalesce(max(c), 0) FROM (SELECT count(*) c FROM ans_items GROUP BY request_id)",
        "dups": "SELECT count(*) FROM (SELECT request_id, item_id FROM ans_items GROUP BY 1, 2 HAVING count(*) > 1)",
        "inadmissible": """
            SELECT count(*) FROM ans_items x
            JOIN expected tr USING (request_id)
            LEFT JOIN catalog k ON k.item_id = x.item_id
            LEFT JOIN catalog ka ON ka.item_id = tr.anchor
            WHERE k.item_id IS NULL OR k.mc <> ka.mc OR k.reg <> ka.reg OR x.item_id = tr.anchor
               OR EXISTS (SELECT 1 FROM events e
                          WHERE e.user_id = tr.user_id AND e.item_id = x.item_id AND e.et = 2)""",
    }
    out = {k: con.execute(v).fetchall()[0][0] for k, v in q.items()}
    out["size_mb"] = round(path.stat().st_size / 2 ** 20, 2)
    return out
