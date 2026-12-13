"""NDCG@10 и Recall@K, как они определены в условии."""


def evaluate(con, fold: int, preds: str, ks=(10, 100)) -> dict:
    """preds: таблица или подзапрос с колонками rid, item_id, score.

    Усредняю по всем запросам фолда с непустым таргетом, запрос без предсказаний даёт 0.
    IDCG считаю по min(10, |R|) позициям.
    """
    kmax = max(ks)
    rec = ", ".join(f"avg(coalesce(h{k}, 0) / n_rel) AS recall_{k}" for k in ks)
    hits = ", ".join(f"count(*) FILTER (WHERE pos <= {k}) AS h{k}" for k in ks)
    row = con.execute(f"""
        WITH ranked AS (
            SELECT rid, item_id, row_number() OVER (PARTITION BY rid ORDER BY score DESC, item_id) AS pos
            FROM ({preds}) p
            WHERE rid IN (SELECT rid FROM targets WHERE fold = {fold})
            QUALIFY pos <= {kmax}
        ),
        rel AS (SELECT rid, count(*) AS n_rel FROM targets WHERE fold = {fold} GROUP BY rid),
        hit AS (
            SELECT r.rid, sum(1.0 / log2(r.pos + 1)) FILTER (WHERE r.pos <= 10) AS dcg, {hits}
            FROM ranked r JOIN targets t ON t.fold = {fold} AND t.rid = r.rid AND t.item_id = r.item_id
            GROUP BY r.rid
        )
        SELECT count(*) AS n,
            avg(coalesce(dcg, 0) / (SELECT sum(1.0 / log2(i + 1)) FROM range(1, least(n_rel, 10) + 1) g(i))) AS ndcg_10,
            {rec}
        FROM rel LEFT JOIN hit USING (rid)
    """).fetchall()[0]
    names = ["n", "ndcg_10"] + [f"recall_{k}" for k in ks]
    return dict(zip(names, row))
