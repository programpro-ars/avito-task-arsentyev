"""Граф пользователей и объявлений в духе Pixie / RP3beta.

От анкора и последних объявлений истории иду к пользователям, которые их смотрели, а от них к их
объявлениям в той же группе. Результат делю на популярность объявления, иначе наверх вылезают хиты.
В отличие от co-vis, так находятся объявления, которые смотрели в разные дни.

Граф строю по событиям до батча. Веса целые, чтобы сумма не зависела от порядка сложения.
"""
GRAPH_USERS = 100        # последних пользователей на объявление (шаг 1)
GRAPH_ITEMS = 30         # последних объявлений пользователя в группе (шаг 2)
GRAPH_FRONTIER = 256     # самых близких пользователей на запрос
GRAPH_BETA = 0.5         # показатель степени в штрафе за популярность
SEED_WEIGHT = 2520       # вес анкора; объявление истории ранга k весит 2520 // k (2520 делится на все числа 1..10)
SCALE = 10 ** 9          # множитель, чтобы целочисленное деление на степень не съедало точность


def prepare(con, fold: int, batch_time: int) -> None:
    """Рёбра графа по событиям до батча, степени вершин и обрезанные списки соседей."""
    f, b = fold, batch_time
    con.execute(f"CREATE OR REPLACE TEMP TABLE g_grp AS SELECT DISTINCT mc, reg FROM requests WHERE fold = {f}")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE g_edges AS
        SELECT e.user_id AS u, e.item_id AS i, e.mc, e.reg, max(e.ts) AS t
        FROM events e JOIN g_grp USING (mc, reg)
        WHERE e.ts < {b}
        GROUP BY 1, 2, 3, 4
    """)
    con.execute(f"CREATE OR REPLACE TABLE g_ideg_{f} AS SELECT i, count(DISTINCT u) AS d FROM g_edges GROUP BY 1")
    con.execute(f"CREATE OR REPLACE TABLE g_udeg_{f} AS SELECT u, mc, reg, count(*) AS d FROM g_edges GROUP BY ALL")
    con.execute(f"""
        CREATE OR REPLACE TABLE g_iu_{f} AS
        SELECT i, u FROM (SELECT i, u, max(t) AS t FROM g_edges GROUP BY 1, 2)
        QUALIFY row_number() OVER (PARTITION BY i ORDER BY t DESC, u) <= {GRAPH_USERS}
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE g_ui_{f} AS
        SELECT u, mc, reg, i FROM g_edges
        QUALIFY row_number() OVER (PARTITION BY u, mc, reg ORDER BY t DESC, i) <= {GRAPH_ITEMS}
    """)
    con.execute("DROP TABLE g_edges")


def scores(con, fold: int, hist_sources: int) -> None:
    """Скоры графа для запросов из req, результат кладу во временную таблицу g_score(rid, item_id, s, n_paths)."""
    f = fold
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE g_front AS
        WITH seeds AS (
            SELECT rid, anchor AS i, user_id, {SEED_WEIGHT}::BIGINT AS ws FROM req
            UNION ALL
            SELECT h.rid, h.item_id, r.user_id, ({SEED_WEIGHT} // h.h_rank)::BIGINT
            FROM uh_{f} h JOIN req r USING (rid) WHERE h.h_rank <= {hist_sources}
        )
        SELECT s.rid, c.u, sum(s.ws * {SCALE} // d.d) AS w
        FROM seeds s JOIN g_iu_{f} c ON c.i = s.i JOIN g_ideg_{f} d ON d.i = s.i
        WHERE c.u <> s.user_id
        GROUP BY 1, 2
        QUALIFY row_number() OVER (PARTITION BY s.rid ORDER BY w DESC, c.u) <= {GRAPH_FRONTIER}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE g_score AS
        SELECT x.rid, x.i AS item_id, x.w / pow(d.d, {GRAPH_BETA}) AS s, x.n_paths
        FROM (
            SELECT g.rid, ui.i, sum(g.w // ud.d) AS w, count(*) AS n_paths
            FROM g_front g JOIN req r ON r.rid = g.rid
            JOIN g_ui_{f} ui ON ui.u = g.u AND ui.mc = r.mc AND ui.reg = r.reg
            JOIN g_udeg_{f} ud ON ud.u = g.u AND ud.mc = r.mc AND ud.reg = r.reg
            GROUP BY 1, 2
        ) x JOIN g_ideg_{f} d ON d.i = x.i
    """)
    con.execute("DROP TABLE g_front")
