"""Статистики объявлений и co-visitation для фолда.

Всё считаю по событиям до батча (cutoff - 6 ч), как при пересчёте раз в несколько часов.
Исключение только build_online.
"""
from .data import DAY, HOUR

VV_NEIGHBORS = 30        # сколько соседних событий в последовательности смотрю
VV_WINDOW = 30 * DAY     # максимальный разрыв между событиями пары
VM_WINDOW = DAY          # просмотр -> сообщение
MM_WINDOW = 7 * DAY      # сообщение -> сообщение
ONLINE_NEIGHBORS = 10    # то же для онлайн co-vis
ONLINE_WINDOW = DAY      # и окно для онлайн co-vis


def build_item_stats(con, fold: int, batch_time: int) -> None:
    """Счётчики по объявлениям на момент батча, по ним потом считаю популярность, конверсию и «возраст»."""
    b = batch_time
    con.execute(f"""
        CREATE OR REPLACE TABLE item_stats_{fold} AS
        SELECT item_id,
            count(*) FILTER (WHERE et = 0) AS v_all,
            count(*) FILTER (WHERE et = 1) AS f_all,
            count(*) FILTER (WHERE et = 2) AS m_all,
            count(*) FILTER (WHERE et = 0 AND ts >= {b - DAY}) AS v_1d,
            count(*) FILTER (WHERE et = 1 AND ts >= {b - DAY}) AS f_1d,
            count(*) FILTER (WHERE et = 2 AND ts >= {b - DAY}) AS m_1d,
            count(*) FILTER (WHERE et = 0 AND ts >= {b - 7 * DAY}) AS v_7d,
            count(*) FILTER (WHERE et = 2 AND ts >= {b - 7 * DAY}) AS m_7d,
            count(DISTINCT user_id) AS users_all,
            min(ts) AS first_seen,
            max(ts) AS last_seen
        FROM events WHERE ts < {b}
        GROUP BY item_id
    """)


def build_covis(con, fold: int, batch_time: int, sources: str, top_n: int = 50) -> None:
    """Матрицы vv, vm, mm для объявлений из таблицы `sources` (колонка item_id).

    vv: смотрели рядом (до 30 соседних событий, разрыв не больше 30 дней). vm: посмотрели a и в течение
    суток написали по b. mm: написали и по a, и по b в пределах недели. Пары беру только внутри одной
    микрокатегории и региона, вес пары равен числу разных пользователей.
    """
    b = batch_time
    leads = ", ".join(f"lead(i, {k}) OVER w AS i{k}, lead(t, {k}) OVER w AS t{k}"
                      for k in range(1, VV_NEIGHBORS + 1))
    pairs = " UNION ALL ".join(
        f"SELECT u, i AS a, i{k} AS b FROM x WHERE i{k} IS NOT NULL AND t{k} - t <= {VV_WINDOW} AND i{k} <> i"
        for k in range(1, VV_NEIGHBORS + 1))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE vv_pairs AS
        WITH seq AS (
            SELECT user_id AS u, item_id AS i, ts AS t, mc, reg FROM events
            WHERE et <= 1 AND ts < {b}
            QUALIFY lag(item_id) OVER (PARTITION BY user_id, mc, reg ORDER BY ts, item_id)
                    IS DISTINCT FROM item_id
        ),
        x AS (SELECT u, i, t, {leads} FROM seq WINDOW w AS (PARTITION BY u, mc, reg ORDER BY t, i))
        {pairs}
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE cv_vv_{fold} AS
        SELECT a, b, count(DISTINCT u) AS w FROM (
            SELECT u, a, b FROM vv_pairs UNION ALL SELECT u, b AS a, a AS b FROM vv_pairs
        ) p
        WHERE a IN (SELECT item_id FROM {sources})
        GROUP BY a, b
        QUALIFY row_number() OVER (PARTITION BY a ORDER BY w DESC, b) <= {top_n}
    """)
    con.execute("DROP TABLE vv_pairs")

    con.execute(f"""
        CREATE OR REPLACE TABLE cv_vm_{fold} AS
        WITH m AS (SELECT user_id AS u, item_id AS b, ts AS tm, mc, reg FROM events WHERE et = 2 AND ts < {b}),
             v AS (SELECT user_id AS u, item_id AS a, ts AS tv, mc, reg FROM events
                   WHERE et <= 1 AND ts < {b} AND item_id IN (SELECT item_id FROM {sources}))
        SELECT v.a, m.b, count(DISTINCT m.u) AS w
        FROM m JOIN v ON v.u = m.u AND v.mc = m.mc AND v.reg = m.reg
             AND v.tv <= m.tm AND v.tv >= m.tm - {VM_WINDOW}
        WHERE v.a <> m.b
        GROUP BY 1, 2
        QUALIFY row_number() OVER (PARTITION BY a ORDER BY w DESC, b) <= {top_n}
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE cv_mm_{fold} AS
        WITH m AS (SELECT user_id AS u, item_id AS i, ts AS t, mc, reg FROM events WHERE et = 2 AND ts < {b})
        SELECT x.i AS a, y.i AS b, count(DISTINCT x.u) AS w
        FROM m x JOIN m y ON x.u = y.u AND x.mc = y.mc AND x.reg = y.reg
             AND abs(x.t - y.t) <= {MM_WINDOW} AND x.i <> y.i
        WHERE x.i IN (SELECT item_id FROM {sources})
        GROUP BY 1, 2
        QUALIFY row_number() OVER (PARTITION BY a ORDER BY w DESC, b) <= {top_n}
    """)


def build_online(con, fold: int, batch_time: int, cutoff: int, sources: str) -> None:
    """Онлайн co-vis: те же пары «смотрели рядом», но по событиям после батча, с разбивкой по часам.
    Запрос видит только часы, которые закончились до анкора. Нужен для свежих объявлений."""
    b = batch_time
    leads = ", ".join(f"lead(i, {k}) OVER w AS i{k}, lead(t, {k}) OVER w AS t{k}"
                      for k in range(1, ONLINE_NEIGHBORS + 1))
    pairs = " UNION ALL ".join(
        f"SELECT u, i AS a, i{k} AS b, t{k} AS t2 FROM x WHERE i{k} IS NOT NULL AND t{k} - t <= {ONLINE_WINDOW}"
        f" AND i{k} <> i AND t{k} >= {b}" for k in range(1, ONLINE_NEIGHBORS + 1))
    con.execute(f"""
        CREATE OR REPLACE TABLE ocv_{fold} AS
        WITH seq AS (
            SELECT user_id AS u, item_id AS i, ts AS t, mc, reg FROM events
            WHERE et <= 1 AND ts >= {b - ONLINE_WINDOW} AND ts < {cutoff}
            QUALIFY lag(item_id) OVER (PARTITION BY user_id, mc, reg ORDER BY ts, item_id)
                    IS DISTINCT FROM item_id
        ),
        x AS (SELECT u, i, t, {leads} FROM seq WINDOW w AS (PARTITION BY u, mc, reg ORDER BY t, i)),
        p AS ({pairs})
        SELECT a, b, ((t2 - {b}) // {HOUR})::INTEGER AS hb, count(DISTINCT u) AS w
        FROM (SELECT u, a, b, t2 FROM p UNION ALL SELECT u, b AS a, a AS b, t2 FROM p)
        WHERE a IN (SELECT item_id FROM {sources})
        GROUP BY 1, 2, 3
    """)
