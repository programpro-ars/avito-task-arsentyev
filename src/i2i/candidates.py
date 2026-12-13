"""Кандидаты для запросов фолда. Что значит каждый источник, расписано в config.yaml.

Все источники фильтрую одинаково: активное объявление той же микрокатегории и региона, не анкор
и не то, по которому пользователь уже писал. prepare() считает общее для всего фолда, а build()
работает с куском запросов, иначе тест (539K запросов) целиком не посчитать.
"""
from . import covis, graph
from .data import DAY, HOUR

BATCH_LAG = 6 * HOUR
HIST_SOURCES = 10  # сколько последних объявлений истории беру источниками для co-vis и графа


def fold_times(con, fold: int) -> tuple[int, int]:
    cutoff = con.execute(f"SELECT any_value(cutoff) FROM requests WHERE fold = {fold}").fetchall()[0][0]
    return cutoff, cutoff - BATCH_LAG


def prepare(con, fold: int, sizes: dict) -> None:
    f = fold
    cutoff, b = fold_times(con, f)
    con.execute(f"""
        CREATE OR REPLACE TABLE excl_{f} AS
        SELECT DISTINCT user_id, item_id FROM events
        WHERE et = 2 AND ts < {cutoff} AND user_id IN (SELECT user_id FROM requests WHERE fold = {f})
    """)

    # история пользователя в группе анкора до момента анкора включительно, сам анкор не беру
    con.execute(f"""
        CREATE OR REPLACE TABLE uh_{f} AS
        SELECT r.rid, e.item_id,
            count(*) FILTER (WHERE e.et = 0) AS n_v,
            count(*) FILTER (WHERE e.et = 1) AS n_f,
            -- насколько свежий интерес: касания за час, 6 часов и сутки до анкора, плюс число разных дней
            count(*) FILTER (WHERE e.ts >= r.t_a - {HOUR}) AS n_1h,
            count(*) FILTER (WHERE e.ts >= r.t_a - 6 * {HOUR}) AS n_6h,
            count(*) FILTER (WHERE e.ts >= r.t_a - {DAY}) AS n_1d,
            count(*) FILTER (WHERE e.et = 1 AND e.ts >= r.t_a - {DAY}) AS n_f1d,
            count(DISTINCT e.ts // {DAY}) AS n_days,
            max(e.ts) AS t_last, min(e.ts) AS t_first,
            row_number() OVER (PARTITION BY r.rid ORDER BY max(e.ts) DESC, e.item_id) AS h_rank
        FROM requests r
        JOIN events e ON e.user_id = r.user_id AND e.ts <= r.t_a AND e.et <= 1
        JOIN catalog k ON k.item_id = e.item_id AND k.mc = r.mc AND k.reg = r.reg
        WHERE r.fold = {f} AND e.item_id <> r.anchor
        GROUP BY r.rid, e.item_id
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cv_sources AS
        SELECT anchor AS item_id FROM requests WHERE fold = {f}
        UNION SELECT item_id FROM uh_{f} WHERE h_rank <= {HIST_SOURCES}
    """)
    covis.build_item_stats(con, f, b)
    covis.build_covis(con, f, b, "cv_sources", top_n=max(sizes['vv'], sizes['vm'], sizes['mm'], sizes['vvh']))
    graph.prepare(con, f, b)
    if sizes['vvo'] or sizes['vvoh']:
        covis.build_online(con, f, b, cutoff, "cv_sources")

    # онлайн-счётчики: события по часам от батча до cutoff
    con.execute(f"""
        CREATE OR REPLACE TABLE online_{f} AS
        SELECT item_id, ((ts - {b}) // {HOUR})::INTEGER AS hb,
            count(*) FILTER (WHERE et = 0) AS v, count(*) FILTER (WHERE et = 1) AS fv,
            count(*) FILTER (WHERE et = 2) AS m
        FROM events WHERE ts >= {b} AND ts < {cutoff}
        GROUP BY 1, 2
    """)
    # популярность за сутки до батча, сообщение весит больше просмотра
    con.execute(f"""
        CREATE OR REPLACE TABLE pop_{f} AS
        SELECT k.item_id, k.mc, k.reg, k.loc, s.v_1d + 3 * s.f_1d + 10 * s.m_1d AS p
        FROM item_stats_{f} s JOIN catalog k USING (item_id)
        WHERE s.v_1d + s.f_1d + s.m_1d > 0
    """)
    # тренд считаю только по часам, которые закончились до часа анкора. Топ беру с запасом +5,
    # потому что часть отсеет фильтр допустимости в build()
    con.execute(f"""
        CREATE OR REPLACE TABLE trend_{f} AS
        WITH hb AS (
            SELECT DISTINCT mc, loc, ((t_a - {b}) // {HOUR})::INTEGER AS h FROM requests WHERE fold = {f}
        )
        SELECT hb.mc, hb.loc, hb.h, o.item_id, sum(o.v + 3 * o.fv + 10 * o.m) AS p
        FROM hb JOIN catalog k ON k.mc = hb.mc AND k.loc = hb.loc
        JOIN online_{f} o ON o.item_id = k.item_id AND o.hb < hb.h
        GROUP BY 1, 2, 3, 4
        QUALIFY row_number() OVER (PARTITION BY hb.mc, hb.loc, hb.h ORDER BY p DESC, o.item_id)
                <= {sizes['trend'] + 5}
    """)


def select_requests(con, fold: int, chunk: tuple[int, int] | None = None) -> None:
    """Кладёт в req запросы фолда (или кусок по диапазону rid), дальше build и features работают с этой таблицей."""
    where = f"AND rid >= {chunk[0]} AND rid < {chunk[1]}" if chunk else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE req AS SELECT * FROM requests WHERE fold = {fold} {where}")


def build(con, fold: int, sizes: dict, chunk: tuple[int, int] | None = None) -> None:
    """Собирает cand_{fold} для всех запросов фолда или только для куска chunk."""
    f = fold
    _, b = fold_times(con, f)
    select_requests(con, f, chunk)
    graph.scores(con, f, HIST_SOURCES)  # g_score нужен и как источник, и потом как признак для всех кандидатов

    src = {}
    src['hist'] = f"SELECT rid, item_id, -h_rank AS s FROM uh_{f} WHERE h_rank <= {sizes['hist']}"
    for name in ('vv', 'vm', 'mm'):
        src[name] = f"""
            SELECT r.rid, c.b AS item_id, c.w AS s FROM req r JOIN cv_{name}_{f} c ON c.a = r.anchor"""
    # чем старее объявление в истории, тем меньше вклад: 2520 // ранг. Веса целые, чтобы сумма
    # не зависела от порядка сложения
    src['vvh'] = f"""
        SELECT h.rid, c.b AS item_id, sum(c.w * (2520 // h.h_rank)) AS s
        FROM uh_{f} h JOIN cv_vv_{f} c ON c.a = h.item_id
        WHERE h.h_rank <= {HIST_SOURCES} AND h.rid IN (SELECT rid FROM req)
        GROUP BY 1, 2"""
    hb = f"((r.t_a - {b}) // {HOUR})::INTEGER"  # час анкора от батча, онлайн-пары беру только из часов раньше него
    if sizes['vvo']:
        src['vvo'] = f"""
            SELECT r.rid, o.b AS item_id, sum(o.w) AS s FROM req r JOIN ocv_{f} o ON o.a = r.anchor AND o.hb < {hb}
            GROUP BY 1, 2"""
    if sizes['vvoh']:
        src['vvoh'] = f"""
            SELECT r.rid, o.b AS item_id, sum(o.w * (2520 // h.h_rank)) AS s
            FROM req r JOIN uh_{f} h ON h.rid = r.rid AND h.h_rank <= {HIST_SOURCES}
            JOIN ocv_{f} o ON o.a = h.item_id AND o.hb < {hb}
            GROUP BY 1, 2"""
    src['rp3'] = "SELECT rid, item_id, s FROM g_score"
    # популярное тоже беру с запасом +5, часть отсеет фильтр ниже
    src['pop_loc'] = f"""
        SELECT r.rid, p.item_id, p.p AS s FROM req r
        JOIN (SELECT * FROM pop_{f}
              QUALIFY row_number() OVER (PARTITION BY mc, loc ORDER BY p DESC, item_id) <= {sizes['pop_loc'] + 5}) p
          ON p.mc = r.mc AND p.loc = r.loc"""
    src['pop_reg'] = f"""
        SELECT r.rid, p.item_id, p.p AS s FROM req r
        JOIN (SELECT * FROM pop_{f}
              QUALIFY row_number() OVER (PARTITION BY mc, reg ORDER BY p DESC, item_id) <= {sizes['pop_reg'] + 5}) p
          ON p.mc = r.mc AND p.reg = r.reg"""
    src['trend'] = f"""
        SELECT r.rid, t.item_id, t.p AS s FROM req r
        JOIN trend_{f} t ON t.mc = r.mc AND t.loc = r.loc AND t.h = ((r.t_a - {b}) // {HOUR})::INTEGER"""

    # каждый источник фильтрую и режу до топ-N по его собственному скору
    for name, sql in src.items():
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE s_{name} AS
            SELECT x.rid, x.item_id, x.s,
                   row_number() OVER (PARTITION BY x.rid ORDER BY x.s DESC, x.item_id) AS rk
            FROM ({sql}) x
            JOIN req r ON r.rid = x.rid
            JOIN catalog k ON k.item_id = x.item_id AND k.mc = r.mc AND k.reg = r.reg
            WHERE x.item_id <> r.anchor
              AND NOT EXISTS (SELECT 1 FROM excl_{f} e WHERE e.user_id = r.user_id AND e.item_id = x.item_id)
            QUALIFY rk <= {sizes[name]}
        """)

    union = " UNION ".join(f"SELECT rid, item_id FROM s_{n}" for n in src)
    joins = "\n".join(f"LEFT JOIN s_{n} ON s_{n}.rid = u.rid AND s_{n}.item_id = u.item_id" for n in src)
    cols = ", ".join(f"s_{n}.s AS {n}_s, s_{n}.rk AS {n}_rk" for n in src)
    con.execute(f"""
        CREATE OR REPLACE TABLE cand_{f} AS
        SELECT u.rid, u.item_id, {cols}
        FROM ({union}) u
        {joins}
    """)
