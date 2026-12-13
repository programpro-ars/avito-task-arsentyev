"""Признаки для пар (запрос, кандидат).

Всё считаю на момент анкора: батчевые статистики до batch_time, онлайн-счётчики по часам,
закончившимся до анкора, историю пользователя до анкора включительно.
"""
from .candidates import HIST_SOURCES, fold_times
from .data import DAY, HOUR

ITEM_STATS = ["v_all", "f_all", "m_all", "v_1d", "f_1d", "m_1d", "v_7d", "m_7d", "users_all"]
REL_FEATURES = ["vv_s", "vvh_s", "vv_cos", "vvh_norm", "c_users_all", "c_v_1d", "c_on_v", "c_conv_7d",
                "rp3_all", "vmh_s", "vvh_cnt"]


def build(con, fold: int, with_target: bool = True, sasrec: bool = True) -> None:
    """Строит feat_{fold} по кандидатам cand_{fold} для запросов из req."""
    f = fold
    cutoff, b = fold_times(con, f)

    # контекст запроса: насколько пользователь активен до анкора, ниже ещё размер пула
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE rctx AS
        SELECT r.rid, r.user_id, r.anchor, r.t_a, r.mc, r.reg, r.loc,
            ((r.t_a - {b}) // {HOUR})::INTEGER AS hb,
            count(e.item_id) AS u_events,
            count(e.item_id) FILTER (WHERE e.ts >= r.t_a - {DAY}) AS u_events_1d,
            count(e.item_id) FILTER (WHERE e.et = 2) AS u_msgs,
            count(e.item_id) FILTER (WHERE e.et = 1) AS u_favs,
            count(DISTINCT e.mc) AS u_mcs,
            -- насколько пользователь уже «в поиске» в группе анкора (та же микрокатегория и регион)
            count(e.item_id) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg) AS u_grp_events,
            count(e.item_id) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg AND e.et = 2) AS u_grp_msgs,
            count(e.item_id) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg AND e.et = 1) AS u_grp_favs,
            count(e.item_id) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg AND e.et = 2
                                     AND e.ts >= r.t_a - {DAY}) AS u_grp_msgs_1d,
            max(e.ts) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg AND e.et = 2) AS grp_last_msg,
            count(e.item_id) FILTER (WHERE e.mc = r.mc AND e.et = 2) AS u_mc_msgs,
            count(e.item_id) FILTER (WHERE e.ts >= r.t_a - 6 * {HOUR}) AS u_events_6h,
            count(e.item_id) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg AND e.ts >= r.t_a - {HOUR}) AS u_grp_events_1h,
            count(DISTINCT e.item_id) FILTER (WHERE e.mc = r.mc AND e.reg = r.reg AND e.ts >= r.t_a - {DAY}) AS u_grp_items_1d,
            count(e.item_id) FILTER (WHERE e.item_id = r.anchor AND e.et = 0) AS a_user_views,
            count(e.item_id) FILTER (WHERE e.item_id = r.anchor AND e.et = 1) AS a_user_favs
        FROM req r
        LEFT JOIN events e ON e.user_id = r.user_id AND e.ts <= r.t_a
        GROUP BY ALL
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE pool AS
        SELECT mc, reg, count(*) AS pool_reg FROM catalog GROUP BY 1, 2
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE pool_loc AS
        SELECT mc, loc, count(*) AS pool_loc FROM catalog GROUP BY 1, 2
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE uh_cnt AS
        SELECT rid, count(*) AS u_group_items FROM uh_{f} WHERE rid IN (SELECT rid FROM req) GROUP BY 1
    """)
    # сколько объявлений из истории в группе лежит в той же локации, что и кандидат
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE uloc AS
        SELECT h.rid, k.loc, count(*) AS n FROM uh_{f} h JOIN catalog k USING (item_id)
        WHERE h.rid IN (SELECT rid FROM req) GROUP BY 1, 2
    """)
    # место кандидата в топе популярного по его микрокатегории и локации (по батчу)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE locrank AS
        SELECT s.item_id, row_number() OVER (
            PARTITION BY k.mc, k.loc ORDER BY s.v_1d + 3 * s.f_1d + 10 * s.m_1d DESC, s.users_all DESC, s.item_id
        ) AS c_loc_rank
        FROM item_stats_{f} s JOIN catalog k USING (item_id)
    """)

    # связь кандидата с последними объявлениями истории. По co-vis: сколько из них связано, самая сильная
    # связь и ранг самого свежего из связанных. По vm и mm: сумма весов с затуханием 2520 // ранг, как в vvh
    hist = f"FROM uh_{f} h JOIN cv_{{m}}_{f} v ON v.a = h.item_id WHERE h.h_rank <= {HIST_SOURCES} AND h.rid IN (SELECT rid FROM req)"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE hcv AS
        WITH x AS (
            SELECT h.rid, v.b AS item_id, h.h_rank, v.w AS wv, NULL::BIGINT AS wm, NULL::BIGINT AS wmm {hist.format(m='vv')}
            UNION ALL SELECT h.rid, v.b, h.h_rank, NULL, v.w, NULL {hist.format(m='vm')}
            UNION ALL SELECT h.rid, v.b, h.h_rank, NULL, NULL, v.w {hist.format(m='mm')}
        )
        SELECT x.rid, x.item_id, count(wv) AS vvh_cnt, max(wv) AS vvh_max,
            min(h_rank) FILTER (WHERE wv IS NOT NULL) AS vvh_best_rank,
            sum(wm * (2520 // h_rank)) AS vmh_s, sum(wmm * (2520 // h_rank)) AS mmh_s
        FROM x JOIN cand_{f} c ON c.rid = x.rid AND c.item_id = x.item_id
        GROUP BY 1, 2
    """)

    sources = [c[:-3] for c, in con.execute(f"SELECT column_name FROM (DESCRIBE cand_{f})").fetchall()
               if c.endswith("_rk")]
    src_cols = ", ".join(f"c.{s}_s, c.{s}_rk" for s in sources)
    n_src = " + ".join(f"({s}_rk IS NOT NULL)::INTEGER" for s in sources)
    # sas_score заранее строит sasrec.Scorer.score для тех же запросов
    sas_col = ", ss.s AS sas_s" if sasrec else ""
    sas_join = "LEFT JOIN sas_score ss ON ss.rid = c.rid AND ss.item_id = c.item_id" if sasrec else ""
    stats = lambda p, alias: ", ".join(f"{alias}.{s} AS {p}{s}" for s in ITEM_STATS)
    target = ", (t.item_id IS NOT NULL)::INTEGER AS target" if with_target else ""
    target_join = (f"LEFT JOIN targets t ON t.fold = {f} AND t.rid = c.rid AND t.item_id = c.item_id"
                   if with_target else "")

    con.execute(f"""
        CREATE OR REPLACE TABLE feat_{f} AS
        SELECT c.rid, c.item_id, {src_cols},
            {n_src} AS n_sources,
            -- история пользователя по кандидату
            h.n_v AS h_views, h.n_f AS h_favs,
            (r.t_a - h.t_last) / {HOUR} AS h_since_last_h,
            (r.t_a - h.t_first) / {HOUR} AS h_since_first_h,
            coalesce(h.n_1h, 0) AS h_1h, coalesce(h.n_6h, 0) AS h_6h, coalesce(h.n_1d, 0) AS h_1d,
            coalesce(h.n_f1d, 0) AS h_favs_1d, coalesce(h.n_days, 0) AS h_days,
            -- кандидат, батчевые счётчики
            {stats('c_', 's')},
            -- конверсию сглаживаю, иначе у объявлений с парой просмотров выходит ровно 0 или 1
            (s.m_7d + 0.1) / (s.v_7d + 10.0) AS c_conv_7d,
            ({b} - s.first_seen) / {HOUR} AS c_age_h,
            ({b} - s.last_seen) / {HOUR} AS c_idle_h,
            -- кандидат, онлайн-счётчики до анкора
            coalesce(o.v, 0) AS c_on_v, coalesce(o.fv, 0) AS c_on_f, coalesce(o.m, 0) AS c_on_m,
            (s.item_id IS NULL)::INTEGER AS c_is_new,
            -- анкор
            {stats('a_', 'sa')},
            ({b} - sa.first_seen) / {HOUR} AS a_age_h,
            (sa.m_7d + 0.1) / (sa.v_7d + 10.0) AS a_conv_7d,
            -- анкор и кандидат
            (k.loc = r.loc)::INTEGER AS same_loc,
            c.vv_s / sqrt(greatest(sa.users_all, 1) * greatest(s.users_all, 1)) AS vv_cos,
            c.vvh_s / sqrt(greatest(s.users_all, 1)) AS vvh_norm,
            coalesce(ul.n, 0) AS u_loc_items,
            coalesce(lr.c_loc_rank, 1000000) AS c_loc_rank,
            coalesce(o.v, 0) / (coalesce(s.v_1d, 0) + 1.0) AS c_on_ratio,
            -- тренд: последние сутки против среднего дня за неделю, тоже сглаженный
            (7 * s.v_1d + 1.0) / (s.v_7d + 7.0) AS c_trend_v,
            (7 * s.m_1d + 0.1) / (s.m_7d + 0.7) AS c_trend_m,
            coalesce(hc.vvh_cnt, 0) AS vvh_cnt, hc.vvh_max, hc.vvh_best_rank, hc.vmh_s, hc.mmh_s,
            -- контекст запроса
            r.mc, r.u_events, r.u_events_1d, r.u_msgs, r.u_favs, r.u_mcs,
            r.u_grp_events, r.u_grp_msgs, r.u_grp_favs, r.u_grp_msgs_1d, (r.t_a - r.grp_last_msg) / {HOUR} AS u_grp_msg_ago_h, r.u_mc_msgs,
            r.u_events_6h, r.a_user_views, r.a_user_favs, r.u_grp_events_1h, r.u_grp_items_1d,
            coalesce(uc.u_group_items, 0) AS u_group_items,
            ({cutoff} - r.t_a) / {HOUR} AS to_cutoff_h,
            p.pool_reg, pl.pool_loc,
            -- скор графа и число путей есть у всех кандидатов, а не только у тех, что пришли из rp3
            g.s AS rp3_all, g.n_paths AS rp3_paths
            {sas_col}
            {target}
        FROM cand_{f} c
        JOIN rctx r ON r.rid = c.rid
        JOIN catalog k ON k.item_id = c.item_id
        LEFT JOIN uh_{f} h ON h.rid = c.rid AND h.item_id = c.item_id
        LEFT JOIN item_stats_{f} s ON s.item_id = c.item_id
        LEFT JOIN item_stats_{f} sa ON sa.item_id = r.anchor
        LEFT JOIN (
            SELECT x.rid, x.item_id, sum(o.v) AS v, sum(o.fv) AS fv, sum(o.m) AS m
            FROM cand_{f} x JOIN rctx q ON q.rid = x.rid
            JOIN online_{f} o ON o.item_id = x.item_id AND o.hb < q.hb
            GROUP BY 1, 2
        ) o ON o.rid = c.rid AND o.item_id = c.item_id
        LEFT JOIN uh_cnt uc ON uc.rid = c.rid
        LEFT JOIN uloc ul ON ul.rid = c.rid AND ul.loc = k.loc
        LEFT JOIN locrank lr ON lr.item_id = c.item_id
        LEFT JOIN hcv hc ON hc.rid = c.rid AND hc.item_id = c.item_id
        JOIN pool p ON p.mc = r.mc AND p.reg = r.reg
        JOIN pool_loc pl ON pl.mc = k.mc AND pl.loc = k.loc
        LEFT JOIN g_score g ON g.rid = c.rid AND g.item_id = c.item_id
        {sas_join}
        {target_join}
    """)
    # относительные признаки внутри запроса, так деревьям проще сравнивать кандидатов друг с другом
    rel = ", ".join(
        f"{col} / nullif(max({col}) OVER w, 0) AS {col}_rel, "
        f"rank() OVER (PARTITION BY rid ORDER BY {col} DESC NULLS LAST) AS {col}_qrk"
        for col in REL_FEATURES)
    if sasrec:  # скор SASRec бывает отрицательным, поэтому вместо доли от максимума беру отставание от него
        rel += (", sas_s - max(sas_s) OVER w AS sas_gap,"
                " rank() OVER (PARTITION BY rid ORDER BY sas_s DESC NULLS LAST) AS sas_qrk")
    con.execute(f"""
        CREATE OR REPLACE TABLE feat_{f} AS
        SELECT *, {rel} FROM feat_{f}
        WINDOW w AS (PARTITION BY rid)
        ORDER BY rid, item_id
    """)


def feature_columns(con, fold: int) -> list[str]:
    cols = [r[0] for r in con.execute(f"DESCRIBE feat_{fold}").fetchall()]
    return [c for c in cols if c not in ("rid", "item_id", "target")]
