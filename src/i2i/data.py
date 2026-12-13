"""Гружу исходные parquet в локальную базу DuckDB."""
from pathlib import Path

import duckdb

HOUR = 3600
DAY = 24 * HOUR


def connect(db_path: Path, threads: int = 8, memory_limit: str = "10GB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path))
    con.execute(f"SET threads={threads}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def prepare(con: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE catalog AS
        SELECT item_id, microcat_id AS mc, region_id AS reg, location_id AS loc
        FROM read_parquet('{data_dir}/catalog.parquet')
    """)

    # время храню в целых секундах, так оно помещается в int32.
    # В истории ~1.7% событий полностью дублируются, их убирает DISTINCT
    con.execute(f"""
        CREATE OR REPLACE TABLE events AS
        SELECT DISTINCT
            user_id, item_id,
            (event_time_offset_us // 1000000)::INTEGER AS ts,
            -- et: 0 = просмотр, 1 = избранное, 2 = первое сообщение продавцу;
            -- дальше по коду et <= 1 значит «смотрел», et = 2 значит «писал»
            CASE event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1 ELSE 2 END::TINYINT AS et,
            microcat_id AS mc, region_id AS reg, location_id AS loc
        FROM read_parquet('{data_dir}/history.parquet')
    """)

    # в requests_extra лежат все тестовые запросы, а в requests только их публичная часть
    con.execute(f"""
        CREATE OR REPLACE TABLE test_requests AS
        SELECT x.request_id, x.user_id, x.anchor_item_id AS anchor,
               (x.anchor_view_offset_us // 1000000)::INTEGER AS t_a,
               (p.request_id IS NOT NULL) AS is_public
        FROM read_parquet('{data_dir}/requests_extra.parquet') x
        LEFT JOIN read_parquet('{data_dir}/requests.parquet') p USING (request_id)
    """)
