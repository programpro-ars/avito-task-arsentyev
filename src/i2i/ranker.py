"""LightGBM lambdarank. Скор усредняю по трём моделям с разными сидами, так стабильнее."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PARAMS = dict(
    objective="lambdarank",
    metric="ndcg",
    eval_at=[10],
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)


def load(con, folds: list[int], columns: list[str],
         positive_groups_only: bool = False, max_neg: int | None = None) -> pd.DataFrame:
    """Признаки фолдов. Для обучения оставляю только запросы, где среди кандидатов есть позитив,
    и, если задан max_neg, режу негативы до max_neg на запрос (по хэшу, чтобы выборка была детерминированной)."""
    cols = ", ".join(["rid", "item_id"] + columns + ["target"])
    sql = " UNION ALL ".join(f"SELECT {cols} FROM feat_{f}" for f in folds)
    where = []
    if positive_groups_only:
        where.append("max(target) OVER (PARTITION BY rid) > 0")
    if max_neg:
        where.append(f"(target = 1 OR row_number() OVER (PARTITION BY rid, target ORDER BY hash(rid, item_id)) <= {max_neg})")
    qualify = ("QUALIFY " + " AND ".join(where)) if where else ""
    return con.execute(f"SELECT * FROM ({sql}) {qualify} ORDER BY rid, item_id").df()


def matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """В float32, NULL становятся NaN, с ними LightGBM разбирается сам."""
    return df[columns].astype("float32").to_numpy()


def train(df: pd.DataFrame, columns: list[str], rounds: int, seeds: list[int], threads: int,
          log=print) -> list[lgb.Booster]:
    groups = df.groupby("rid", sort=False).size().to_numpy()
    data = lgb.Dataset(matrix(df, columns), df["target"].to_numpy(), group=groups, feature_name=columns,
                       free_raw_data=False)
    models = []
    for seed in seeds:
        p = {**PARAMS, "seed": 42 + seed, "num_threads": threads}
        models.append(lgb.train(p, data, num_boost_round=rounds))
        log(f"  модель с сидом {seed} готова")
    return models


def predict(models: list[lgb.Booster], x: np.ndarray, threads: int) -> np.ndarray:
    return np.mean([m.predict(x, num_threads=threads) for m in models], axis=0)


def save(models: list[lgb.Booster], work: Path) -> None:
    for i, m in enumerate(models):
        m.save_model(str(work / f"ranker_{i}.txt"))
