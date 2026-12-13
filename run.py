"""Весь пайплайн от parquet до answer.csv: фолды, кандидаты, признаки, LightGBM.

    python run.py --export-seq    # 1) выгрузить последовательности для SASRec в work/seq (один раз)
    python train_sasrec.py --data work/seq --out work/sasrec    # 2) на GPU, у меня час-полтора на фолд
    python run.py --validate      # валидация: учу на фолдах 2–9, метрики считаю на фолде 1
    python run.py                 # учу на фолдах 1–8 и пишу ответы для теста
    python run.py --skip-prepare  # если база уже собрана, данные заново не гружу
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from i2i import candidates, data, features, folds, metrics, predict, ranker, sasrec  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scorer(cfg: dict, fold: int) -> sasrec.Scorer:
    return sasrec.Scorer(Path(cfg["sasrec_dir"]) / f"sasrec_f{fold}.npz", threads=cfg["threads"])


def build_folds(con, cfg: dict, fold_ids: list[int]) -> None:
    for f in fold_ids:
        log(f"Фолд {f}: батч, граф, кандидаты, SASRec, признаки")
        candidates.prepare(con, f, cfg["candidates"])
        candidates.build(con, f, cfg["candidates"])
        s = scorer(cfg, f)
        s.score(con, f)
        del s
        features.build(con, f)


def train_ranker(con, cfg: dict, train_folds: list[int]):
    columns = features.feature_columns(con, train_folds[0])
    df = ranker.load(con, train_folds, columns, positive_groups_only=True, max_neg=cfg["max_neg"])
    log(f"Обучение ранкера: {len(df)} строк, {df.rid.nunique()} запросов, {len(columns)} признаков")
    r = cfg["ranker"]
    models = ranker.train(df, columns, r["rounds"], r["seeds"], cfg["threads"], log=log)
    return models, columns


def validate(con, cfg: dict) -> None:
    val_fold, train_folds = cfg["validation"]["fold"], cfg["validation"]["train_folds"]
    build_folds(con, cfg, [val_fold] + train_folds)
    models, columns = train_ranker(con, cfg, train_folds)

    n_req, n_cand = con.execute(f"SELECT count(DISTINCT rid), count(*) FROM cand_{val_fold}").fetchall()[0]
    cand = metrics.evaluate(con, val_fold, f"SELECT rid, item_id, 1 AS score FROM cand_{val_fold}", ks=(1000,))
    log(f"Кандидаты: {n_cand / n_req:.0f} на запрос, recall всех кандидатов {cand['recall_1000']:.4f}")

    def score(ms) -> str:
        con.register("val_pred", predict.score_features(con, f"feat_{val_fold}", ms, columns, cfg["threads"]))
        res = metrics.evaluate(con, val_fold, "SELECT * FROM val_pred")
        con.unregister("val_pred")
        return json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})

    for i, m in enumerate(models if len(models) > 1 else []):
        log(f"  модель {i}: {score([m])}")
    log(f"Валидация (среднее моделей): {score(models)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--export-seq", action="store_true")
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    path = lambda key: (ROOT / cfg[key]).resolve()  # noqa: E731
    work = path("work_dir")
    work.mkdir(parents=True, exist_ok=True)
    cfg["sasrec_dir"] = path("sasrec_dir")
    con = data.connect(work / "i2i.duckdb", threads=cfg["threads"], memory_limit=cfg["memory_limit"])
    train_folds = cfg["train_folds"]
    val_folds = [cfg["validation"]["fold"], *cfg["validation"]["train_folds"]]
    fold_ids = sorted(set(train_folds) | set(val_folds))

    if not args.skip_prepare:
        log("Загрузка данных, запросы и таргеты фолдов")
        data.prepare(con, path("data_dir"))
        folds.build_test_fold(con)
        for f in fold_ids:
            log(f"  {folds.build_fold(con, f)}")

    if args.export_seq:
        out = work / "seq"
        sasrec.export(con, out, {f: folds.fold_cutoff(f) - candidates.BATCH_LAG for f in [0] + fold_ids})
        log(f"Последовательности для SASRec: {out}. Дальше: python train_sasrec.py --data {out} "
            f"--out {cfg['sasrec_dir']} (GPU)")
        return

    need = val_folds if args.validate else [0] + train_folds
    missing = [f for f in need if not (cfg["sasrec_dir"] / f"sasrec_f{f}.npz").exists()]
    if missing:
        sys.exit(f"Нет весов SASRec для фолдов {missing} в {cfg['sasrec_dir']}: "
                 f"скачайте их из релиза репозитория или обучите (python run.py --export-seq, "
                 f"затем train_sasrec.py на GPU).")

    if args.validate:
        validate(con, cfg)
        return

    build_folds(con, cfg, train_folds)
    models, columns = train_ranker(con, cfg, train_folds)
    ranker.save(models, work)

    log("Тест: батч и граф")
    candidates.prepare(con, 0, cfg["candidates"])
    log("Тест: кандидаты, SASRec, признаки и скоринг частями")
    predict.predict_fold(con, 0, models, columns, cfg["candidates"], cfg["test_chunk"], cfg["threads"],
                         scorer=scorer(cfg, 0), log=log)
    log(f"Дополнено коротких списков: {predict.fill_short_lists(con, 0)}")

    out = path("out_dir")
    hashes = predict.write_answers(con, out)
    for name, public_only in (("answer.csv", True), ("answer_extra.csv", False)):
        log(f"{name}: {predict.check_answers(con, out / name, public_only)}")
        log(f"  sha256 {hashes[name]}")


if __name__ == "__main__":
    main()
