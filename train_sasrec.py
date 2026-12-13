"""Обучение SASRec по фолдам, нужен GPU (на P100/T4 у меня уходило час-полтора на фолд).

    python run.py --export-seq                       # work/seq: events_seq.parquet + folds.json
    python train_sasrec.py --data work/seq --out work/sasrec [--folds 0,1,2] [--device cuda]

Каждый фолд учу только на событиях до его batch_time, веса пишу в sasrec_f{fold}.npz. PyTorch нужен
только здесь, инференс в run.py на numpy. Готовые фолды пропускаются, так что обучение можно раскидать
по разным машинам и спокойно перезапускать.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# для детерминизма cuBLAS нужен фиксированный workspace, причём задать его надо до импорта torch
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from i2i.sasrec_train import CONFIG, make_sequences, save, train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="папка с events_seq.parquet и folds.json")
    p.add_argument("--out", required=True)
    p.add_argument("--folds", default=None, help="через запятую; по умолчанию все из folds.json")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    if a.device == "cuda":
        torch.backends.cudnn.benchmark = False
        # flash и mem-efficient attention недетерминированы, поэтому выключаю их
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)

    batch_times = json.load(open(data / "folds.json"))
    folds = a.folds.split(",") if a.folds else list(batch_times)
    ev = pd.read_parquet(data / "events_seq.parquet")  # user_id, item_id, ts, уже отсортировано по user_id, ts
    for fold in folds:
        path = out / f"sasrec_f{fold}.npz"
        if path.exists():
            print(f"фолд {fold}: {path} уже есть, пропускаю", flush=True)
            continue
        t0 = time.time()
        sub = ev[ev.ts < batch_times[fold]]
        # в словарь беру объявления, у которых до батча было хотя бы min_users пользователей
        nu = sub.groupby("item_id")["user_id"].nunique()
        items = np.sort(nu.index[nu >= CONFIG["min_users"]].to_numpy())
        idx = np.searchsorted(items, sub.item_id.to_numpy())
        idx = np.where((idx < len(items)) & (items[np.minimum(idx, len(items) - 1)] == sub.item_id.to_numpy()),
                       idx + 1, 0)
        keep = idx > 0
        users, seq_items = sub.user_id.to_numpy()[keep], idx[keep].astype(np.int32)
        # после фильтра по словарю появляются новые повторы подряд, их тоже схлопываю
        dup = np.r_[False, (users[1:] == users[:-1]) & (seq_items[1:] == seq_items[:-1])]
        users, seq_items = users[~dup], seq_items[~dup]
        seqs = make_sequences(users, seq_items, CONFIG["max_len"])
        freq = np.bincount(seq_items, minlength=len(items) + 1)
        print(f"фолд {fold}: объявлений {len(items)}, событий {len(seq_items)}, последовательностей {len(seqs)}",
              flush=True)
        model = train(seqs, len(items), freq, CONFIG, a.device, log=lambda m: print(m, flush=True))
        tmp = out / f"sasrec_f{fold}.tmp.npz"  # пишу через tmp, чтобы недописанный файл не сошёл за готовый фолд
        save(model.state_dict(), items, CONFIG, tmp)
        tmp.rename(path)
        print(f"фолд {fold}: сохранено за {time.time() - t0:.0f} с", flush=True)
        del model, seqs
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
