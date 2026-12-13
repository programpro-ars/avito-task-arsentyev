"""SASRec: выгрузка данных для обучения и предсказания на CPU.

Учу сеть на GPU в train_sasrec.py, а здесь та же сеть на numpy: в одном процессе с LightGBM torch
падает из-за конфликта OpenMP. Скор кандидата равен <h, e_item>, где h это состояние пользователя
на момент анкора. У объявлений вне словаря скора нет.
"""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
from scipy.special import erf


def export(con, out_dir: Path, batch_times: dict[int, int]) -> None:
    """Выгружает events_seq.parquet (повторы подряд схлопнуты) и folds.json с batch_time каждого фолда.
    При обучении фолда беру только ts < batch_time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_b = max(batch_times.values())
    con.execute(f"""
        COPY (
            SELECT user_id, item_id, ts FROM events WHERE ts < {max_b}
            QUALIFY lag(item_id) OVER (PARTITION BY user_id ORDER BY ts, et, item_id) IS DISTINCT FROM item_id
            ORDER BY user_id, ts, item_id
        ) TO '{out_dir}/events_seq.parquet' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
    """)
    json.dump({str(f): int(b) for f, b in sorted(batch_times.items())}, open(out_dir / "folds.json", "w"))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    v = np.square(x - m).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x @ w.T + b, через reshape, чтобы был один вызов BLAS."""
    return (x.reshape(-1, x.shape[-1]) @ w.T + b).reshape(*x.shape[:-1], w.shape[0])


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x * (1.0 / math.sqrt(2.0))))  # точная формула, как в nn.GELU(), не tanh-приближение


class Scorer:
    """Модель фолда из .npz (sasrec_train.save) вместе со словарём и векторами объявлений."""

    def __init__(self, path: Path, threads: int = 8):
        self.threads = threads
        z = np.load(path)
        self.cfg = json.loads(str(z["cfg"]))
        self.items = z["items"]                       # id объявлений словаря, отсортированы под searchsorted
        self.w = {k: z[k] for k in z.files if k not in ("items", "cfg")}
        self.vec = self.w["item.weight"][1:]          # строка i соответствует items[i], нулевую строку (паддинг) отрезаю

    def forward(self, seq: np.ndarray) -> np.ndarray:
        """seq (B, L) с паддингом нулями слева, на выходе состояние последней позиции (B, dim).
        То же, что SASRec.forward из sasrec_train в режиме eval, только в последнем блоке считаю
        одну последнюю позицию, остальные на выход всё равно не влияют."""
        w, d, heads, layers = self.w, self.cfg["dim"], self.cfg["heads"], self.cfg["layers"]
        bsz, n = seq.shape
        dh = d // heads
        x = w["item.weight"][seq] * math.sqrt(d) + w["pos.weight"][:n]
        # каузальная маска, паддинг закрыт как ключ. Диагональ оставляю, иначе у строки паддинга
        # не будет ни одного ключа и softmax выдаст NaN
        mask = np.tril(np.ones((n, n), dtype=bool)) & ((seq != 0)[:, None, :] | np.eye(n, dtype=bool))
        for i in range(layers):
            p = f"blocks.{i}."
            h = _layer_norm(x, w[p + "ln1.weight"], w[p + "ln1.bias"])
            qkv = _linear(h, w[p + "qkv.weight"], w[p + "qkv.bias"]).reshape(bsz, n, 3, heads, dh)
            q, k, v = qkv.transpose(2, 0, 3, 1, 4)    # (B, heads, n, dh)
            m = mask
            if i == layers - 1:
                q, x, m = q[:, :, -1:], x[:, -1:], mask[:, -1:]
            att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(dh))
            att = np.where(m[:, None], att, -np.inf)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            a = (att @ v).transpose(0, 2, 1, 3).reshape(bsz, -1, d)
            x = x + _linear(a, w[p + "proj.weight"], w[p + "proj.bias"])
            h = _gelu(_linear(_layer_norm(x, w[p + "ln2.weight"], w[p + "ln2.bias"]),
                              w[p + "ff.0.weight"], w[p + "ff.0.bias"]))
            x = x + _linear(h, w[p + "ff.3.weight"], w[p + "ff.3.bias"])
        return _layer_norm(x[:, -1], w["ln.weight"], w["ln.bias"])

    def states(self, con, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Состояния h для запросов из req по событиям до анкора включительно, rid по возрастанию.
        Если у пользователя нет ни одного события из словаря, запрос пропускается."""
        max_len = self.cfg["max_len"]
        con.register("sas_vocab", pa.table({"item_id": self.items,
                                            "idx": np.arange(1, len(self.items) + 1, dtype=np.int32)}))
        df = con.execute(f"""
            WITH e AS (
                SELECT r.rid, e.item_id, e.ts, e.et FROM req r
                JOIN events e ON e.user_id = r.user_id AND e.ts <= r.t_a
                QUALIFY lag(e.item_id) OVER (PARTITION BY r.rid ORDER BY e.ts, e.et, e.item_id)
                        IS DISTINCT FROM e.item_id
            ),
            v AS (
                SELECT e.rid, v.idx, e.ts, e.et, e.item_id FROM e JOIN sas_vocab v USING (item_id)
                QUALIFY lag(v.idx) OVER (PARTITION BY e.rid ORDER BY e.ts, e.et, e.item_id) IS DISTINCT FROM v.idx
            )
            SELECT rid, idx FROM v
            QUALIFY row_number() OVER (PARTITION BY rid ORDER BY ts DESC, et DESC, item_id DESC) <= {max_len}
            ORDER BY rid, ts, et, item_id
        """).fetchnumpy()
        con.unregister("sas_vocab")
        rid, idx = df["rid"], df["idx"].astype(np.int32)
        starts = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]]) if len(rid) else np.array([], int)
        ends = np.r_[starts[1:], len(rid)]
        seqs = np.zeros((len(starts), max_len), dtype=np.int32)
        for i, (s, e) in enumerate(zip(starts, ends)):
            seqs[i, max_len - (e - s):] = idx[s:e]
        # батчи независимые, а numpy/scipy отпускают GIL, так что потоки дают тот же результат в разы быстрее
        with ThreadPoolExecutor(self.threads) as ex:
            h = list(ex.map(self.forward, (seqs[s:s + batch] for s in range(0, len(seqs), batch))))
        return rid[starts], (np.concatenate(h) if h else np.zeros((0, self.cfg["dim"]), np.float32))

    def score(self, con, fold: int) -> None:
        """Скор <h, e_item> для кандидатов cand_{fold}, кладу во временную таблицу sas_score(rid, item_id, s).
        Кандидаты вне словаря и запросы без состояния остаются без скора."""
        rid, h = self.states(con)
        cand = con.execute(f"SELECT rid, item_id FROM cand_{fold}").fetchnumpy()
        c_rid, c_item = cand["rid"], cand["item_id"]
        pos_r = np.minimum(np.searchsorted(rid, c_rid), max(len(rid) - 1, 0))
        pos_i = np.minimum(np.searchsorted(self.items, c_item), len(self.items) - 1)
        ok = (rid[pos_r] == c_rid) & (self.items[pos_i] == c_item) if len(rid) else np.zeros(len(c_rid), bool)
        s = np.full(len(c_rid), np.nan, dtype=np.float32)
        idx = np.flatnonzero(ok)
        # кусками по 4M, чтобы gather по h и vec не съел всю память
        for a in range(0, len(idx), 4_000_000):
            j = idx[a:a + 4_000_000]
            s[j] = np.einsum("ij,ij->i", h[pos_r[j]], self.vec[pos_i[j]])
        con.register("sas_arrow", pa.table({"rid": c_rid[ok], "item_id": c_item[ok], "s": s[ok]}))
        con.execute("CREATE OR REPLACE TEMP TABLE sas_score AS SELECT * FROM sas_arrow")
        con.unregister("sas_arrow")
