"""Обучение SASRec на GPU, запускается из train_sasrec.py.

Сеть учится предсказывать следующее объявление. Негативы сэмплирую по популярности и делаю
logQ-поправку. Веса сохраняю в .npz, чтобы для предсказаний не нужен был torch.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(dim=64, layers=2, heads=2, max_len=50, dropout=0.2,
              epochs=4, batch=512, lr=1e-3, negatives=4096, min_users=2)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class SASRec(nn.Module):
    def __init__(self, n_items: int, dim: int, layers: int, heads: int, max_len: int, dropout: float, **_):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)  # индекс 0 под паддинг
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.item.weight, std=dim ** -0.5)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq (B, L) с паддингом нулями слева, на выходе состояния (B, L, dim)."""
        n = seq.shape[1]
        x = self.item(seq) * math.sqrt(self.item.embedding_dim) + self.pos.weight[:n]
        x = self.drop(x)
        causal = torch.ones(n, n, dtype=torch.bool, device=seq.device).tril()
        # паддинг закрываю как ключ. Диагональ оставляю, иначе у строки паддинга не будет ни одного
        # ключа и softmax выдаст NaN
        mask = causal & ((seq != 0)[:, None, :] | torch.eye(n, dtype=torch.bool, device=seq.device))
        mask = mask[:, None, :, :]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln(x)


def make_sequences(users: np.ndarray, items: np.ndarray, max_len: int) -> np.ndarray:
    """Режет отсортированные пары (user, item) на окна длины max_len + 1, начиная с конца истории."""
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    ends = np.r_[starts[1:], len(users)]
    win = max_len + 1
    rows = []
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        for hi in range(e, s + 1, -max_len):
            lo = max(s, hi - win)
            row = np.zeros(win, dtype=np.int32)
            row[win - (hi - lo):] = items[lo:hi]
            rows.append(row)
    return np.stack(rows)


def train(seqs: np.ndarray, n_items: int, item_freq: np.ndarray, cfg: dict, device: str,
          seed: int = 42, log=print) -> SASRec:
    """seqs (N, max_len + 1) с паддингом 0, item_freq: частоты для logQ, длина n_items + 1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SASRec(n_items, **cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # негативы сэмплирую пропорционально частоте^0.75, как в word2vec, и вычитаю log q из логитов
    # (logQ-поправка), иначе популярные объявления, которые часто попадают в негативы, штрафуются слишком сильно
    q = item_freq.astype(np.float64) ** 0.75
    q[0] = 0
    q /= q.sum()
    log_q = torch.tensor(np.log(q + 1e-12), dtype=torch.float32, device=device)
    cdf = np.cumsum(q)
    rng = np.random.default_rng(seed)
    n = len(seqs)
    for epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(n)
        total, steps = 0.0, 0
        for s in range(0, n, cfg["batch"]):
            batch = torch.from_numpy(seqs[order[s:s + cfg["batch"]]]).to(device).long()
            inp, tgt = batch[:, :-1], batch[:, 1:]
            h = model(inp)
            valid = tgt != 0
            h, tgt = h[valid], tgt[valid]
            neg = torch.from_numpy(np.searchsorted(cdf, rng.random(cfg["negatives"]))).to(device).long()
            neg.clamp_(1, n_items)
            pos_logit = (h * model.item(tgt)).sum(-1) - log_q[tgt]
            neg_logit = h @ model.item(neg).T - log_q[neg]
            # если негатив совпал с позитивом на этой позиции, выкидываю его
            neg_logit = neg_logit.masked_fill(neg[None, :] == tgt[:, None], -1e9)
            logits = torch.cat([pos_logit[:, None], neg_logit], dim=1)
            loss = F.cross_entropy(logits, torch.zeros(len(tgt), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
            if steps % 2000 == 0:
                log(f"эпоха {epoch}, шаг {steps}: loss {total / steps:.4f}")
        log(f"эпоха {epoch} готова: loss {total / max(steps, 1):.4f}")
    return model


def save(state: dict, items: np.ndarray, cfg: dict, path: Path) -> None:
    """Сохраняю state_dict в .npz под теми же именами, рядом словарь объявлений и конфиг."""
    arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items()}
    np.savez(path, items=items, cfg=np.array(json.dumps(cfg)), **arrays)
