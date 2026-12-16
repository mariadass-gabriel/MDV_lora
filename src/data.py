"""Chargement hors ligne des jeux, mise en forme QCM à lettres, tokenisation, découpes val-cal / val-éval."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent.parent
LETTERS = ["A", "B", "C", "D"]
MAX_LEN = 160
SPLIT_SEED = 12345  # découpe val-cal / val-éval et sous-échantillons fixes (indépendante des graines de run)

_DS_CACHE = {}


def _ds(name: str):
    if name not in _DS_CACHE:
        _DS_CACHE[name] = load_from_disk(str(ROOT / "data" / name))
    return _DS_CACHE[name]


def _mcq(stem: str, choices: list[str], head: str = "") -> str:
    lines = [head + stem] if head else [stem]
    for l, c in zip(LETTERS, choices):
        lines.append(f"{l}. {c}")
    lines.append("Answer:")
    return "\n".join(lines)


def _raw(task: str, split: str) -> list[dict]:
    """Exemples bruts : {'text': prompt, 'label': int, 'K': int, 'passage': str|None, ...}."""
    out = []
    if task == "obqa":
        for r in _ds("obqa")[split]:
            ch = r["choices"]["text"]
            out.append(dict(text=_mcq(r["question_stem"], ch, "Question: "), label=r["choices"]["label"].index(r["answerKey"]), K=len(ch)))
    elif task in ("arc_easy", "arc_challenge"):
        for r in _ds(task)[split]:
            ch = r["choices"]["text"]
            if not (2 <= len(ch) <= 4) or r["answerKey"] not in r["choices"]["label"]:
                continue
            out.append(dict(text=_mcq(r["question"], ch, "Question: "), label=r["choices"]["label"].index(r["answerKey"]), K=len(ch)))
    elif task == "mmlu":
        for r in _ds("mmlu")[split]:
            out.append(dict(text=_mcq(r["question"], r["choices"], "Question: "), label=int(r["answer"]), K=len(r["choices"])))
    elif task == "winogrande_s":
        for r in _ds("winogrande_s")[split]:
            out.append(dict(text=_mcq("Fill in the blank (_): " + r["sentence"], [r["option1"], r["option2"]]), label=int(r["answer"]) - 1, K=2))
    elif task == "boolq":
        for r in _ds("boolq")[split]:
            out.append(dict(text=None, passage=r["passage"], question=r["question"], label=0 if r["answer"] else 1, K=2))
    else:
        raise ValueError(task)
    return out


def _build_boolq(tok, ex: dict, max_len: int) -> str:
    tail = f"\nQuestion: {ex['question']}?\nA. Yes\nB. No\nAnswer:"
    budget = max_len - len(tok.encode("Passage: " + tail)) - 2
    ids = tok.encode(ex["passage"])
    if len(ids) > budget:
        ids = ids[:max(budget, 8)]
    return "Passage: " + tok.decode(ids) + tail


class Tok:
    """Tokenizer Qwen + indices des jetons de lettres (avec espace initial)."""

    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        self.letter_ids = []
        for l in LETTERS:
            ids = self.tok.encode(" " + l)
            assert len(ids) == 1, (l, ids)
            self.letter_ids.append(ids[0])
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id


_TOK = None


def get_tok() -> Tok:
    global _TOK
    if _TOK is None:
        _TOK = Tok()
    return _TOK


@dataclass
class Examples:
    ids: list  # liste de listes d'entiers
    labels: torch.Tensor  # (N,)
    K: torch.Tensor  # (N,)
    task: str

    def __len__(self):
        return len(self.ids)

    def subset(self, idx):
        idx = list(idx)
        return Examples([self.ids[i] for i in idx], self.labels[idx], self.K[idx], self.task)


def encode(task: str, split: str) -> Examples:
    t = get_tok()
    raw = _raw(task, split)
    ids, labels, ks = [], [], []
    for ex in raw:
        text = _build_boolq(t.tok, ex, MAX_LEN) if task == "boolq" else ex["text"]
        e = t.tok.encode(text)
        if len(e) > MAX_LEN:
            e = e[-MAX_LEN:]
        ids.append(e)
        labels.append(ex["label"])
        ks.append(ex["K"])
    return Examples(ids, torch.tensor(labels), torch.tensor(ks), task)


def _perm(n: int, salt: int) -> list[int]:
    r = random.Random(SPLIT_SEED + salt)
    p = list(range(n))
    r.shuffle(p)
    return p


# nombre d'exemples gardés par jeu de validation (sous-échantillons fixes, consignés dans PREREGISTRATION.md)
VAL_SIZE = {"obqa": 500, "arc_easy": 400, "arc_challenge": 299, "winogrande_s": 400, "boolq": 300, "mmlu": 300}


def val_halves(task: str) -> tuple[Examples, Examples]:
    """(val-cal, val-éval) : deux moitiés fixes du sous-échantillon de validation."""
    full = encode(task, "validation")
    p = _perm(len(full), salt=hash_task(task))[:VAL_SIZE[task]]
    h = len(p) // 2
    return full.subset(p[:h]), full.subset(p[h:])


def hash_task(task: str) -> int:
    return sum(ord(c) * (i + 1) for i, c in enumerate(task))


def train_subset(task: str, n: int, seed: int) -> Examples:
    full = encode(task, "train")
    r = random.Random(seed * 7919 + hash_task(task))
    p = list(range(len(full)))
    r.shuffle(p)
    return full.subset(p[:n])


def collate(ex: Examples, idx, device, pad_id: int | None = None):
    pad = get_tok().pad_id if pad_id is None else pad_id
    seqs = [ex.ids[i] for i in idx]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s)
        mask[j, :len(s)] = 1
    lens = mask.sum(1) - 1
    return ids.to(device), mask.to(device), lens.to(device), ex.labels[list(idx)].to(device), ex.K[list(idx)].to(device)
