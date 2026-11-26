"""Pure experiment controls for the paper's focused ablations.

No model access here: split hygiene, the paired gate, and run accounting can
be tested independently from paid calls and long-running dataset acquisition.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path


ARMS = (
    "full", "data_no_fit_gate", "data_synthetic", "accept_fresh_gain",
    "accept_reused_stat", "accept_reused_gain",
    "examples_1", "examples_4", "examples_16",
)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text())


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w ]", " ", str(text).lower()).split())


def question(item: dict) -> str:
    if item.get("question"):
        return str(item["question"])
    value = str(item["input"])
    parts = re.split(r"(?im)^\s*(?:question|query|q)\s*:\s*", value)
    return parts[-1].strip()


def item_id(item: dict) -> str:
    return digest(norm(item["input"]))[:24]


def canonical_item(inp: str, answers: list[str], **metadata) -> dict:
    item = {"input": str(inp).strip(),
            "answers": list(dict.fromkeys(str(a).strip() for a in answers
                                          if str(a).strip())), **metadata}
    item["id"] = item_id(item)
    return item


def grams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}


class OverlapIndex:
    """Question near-duplicates and long shared passage spans.

    Only inputs are indexed; test labels never enter data construction.
    Shared three-token shingles retrieve candidates for an 0.85 word-set
    Jaccard check. Twenty-five-token passage matches block shared evidence.
    """
    def __init__(self, items=()):
        self.exact: set[str] = set()
        self.words: list[set[str]] = []
        self.postings: dict[tuple[str, ...], set[int]] = {}
        self.passages: set[tuple[str, ...]] = set()
        for item in items:
            self.add(item)

    def add(self, item: dict) -> None:
        q = norm(question(item))
        self.exact.add(q)
        words = q.split()
        idx = len(self.words)
        self.words.append(set(words))
        for g in grams(words, 3):
            self.postings.setdefault(g, set()).add(idx)
        ctx = str(item.get("context", ""))
        if ctx:
            self.passages.update(grams(norm(ctx).split(), 25))

    def overlaps(self, item: dict) -> bool:
        q = norm(question(item))
        if q in self.exact:
            return True
        words = q.split()
        candidates: set[int] = set()
        for g in grams(words, 3):
            candidates.update(self.postings.get(g, ()))
        ws = set(words)
        if any(len(ws & self.words[i]) / max(1, len(ws | self.words[i])) >= .85
               for i in candidates):
            return True
        # The full input catches datasets where context is concatenated into
        # a selected column instead of exposed as a separate metadata field.
        return bool(self.passages & grams(norm(item["input"]).split(), 25))


def gate(candidate: list[bool], incumbent: list[bool], *, threshold=1.0,
         statistical=True, test="z", alpha=0.05) -> dict:
    if len(candidate) != len(incumbent) or not candidate:
        raise ValueError("paired gate requires equal nonempty batches")
    if test not in {"z", "exact"}:
        raise ValueError("unknown paired acceptance test")
    if test == "exact" and (not statistical or isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or not 0 < alpha <= 1):
        raise ValueError("exact acceptance requires statistical=True and 0 < alpha <= 1")
    w = sum(bool(c) and not bool(i) for c, i in zip(candidate, incumbent))
    l = sum(bool(i) and not bool(c) for c, i in zip(candidate, incumbent))
    z = (abs(w-l)-1) / math.sqrt(w+l) if w+l else 0.0
    result = {"wins": w, "losses": l, "z": z,
            "gain": (w-l)/len(candidate),
            "qualifies": w > l and (not statistical or z >= threshold)}
    if test == "exact":
        n = w + l
        p = sum(math.comb(n, k) for k in range(w, n+1)) / 2**n
        result.update(test=test, p_value=p, alpha=alpha,
                      qualifies=w > l and p <= alpha)
    return result


def best_candidate(stats: list[dict]) -> int | None:
    valid = [i for i, s in enumerate(stats) if s["qualifies"]]
    return max(valid, key=lambda i: stats[i]["gain"]) if valid else None


def pool_size(cfg: dict, *, audit=False) -> int:
    return (cfg["initial_train"] + (cfg["rounds"]-1)*cfg["grow_train"]
            + cfg["rounds"]*cfg["acceptance_size"] + cfg["validation_size"]
            + (cfg["audit_size"] if audit else 0))


def split_pool(items: list[dict], cfg: dict, seed: int, *, audit=False) -> dict:
    needed = pool_size(cfg, audit=audit)
    if len(items) < needed:
        raise ValueError(f"need {needed} usable items, received {len(items)}")
    if len({i["id"] for i in items}) != len(items):
        raise ValueError("duplicate item ids in pool")
    rows = list(items)
    random.Random(seed).shuffle(rows)
    cursor = 0

    def take(n):
        nonlocal cursor
        out = rows[cursor:cursor+n]
        cursor += n
        return out

    result = {"audit": take(cfg["audit_size"]) if audit else [],
              "validation": take(cfg["validation_size"]),
              "train": take(cfg["initial_train"] +
                            (cfg["rounds"]-1)*cfg["grow_train"]),
              "acceptance": [take(cfg["acceptance_size"])
                             for _ in range(cfg["rounds"])]}
    return result


def round_items(split: dict, cfg: dict, rnd: int, arm: str):
    train = split["train"][:cfg["initial_train"] + rnd*cfg["grow_train"]]
    batch = split["acceptance"][0 if "reused" in arm else rnd]
    return train, batch


def run_plan(cfg: dict) -> list[dict]:
    return [{"task": task, "seed": seed, "arm": arm,
             "examples": int(arm.split("_")[-1]) if arm.startswith("examples_") else 0}
            for seed in cfg["seeds"] for task in cfg["tasks"] for arm in ARMS]
