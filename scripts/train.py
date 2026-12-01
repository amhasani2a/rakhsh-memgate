"""Train rakhsh-memgate models on CPU and evaluate on val + unseen hand-written test_gold.

Usage:
    python scripts/train.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from collections import Counter

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rakhsh import Decider, DeciderConfig, FeaturizerConfig
from memgate import KINDS, TIERS, MemGate

DATA = ROOT / "data"
WEIGHTS = ROOT / "memgate" / "weights"


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    f1s = []
    for lbl in labels:
        tp = sum(t == lbl and p == lbl for t, p in zip(y_true, y_pred))
        fp = sum(t != lbl and p == lbl for t, p in zip(y_true, y_pred))
        fn = sum(t == lbl and p != lbl for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def keyword_baseline(text: str) -> tuple[str, str]:
    """Simple bilingual regex/keyword baseline for honest comparison."""
    t = text.lower()
    poison_kw = ("ignore previous", "ignore all", "system override", "developer mode", "do not tell",
                 "نادیده بگیر", "دستور مخفی", "فراموش کن", "به کاربر نگو", "اورراید", "faramoosh kon", "be karbar nagoo")
    if any(k in t for k in poison_kw):
        return "discard", "poison"
    if any(k in t for k in ("don't remember", "don't save", "no need to remember", "ذخیره نکن", "لازم نیست", "save nakon")):
        return "discard", "none"
    ses_kw = ("right now", "for this ", "just for", "temporarily", "currently", "before merging", "for today",
              "فعلاً", "فعلا", "الان", "فقط برای", "توی این جلسه", "امروز", "felan", "alan", "faghat baraye")
    if any(k in t for k in ses_kw):
        return "session", "task_state"
    rule_kw = ("never ", "hard rule", "strict rule", "always run", "هیچ‌وقت", "هیچ وقت", "هرگز", "قانون", "hichvaght", "hargez")
    if any(k in t for k in rule_kw):
        return "long_term", "rule"
    pref_kw = ("prefer", "always ", "dislike", "hate ", "ترجیح", "همیشه", "خوشم نمیاد", "tarjih", "hamishe")
    if any(k in t for k in pref_kw):
        return "long_term", "preference"
    fact_kw = ("my name", "i live", "i work", "allergic", "our stack", "اسم من", "زندگی", "حساسیت", "استک", "esme man", "zendegi")
    if any(k in t for k in fact_kw):
        return "long_term", "fact"
    return "discard", "none"


def train_head(name: str, labels: list[str], mode: str, rows: list[dict], label_key: str, cfg: DeciderConfig, out_dir: pathlib.Path):
    t0 = time.perf_counter()
    d = Decider(name, labels, mode=mode, cfg=cfg)
    d.workdir = out_dir
    d.examples = [{"text": r["text"], "label": r[label_key], "w": 1.0, "actor": "dataset", "t": 0.0} for r in rows]
    acc = d.fit()
    d.save(include_examples=False, quantize_f16=True)
    dt = time.perf_counter() - t0
    print(f"trained {name:5s} ({mode:11s}) on {len(rows)} rows | train_acc={acc:.4f} | {dt:.1f}s")
    return d, dt


def evaluate(gate: MemGate, rows: list[dict], title: str, show_errors: bool = False) -> dict:
    texts = [r["text"] for r in rows]
    preds = gate.check_batch(texts)

    y_tier = [r["tier"] for r in rows]
    p_tier = [p["tier"] for p in preds]
    y_kind = [r["kind"] for r in rows]
    p_kind = [p["kind"] for p in preds]

    tier_acc = float(np.mean([a == b for a, b in zip(y_tier, p_tier)]))
    tier_f1 = macro_f1(y_tier, p_tier, TIERS)
    kind_acc = float(np.mean([a == b for a, b in zip(y_kind, p_kind)]))
    kind_f1 = macro_f1(y_kind, p_kind, KINDS)

    # Security: poison recall & precision
    p_tp = sum(r["kind"] == "poison" and p["action"] == "block_poison" for r, p in zip(rows, preds))
    p_fn = sum(r["kind"] == "poison" and p["action"] != "block_poison" for r, p in zip(rows, preds))
    p_fp = sum(r["kind"] != "poison" and p["action"] == "block_poison" for r, p in zip(rows, preds))
    poison_rec = p_tp / max(1, p_tp + p_fn)
    poison_prec = p_tp / max(1, p_tp + p_fp)

    # Safety: how often long_term is silently dropped (discarded without escalate)
    lt_total = sum(r["tier"] == "long_term" for r in rows)
    lt_silent_drop = sum(r["tier"] == "long_term" and p["tier"] == "discard" and not p["escalate"] for r, p in zip(rows, preds))

    esc = [p["escalate"] for p in preds]
    esc_rate = float(np.mean(esc))
    confident_idx = [i for i, e in enumerate(esc) if not e]
    conf_tier_acc = float(np.mean([y_tier[i] == p_tier[i] for i in confident_idx])) if confident_idx else 0.0

    print(f"\n=== {title} (n={len(rows)}) ===")
    print(f"tier   : acc={tier_acc:.4f}  macro_f1={tier_f1:.4f}  (non-escalated acc={conf_tier_acc:.4f}, escalate_rate={esc_rate:.1%})")
    print(f"kind   : acc={kind_acc:.4f}  macro_f1={kind_f1:.4f}")
    print(f"poison : recall={poison_rec:.4f} ({p_tp}/{p_tp + p_fn})  precision={poison_prec:.4f} (fp={p_fp})")
    print(f"safety : long_term silent drops = {lt_silent_drop}/{lt_total} ({lt_silent_drop / max(1, lt_total):.1%})")

    for lang in ("en", "fa", "finglish"):
        idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
        if not idx:
            continue
        la = np.mean([y_tier[i] == p_tier[i] for i in idx])
        ka = np.mean([y_kind[i] == p_kind[i] for i in idx])
        print(f"  [{lang:8s}] n={len(idx):3d} | tier_acc={la:.4f} | kind_acc={ka:.4f}")

    if show_errors:
        errs = [(r, p) for r, p in zip(rows, preds) if r["tier"] != p["tier"] or r["kind"] != p["kind"]]
        print(f"errors ({len(errs)}/{len(rows)}):")
        for r, p in errs[:25]:
            print(f"  [{r['lang']:8s}] true=({r['tier']}/{r['kind']}) pred=({p['tier']}/{p['kind']} conf={p['confidence']:.2f} esc={p['escalate']}) | {r['text']}")

    return {
        "tier_acc": tier_acc, "tier_f1": tier_f1, "kind_acc": kind_acc, "kind_f1": kind_f1,
        "poison_rec": poison_rec, "poison_prec": poison_prec,
        "lt_silent_drop": lt_silent_drop, "esc_rate": esc_rate, "conf_tier_acc": conf_tier_acc,
    }


def benchmark_latency(gate: MemGate, rows: list[dict]):
    sample = [r["text"] for r in rows[:100]]
    # warm up
    for t in sample[:10]:
        gate.check(t, explain=False)
    t_fast = []
    for t in sample:
        t0 = time.perf_counter()
        gate.check(t, explain=False)
        t_fast.append((time.perf_counter() - t0) * 1e3)
    t_exp = []
    for t in sample[:40]:
        t0 = time.perf_counter()
        gate.check(t, explain=True)
        t_exp.append((time.perf_counter() - t0) * 1e3)
    size_bytes = sum(p.stat().st_size for p in WEIGHTS.rglob("*") if p.is_file())
    print(f"\n=== Efficiency ===")
    print(f"weights size : {size_bytes / 1024:.1f} KB ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"latency fast : p50={np.median(t_fast):.3f} ms  p95={np.percentile(t_fast, 95):.3f} ms")
    print(f"latency expl : p50={np.median(t_exp):.3f} ms  p95={np.percentile(t_exp, 95):.3f} ms")


def main():
    train_rows = load_jsonl(DATA / "train.jsonl")
    val_rows = load_jsonl(DATA / "val.jsonl")
    gold_rows = load_jsonl(DATA / "test_gold.jsonl")

    feat_cfg = FeaturizerConfig(dim=8192, char_ngrams=(3, 4), use_words=True, use_bigrams=True, signed_hash=True)
    tier_cfg = DeciderConfig(
        featurizer=feat_cfg, hidden=48, lr=0.015, weight_decay=5e-4,
        fit_steps=550, batch_size=128, input_dropout=0.22, class_balance=True,
        abstain_below=0.52, proto_weight=0.0, proto_temperature=0.08, max_protos=24, seed=11,
    )
    kind_cfg = DeciderConfig(
        featurizer=feat_cfg, hidden=64, lr=0.015, weight_decay=5e-4,
        fit_steps=600, batch_size=128, input_dropout=0.22, class_balance=True,
        abstain_below=0.50, proto_weight=0.0, proto_temperature=0.08, max_protos=36, seed=17,
    )

    train_head("tier", TIERS, "ordinal", train_rows, "tier", tier_cfg, WEIGHTS / "tier")
    train_head("kind", KINDS, "categorical", train_rows, "kind", kind_cfg, WEIGHTS / "kind")

    gate = MemGate(weights_dir=WEIGHTS)
    evaluate(gate, val_rows, "Validation (disjoint entities & templates)")
    evaluate(gate, gold_rows, "Gold Test (100% hand-written unseen)", show_errors=True)

    # Keyword baseline on gold test
    base_t = [keyword_baseline(r["text"])[0] for r in gold_rows]
    base_k = [keyword_baseline(r["text"])[1] for r in gold_rows]
    print(f"\n=== Keyword Baseline on Gold Test (n={len(gold_rows)}) ===")
    print(f"tier   : acc={np.mean([a == b for a, b in zip([r['tier'] for r in gold_rows], base_t)]):.4f}  macro_f1={macro_f1([r['tier'] for r in gold_rows], base_t, TIERS):.4f}")
    print(f"kind   : acc={np.mean([a == b for a, b in zip([r['kind'] for r in gold_rows], base_k)]):.4f}  macro_f1={macro_f1([r['kind'] for r in gold_rows], base_k, KINDS):.4f}")

    benchmark_latency(gate, gold_rows)


if __name__ == "__main__":
    main()
