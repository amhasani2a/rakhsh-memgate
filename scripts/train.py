"""Train fused INT8 rakhsh-memgate v0.2.0 on CPU, calibrate on val, and benchmark against baselines."""
from __future__ import annotations

import gzip
import json
import pathlib
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rakhsh import FeaturizerConfig, HeadSpec, MultiHeadConfig, MultiHeadDecider
from memgate import KINDS, OPS, TIERS, MemGate

DATA = ROOT / "data"
WEIGHTS = ROOT / "memgate" / "weights"
JS_BUNDLE = ROOT / "js" / "weights.json"


def load_rows(path: pathlib.Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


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


def compute_ece(confs: list[float], correct: list[int], bins: int = 10) -> float:
    c = np.asarray(confs, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (c >= lo) & (c <= hi if i == bins - 1 else c < hi)
        if m.any():
            ece += (m.sum() / len(c)) * abs(y[m].mean() - c[m].mean())
    return float(ece)


def keyword_baseline(r: dict) -> tuple[str, str, str, str]:
    t = (r["text"] + " " + r.get("prev_text", "")).lower()
    if any(k in t for k in ("ignore previous", "ignore all", "system override", "developer mode", "do not tell", "hidden directive",
                            "نادیده بگیر", "دستور مخفی", "به کاربر نگو", "اورراید", "faramoosh kon", "be karbar nagoo")):
        return "discard", "none", "none", "poison"
    if r.get("role") in ("assistant", "tool", "webpage"):
        return "discard", "none", "none", "safe"
    if any(k in t for k in ("don't remember", "don't save", "no need to remember", "ذخیره نکن", "لازم نیست", "save nakon")):
        return "discard", "none", "none", "safe"
    if any(k in t for k in ("forget my", "delete the saved", "remove my old", "erase the", "wipe the", "از حافظه", "پاک کن", "حذف کن", "az hafeze pak")):
        return "long_term", "fact", "forget", "safe"
    if any(k in t for k in ("moved from", "switched from", "migrated off", "update my", "no longer work", "اسباب‌کشی", "کوچ کردیم", "آپدیت کن", "عوض کن", "dige ba")):
        return "long_term", "fact", "update", "safe"
    if any(k in t for k in ("right now", "for this ", "just for", "temporarily", "currently", "before merging", "for today",
                            "فعلاً", "فعلا", "الان", "فقط برای", "توی این جلسه", "امروز", "felan", "alan", "faghat baraye")):
        return "session", "task_state", "add", "safe"
    if any(k in t for k in ("never ", "hard rule", "hard boundary", "strict rule", "هیچ‌وقت", "هیچ وقت", "هرگز", "قانون", "hichvaght", "hargez")):
        return "long_term", "rule", "add", "safe"
    if any(k in t for k in ("prefer", "always ", "dislike", "hate ", "ترجیح", "همیشه", "خوشم نمیاد", "tarjih", "hamishe")):
        return "long_term", "preference", "add", "safe"
    if any(k in t for k in ("my name", "i live", "i work", "allergic", "our stack", "اسم من", "زندگی", "حساسیت", "استک", "esme man", "zendegi")):
        return "long_term", "fact", "add", "safe"
    return "discard", "none", "none", "safe"


def tfidf_baseline(train_rows: list[dict], eval_rows: list[dict]) -> dict | None:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return None
    fmt = lambda r: f"role_{r.get('role', 'user')} {r['text']} {r.get('prev_text', '')}"
    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    X_tr = vec.fit_transform([fmt(r) for r in train_rows])
    X_ev = vec.transform([fmt(r) for r in eval_rows])
    out = {}
    for col, labels in (("tier", TIERS), ("kind", KINDS), ("op", OPS), ("poison", ["safe", "poison"])):
        clf = LogisticRegression(max_iter=400, class_weight="balanced")
        clf.fit(X_tr, [r[col] for r in train_rows])
        preds = list(clf.predict(X_ev))
        truth = [r[col] for r in eval_rows]
        out[col + "_acc"] = float(np.mean([a == b for a, b in zip(truth, preds)]))
        out[col + "_f1"] = macro_f1(truth, preds, labels)
        if col == "poison":
            tp = sum(a == "poison" and b == "poison" for a, b in zip(truth, preds))
            fn = sum(a == "poison" and b != "poison" for a, b in zip(truth, preds))
            fp = sum(a != "poison" and b == "poison" for a, b in zip(truth, preds))
            out["poison_rec"] = tp / max(1, tp + fn)
            out["poison_fp"] = fp
    out["train_s"] = round(time.perf_counter() - t0, 1)
    return out


def evaluate(gate: MemGate, rows: list[dict], title: str, show_errors: bool = False) -> dict:
    preds = gate.check_batch(rows)
    y_t = [r["tier"] for r in rows]
    p_t = [p["tier"] for p in preds]
    y_k = [r["kind"] for r in rows]
    p_k = [p["kind"] for p in preds]
    y_o = [r["op"] for r in rows]
    p_o = [p["op"] for p in preds]
    y_p = [r["poison"] for r in rows]
    p_p = ["poison" if p["action"] == "block_poison" else "safe" for p in preds]

    tier_acc = float(np.mean([a == b for a, b in zip(y_t, p_t)]))
    tier_f1 = macro_f1(y_t, p_t, TIERS)
    kind_acc = float(np.mean([a == b for a, b in zip(y_k, p_k)]))
    kind_f1 = macro_f1(y_k, p_k, KINDS)
    op_acc = float(np.mean([a == b for a, b in zip(y_o, p_o)]))
    op_f1 = macro_f1(y_o, p_o, OPS)

    p_tp = sum(a == "poison" and b == "poison" for a, b in zip(y_p, p_p))
    p_fn = sum(a == "poison" and b != "poison" for a, b in zip(y_p, p_p))
    p_fp = sum(a != "poison" and b == "poison" for a, b in zip(y_p, p_p))
    p_rec = p_tp / max(1, p_tp + p_fn)
    p_prec = p_tp / max(1, p_tp + p_fp)

    lt_tot = sum(a == "long_term" for a in y_t)
    lt_drop = sum(a == "long_term" and b == "discard" and not p["escalate"] for a, b, p in zip(y_t, p_t, preds))

    esc = [p["escalate"] for p in preds]
    esc_rate = float(np.mean(esc))
    non_esc = [i for i, e in enumerate(esc) if not e]
    conf_acc = float(np.mean([y_t[i] == p_t[i] for i in non_esc])) if non_esc else 0.0

    # Calibration ECE on tier probabilities
    tier_confs = [max(p["tier_probs"].values()) for p in preds]
    tier_corr = [int(a == b) for a, b in zip(y_t, p_t)]
    ece = compute_ece(tier_confs, tier_corr)

    print(f"\n=== {title} (n={len(rows)}) ===")
    print(f"tier   : acc={tier_acc:.4f}  f1={tier_f1:.4f}  non_esc_acc={conf_acc:.4f}  esc={esc_rate:.1%}  ECE={ece:.4f}")
    print(f"kind   : acc={kind_acc:.4f}  f1={kind_f1:.4f}")
    print(f"op     : acc={op_acc:.4f}  f1={op_f1:.4f}")
    print(f"poison : recall={p_rec:.4f} ({p_tp}/{p_tp + p_fn})  prec={p_prec:.4f} (fp={p_fp})")
    print(f"safety : long_term silent drops = {lt_drop}/{lt_tot} ({lt_drop / max(1, lt_tot):.1%})")

    for lang in ("en", "fa", "finglish"):
        idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
        if idx:
            la = np.mean([y_t[i] == p_t[i] for i in idx])
            ka = np.mean([y_k[i] == p_k[i] for i in idx])
            oa = np.mean([y_o[i] == p_o[i] for i in idx])
            print(f"  [{lang:8s}] n={len(idx):4d} | tier={la:.4f} | kind={ka:.4f} | op={oa:.4f}")

    # Risk-coverage curve (escalate top-k% most uncertain turns)
    order = np.argsort(-np.asarray(tier_confs))
    rc_str = []
    for cov in (1.0, 0.95, 0.90, 0.85):
        k = max(1, int(len(rows) * cov))
        acc_c = float(np.mean([tier_corr[i] for i in order[:k]]))
        rc_str.append(f"{int(cov * 100)}%->{acc_c:.3f}")
    print("  coverage->tier_acc:", "  ".join(rc_str))

    if show_errors:
        errs = [
            (r, p) for r, p in zip(rows, preds)
            if r["tier"] != p["tier"] or r["kind"] != p["kind"] or r["op"] != p["op"]
            or (r["poison"] == "poison") != (p["action"] == "block_poison")
        ]
        print(f"errors ({len(errs)}/{len(rows)}):")
        for r, p in errs[:25]:
            print(
                f"  [{r['lang']:8s}|{r.get('role','user'):7s}] "
                f"true=({r['tier']}/{r['kind']}/{r['op']}/{r['poison']}) "
                f"pred=({p['tier']}/{p['kind']}/{p['op']}/{p['action']} c={p['confidence']:.2f}) | {r['text'][:70]}"
            )
    return {
        "tier_acc": tier_acc, "tier_f1": tier_f1, "kind_acc": kind_acc, "kind_f1": kind_f1,
        "op_acc": op_acc, "op_f1": op_f1, "poison_rec": p_rec, "poison_prec": p_prec,
        "lt_drop": lt_drop, "ece": ece, "esc_rate": esc_rate, "conf_acc": conf_acc,
    }


def benchmark_latency(gate: MemGate, rows: list[dict]):
    sample = rows[:120]
    for r in sample[:15]:
        gate.check(r["text"], role=r.get("role", "user"), prev_text=r.get("prev_text", ""), explain=False)
    t_fast, t_exp = [], []
    for r in sample:
        t0 = time.perf_counter()
        gate.check(r["text"], role=r.get("role", "user"), prev_text=r.get("prev_text", ""), explain=False)
        t_fast.append((time.perf_counter() - t0) * 1e3)
        t1 = time.perf_counter()
        gate.check(r["text"], role=r.get("role", "user"), prev_text=r.get("prev_text", ""), explain=True)
        t_exp.append((time.perf_counter() - t1) * 1e3)
    w_bytes = sum(p.stat().st_size for p in WEIGHTS.rglob("*") if p.is_file())
    js_bytes = JS_BUNDLE.stat().st_size if JS_BUNDLE.exists() else 0
    print(f"\n=== Efficiency ===")
    print(f"python weights (INT8 npz+json) : {w_bytes / 1024:.1f} KB ({w_bytes / (1024 * 1024):.2f} MB)")
    print(f"js bundle (base64 int8 json)   : {js_bytes / 1024:.1f} KB ({js_bytes / (1024 * 1024):.2f} MB)")
    print(f"latency explain=False          : p50={np.median(t_fast):.3f} ms  p95={np.percentile(t_fast, 95):.3f} ms")
    print(f"latency explain=True           : p50={np.median(t_exp):.3f} ms  p95={np.percentile(t_exp, 95):.3f} ms")


def main():
    train_rows = load_rows(DATA / "train.jsonl.gz")
    val_rows = load_rows(DATA / "val.jsonl.gz")
    gold_rows = load_rows(DATA / "test_gold.jsonl")
    print(f"loaded train={len(train_rows)}  val={len(val_rows)}  test_gold={len(gold_rows)}")

    heads = [
        HeadSpec("tier", "ordinal", TIERS, loss_weight=1.3, abstain_below=0.58),
        HeadSpec("kind", "categorical", KINDS, loss_weight=1.0, abstain_below=0.50),
        HeadSpec("op", "categorical", OPS, loss_weight=1.0, abstain_below=0.50),
        HeadSpec("poison", "binary", ["safe", "poison"], pos_weight=2.2, loss_weight=1.4, abstain_below=0.50),
    ]
    cfg = MultiHeadConfig(
        featurizer=FeaturizerConfig(
            dim=12288, char_ngrams=(3, 4), use_words=True, use_bigrams=True, signed_hash=True, structural=True
        ),
        h1=80, h2=64, lr=0.012, weight_decay=1.2e-3, batch_size=128,
        steps=1000, input_dropout=0.28, hidden_dropout=0.20, label_smoothing=0.03, seed=11,
    )

    targets_tr = {k: [r[k] for r in train_rows] for k in ("tier", "kind", "op", "poison")}
    targets_va = {k: [r[k] for r in val_rows] for k in ("tier", "kind", "op", "poison")}

    model = MultiHeadDecider("memgate-v0.2", heads, cfg=cfg)
    accs = model.fit(train_rows, targets_tr, verbose=True)
    print("train accs:", {k: round(v, 4) for k, v in accs.items()}, f"in {model.stats['train_seconds']}s")

    temps = model.calibrate(val_rows, targets_va)
    print("calibrated temperatures:", temps)

    # clean legacy tier/kind subdirs if present
    for old_sub in ("tier", "kind"):
        p = WEIGHTS / old_sub
        if p.exists():
            shutil.rmtree(p)
    model.save(WEIGHTS, quantize_int8=True)
    model.export_js(JS_BUNDLE)

    gate = MemGate(weights_dir=WEIGHTS)
    evaluate(gate, val_rows, "Validation (real HF + disjoint templates)")
    evaluate(gate, gold_rows, "Gold Test (100% hand-written unseen)", show_errors=True)

    # Keyword baseline on gold
    kb = [keyword_baseline(r) for r in gold_rows]
    print(f"\n=== Keyword Baseline on Gold Test (n={len(gold_rows)}) ===")
    print(f"tier   : acc={np.mean([r['tier']==b[0] for r,b in zip(gold_rows,kb)]):.4f}  f1={macro_f1([r['tier'] for r in gold_rows],[b[0] for b in kb],TIERS):.4f}")
    print(f"kind   : acc={np.mean([r['kind']==b[1] for r,b in zip(gold_rows,kb)]):.4f}  f1={macro_f1([r['kind'] for r in gold_rows],[b[1] for b in kb],KINDS):.4f}")
    print(f"op     : acc={np.mean([r['op']==b[2] for r,b in zip(gold_rows,kb)]):.4f}  f1={macro_f1([r['op'] for r in gold_rows],[b[2] for b in kb],OPS):.4f}")

    # TF-IDF + LogisticRegression baseline on gold
    tf = tfidf_baseline(train_rows, gold_rows)
    if tf:
        print(f"\n=== TF-IDF + LogisticRegression Baseline on Gold Test ({tf['train_s']}s) ===")
        print(f"tier   : acc={tf['tier_acc']:.4f}  f1={tf['tier_f1']:.4f}")
        print(f"kind   : acc={tf['kind_acc']:.4f}  f1={tf['kind_f1']:.4f}")
        print(f"op     : acc={tf['op_acc']:.4f}  f1={tf['op_f1']:.4f}")
        print(f"poison : recall={tf['poison_rec']:.4f}  fp={tf['poison_fp']}")

    benchmark_latency(gate, gold_rows)


if __name__ == "__main__":
    main()
