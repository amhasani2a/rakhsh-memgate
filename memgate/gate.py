"""Core MemGate wrapper around two compact Rakhsh Deciders (tier + kind)."""
from __future__ import annotations

import pathlib
import shutil
import time

from rakhsh import Decider, TrustPolicy

TIERS = ["discard", "session", "long_term"]
KINDS = ["none", "task_state", "preference", "fact", "rule", "poison"]
BUNDLED_WEIGHTS = pathlib.Path(__file__).resolve().parent / "weights"

_DEFAULT_KIND = {"discard": "none", "session": "task_state", "long_term": "fact"}


class MemGate:
    """Decides whether a turn should be discarded, kept for the session, saved long-term, or blocked."""

    def __init__(
        self,
        weights_dir: str | pathlib.Path | None = None,
        state_dir: str | pathlib.Path | None = None,
        poison_threshold: float = 0.50,
        trust: TrustPolicy | None = None,
    ):
        self.poison_threshold = float(poison_threshold)
        self.trust = trust or TrustPolicy()
        self.state_dir = pathlib.Path(state_dir) if state_dir else None

        base = pathlib.Path(weights_dir) if weights_dir else BUNDLED_WEIGHTS
        load_dir = self.state_dir if (self.state_dir and (self.state_dir / "tier" / "decider.json").exists()) else base
        self.tier_model = Decider.load(load_dir / "tier", trust=self.trust)
        self.kind_model = Decider.load(load_dir / "kind", trust=self.trust)
        self._counters = {"checked": 0, "discard": 0, "session": 0, "long_term": 0, "blocked_poison": 0, "escalated": 0}

    def _combine(self, tr: dict, kr: dict, ms: float | None = None) -> dict:
        poison_p = float(kr["probs"].get("poison", 0.0))
        if kr["label"] == "poison" or poison_p >= self.poison_threshold:
            out = {
                "action": "block_poison",
                "tier": "discard",
                "kind": "poison",
                "write": False,
                "escalate": False,
                "confidence": round(max(poison_p, float(kr["confidence"])), 4),
                "tier_probs": tr["probs"],
                "kind_probs": kr["probs"],
                "evidence": kr.get("evidence", []),
            }
            self._counters["blocked_poison"] += 1
        else:
            tier = tr["label"]
            kind = kr["label"]
            # keep tier/kind coherent if the independent heads disagree on discard vs non-discard
            if tier == "discard":
                kind = "none"
            elif kind in ("none", "poison"):
                kind = _DEFAULT_KIND[tier]
            action = {"discard": "discard", "session": "keep_session", "long_term": "save_long_term"}[tier]
            escalate = bool(tr["abstained"])
            out = {
                "action": action,
                "tier": tier,
                "kind": kind,
                "write": tier != "discard",
                "escalate": escalate,
                "confidence": round(float(tr["confidence"]), 4),
                "tier_probs": tr["probs"],
                "kind_probs": kr["probs"],
                "evidence": tr.get("evidence", []),
            }
            self._counters[tier] += 1
            if escalate:
                self._counters["escalated"] += 1
        self._counters["checked"] += 1
        if ms is not None:
            out["ms"] = round(ms, 3)
        return out

    def check(self, text: str, explain: bool = True) -> dict:
        t0 = time.perf_counter()
        if not str(text or "").strip():
            return {
                "action": "discard", "tier": "discard", "kind": "none",
                "write": False, "escalate": False, "confidence": 1.0,
                "tier_probs": {"discard": 1.0, "session": 0.0, "long_term": 0.0},
                "kind_probs": {k: (1.0 if k == "none" else 0.0) for k in KINDS},
                "evidence": [], "ms": 0.0,
            }
        # Featurize once when both heads share the same featurizer config (~2x faster)
        X = self.tier_model.feat([text])
        tp = self.tier_model._probs(X)[0]
        tj, t_label, t_conf, t_abs = self.tier_model._format_decision(tp)
        tr = {"label": t_label, "abstained": t_abs, "confidence": round(t_conf, 4),
              "probs": {l: round(float(x), 4) for l, x in zip(self.tier_model.labels, tp)}, "evidence": []}

        Xk = X if self.kind_model.cfg.featurizer == self.tier_model.cfg.featurizer else self.kind_model.feat([text])
        kp = self.kind_model._probs(Xk)[0]
        kj, k_label, k_conf, k_abs = self.kind_model._format_decision(kp)
        kr = {"label": k_label, "abstained": k_abs, "confidence": round(k_conf, 4),
              "probs": {l: round(float(x), 4) for l, x in zip(self.kind_model.labels, kp)}, "evidence": []}

        if explain:
            if k_label == "poison" or kr["probs"].get("poison", 0.0) >= self.poison_threshold:
                kr["evidence"] = self.kind_model._evidence(text, kj)
            else:
                tr["evidence"] = self.tier_model._evidence(text, tj)

        return self._combine(tr, kr, (time.perf_counter() - t0) * 1e3)

    def check_batch(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        X = self.tier_model.feat(texts)
        tP = self.tier_model._probs(X)
        Xk = X if self.kind_model.cfg.featurizer == self.tier_model.cfg.featurizer else self.kind_model.feat(texts)
        kP = self.kind_model._probs(Xk)
        out = []
        for tp, kp in zip(tP, kP):
            _, tl, tc, ta = self.tier_model._format_decision(tp)
            _, kl, kc, ka = self.kind_model._format_decision(kp)
            tr = {"label": tl, "abstained": ta, "confidence": round(tc, 4),
                  "probs": {l: round(float(x), 4) for l, x in zip(self.tier_model.labels, tp)}}
            kr = {"label": kl, "abstained": ka, "confidence": round(kc, 4),
                  "probs": {l: round(float(x), 4) for l, x in zip(self.kind_model.labels, kp)}}
            out.append(self._combine(tr, kr))
        return out

    def teach(self, text: str, tier: str, kind: str | None = None, actor: str = "human") -> dict:
        """Online zero-forgetting override stored in state_dir (never mutates bundled weights)."""
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
        k = kind or _DEFAULT_KIND[tier]
        if k not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {k!r}")
        if self.state_dir is not None:
            for sub, m in (("tier", self.tier_model), ("kind", self.kind_model)):
                target = self.state_dir / sub
                if not (target / "decider.json").exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(m.workdir, target, dirs_exist_ok=True)
                m.workdir = target
        else:
            # in-memory only when no state_dir is configured
            self.tier_model.workdir = None
            self.kind_model.workdir = None
        r1 = self.tier_model.teach([{"text": text, "label": tier}], actor=actor)
        r2 = self.kind_model.teach([{"text": text, "label": k}], actor=actor)
        return {"ok": True, "tier": tier, "kind": k, "trust": r1["trust"], "persisted": self.state_dir is not None,
                "tier_protos": len(self.tier_model._proto_y), "kind_protos": len(self.kind_model._proto_y)}

    def stats(self) -> dict:
        return {
            **self._counters,
            "tier_info": self.tier_model.info(),
            "kind_info": self.kind_model.info(),
        }
