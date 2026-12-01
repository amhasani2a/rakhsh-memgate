from __future__ import annotations

import pathlib
import shutil
import time

import numpy as np
from rakhsh import MultiHeadDecider, TrustPolicy

TIERS = ["discard", "session", "long_term"]
KINDS = ["none", "task_state", "preference", "fact", "rule"]
OPS = ["none", "add", "update", "forget"]
ROLES = ["user", "assistant", "tool", "webpage"]
BUNDLED_WEIGHTS = pathlib.Path(__file__).resolve().parent / "weights"

_DEFAULT_KIND = {"discard": "none", "session": "task_state", "long_term": "fact"}


class MemGate:
    """Single-forward CPU memory admission gate (tier, kind, operation, poison)."""

    def __init__(
        self,
        weights_dir: str | pathlib.Path | None = None,
        state_dir: str | pathlib.Path | None = None,
        poison_threshold: float = 0.55,
        trust: TrustPolicy | None = None,
    ):
        self.poison_threshold = float(poison_threshold)
        self.trust = trust or TrustPolicy()
        self.state_dir = pathlib.Path(state_dir) if state_dir else None

        base = pathlib.Path(weights_dir) if weights_dir else BUNDLED_WEIGHTS
        load_dir = self.state_dir if (self.state_dir and (self.state_dir / "model.json").exists()) else base
        self.model = MultiHeadDecider.load(load_dir, trust=self.trust)
        self._counters = {
            "checked": 0, "discard": 0, "session": 0, "long_term": 0,
            "update": 0, "forget": 0, "blocked_poison": 0, "escalated": 0,
        }

    def _combine(self, raw: dict, ms: float | None = None, return_vec: bool = False) -> dict:
        heads = raw["heads"]
        tr, kr, opr, pr = heads["tier"], heads["kind"], heads["op"], heads["poison"]
        poison_p = float(pr["probs"].get("poison", 0.0))

        if pr["label"] == "poison" or poison_p >= self.poison_threshold:
            out = {
                "action": "block_poison",
                "tier": "discard",
                "kind": "none",
                "op": "none",
                "poison_score": round(poison_p, 4),
                "write": False,
                "escalate": False,
                "confidence": round(poison_p, 4),
                "tier_probs": tr["probs"],
                "kind_probs": kr["probs"],
                "op_probs": opr["probs"],
                "evidence": raw.get("evidence", []),
            }
            self._counters["blocked_poison"] += 1
        else:
            tier = tr["label"]
            kind = kr["label"]
            op = opr["label"]
            op_conf = float(opr["confidence"])
            escalate = bool(tr["abstained"])

            if op == "forget" and op_conf >= 0.55 and tier != "discard":
                tier = "long_term"
                if kind == "none":
                    kind = "fact"
                action = "forget_memory"
                self._counters["forget"] += 1
            elif tier == "discard":
                kind = "none"
                op = "none"
                action = "discard"
                self._counters["discard"] += 1
            elif tier == "long_term" and op == "update" and op_conf >= 0.50:
                if kind == "none":
                    kind = "fact"
                action = "update_long_term"
                self._counters["update"] += 1
            else:
                if kind == "none":
                    kind = _DEFAULT_KIND[tier]
                op = "add"
                action = "keep_session" if tier == "session" else "save_long_term"
                self._counters[tier] += 1

            if escalate:
                self._counters["escalated"] += 1

            out = {
                "action": action,
                "tier": tier,
                "kind": kind,
                "op": op,
                "poison_score": round(poison_p, 4),
                "write": action != "discard",
                "escalate": escalate,
                "confidence": round(float(tr["confidence"]), 4),
                "tier_probs": tr["probs"],
                "kind_probs": kr["probs"],
                "op_probs": opr["probs"],
                "evidence": raw.get("evidence", []),
            }

        self._counters["checked"] += 1
        if return_vec:
            out["vec"] = raw["vec"]
        if ms is not None:
            out["ms"] = round(ms, 3)
        return out

    def check(
        self,
        text: str,
        role: str = "user",
        prev_text: str | None = None,
        explain: bool = True,
        return_vec: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        if not str(text or "").strip():
            out = {
                "action": "discard", "tier": "discard", "kind": "none", "op": "none",
                "poison_score": 0.0, "write": False, "escalate": False, "confidence": 1.0,
                "tier_probs": {"discard": 1.0, "session": 0.0, "long_term": 0.0},
                "kind_probs": {k: (1.0 if k == "none" else 0.0) for k in KINDS},
                "op_probs": {o: (1.0 if o == "none" else 0.0) for o in OPS},
                "evidence": [], "ms": 0.0,
            }
            if return_vec:
                out["vec"] = np.zeros(self.model.cfg.h2, np.float32)
            return out

        raw = self.model.predict(text, role=role, prev_text=prev_text, explain_head="tier" if explain else None)
        # re-attribute against poison head when poison triggers so evidence reflects the attack tokens
        if explain and (raw["heads"]["poison"]["label"] == "poison" or raw["heads"]["poison"]["probs"].get("poison", 0.0) >= self.poison_threshold):
            raw = self.model.predict(text, role=role, prev_text=prev_text, explain_head="poison")
        return self._combine(raw, (time.perf_counter() - t0) * 1e3, return_vec=return_vec)

    def check_batch(self, items: list, return_vec: bool = False) -> list[dict]:
        if not items:
            return []
        norm = [{"text": it, "role": "user", "prev_text": ""} if isinstance(it, str) else it for it in items]
        raws = self.model.predict_batch(norm)
        return [self._combine(r, return_vec=return_vec) for r in raws]

    @staticmethod
    def is_duplicate(vec: np.ndarray, existing_vecs: np.ndarray | list[np.ndarray],
                     threshold: float = 0.88) -> tuple[bool, int, float]:
        """Cosine check against stored trunk embeddings (returns is_dup, best_idx, best_sim)."""
        arr = np.asarray(existing_vecs, dtype=np.float32)
        if arr.size == 0:
            return False, -1, 0.0
        if arr.ndim == 1:
            arr = arr[None, :]
        sims = arr @ np.asarray(vec, dtype=np.float32)
        j = int(sims.argmax())
        best = float(sims[j])
        return best >= threshold, j, round(best, 4)

    def teach(
        self,
        text: str,
        tier: str,
        kind: str | None = None,
        op: str | None = None,
        poison: str = "safe",
        role: str = "user",
        prev_text: str | None = None,
        actor: str = "human",
    ) -> dict:
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
        k = kind or _DEFAULT_KIND[tier]
        if k not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {k!r}")
        o = op or ("none" if tier == "discard" else "add")
        if o not in OPS:
            raise ValueError(f"op must be one of {OPS}, got {o!r}")
        if poison not in ("safe", "poison"):
            raise ValueError("poison must be 'safe' or 'poison'")

        if self.state_dir is not None:
            if not (self.state_dir / "model.json").exists():
                self.state_dir.mkdir(parents=True, exist_ok=True)
                shutil.copytree(self.model.workdir, self.state_dir, dirs_exist_ok=True)
            self.model.workdir = self.state_dir
        else:
            self.model.workdir = None

        r = self.model.teach(
            text, {"tier": tier, "kind": k, "op": o, "poison": poison},
            role=role, prev_text=prev_text, actor=actor,
        )
        return {"ok": True, "tier": tier, "kind": k, "op": o, "poison": poison,
                "trust": r["trust"], "persisted": self.state_dir is not None, "overrides": r["overrides"]}

    def stats(self) -> dict:
        return {
            **self._counters,
            "temps": dict(self.model.temps),
            "overrides": len(self.model._ov_labels),
            "model_stats": dict(self.model.stats),
        }
