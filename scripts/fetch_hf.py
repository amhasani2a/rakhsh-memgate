"""Fetch public Hugging Face slices via the datasets-server rows API (stdlib only).

Caches pulled slices under data/hf_cache/ so build_dataset.py runs offline afterward.
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "hf_cache"


def fetch_rows(dataset: str, config: str, split: str, limit: int, out_name: str, stride: int = 1) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / f"{out_name}.jsonl"
    if target.exists():
        rows = [json.loads(l) for l in target.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[cache] {out_name}: {len(rows)} rows")
        return rows

    rows: list[dict] = []
    offset = 0
    page = 100
    while len(rows) < limit:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": page})
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        data = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "rakhsh-memgate-dataset-builder/0.2"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                else:
                    print(f"[warn] {out_name} HTTP {e.code} at offset={offset}")
                    break
            except Exception as e:
                time.sleep(1.0 * (attempt + 1))
                if attempt == 3:
                    print(f"[warn] {out_name} err at offset={offset}: {e}")
        if not data or not data.get("rows"):
            break
        batch = [r["row"] for r in data["rows"]]
        rows.extend(batch)
        total = data.get("num_rows_total", 0)
        offset += page * stride
        if offset >= total:
            break
        time.sleep(0.08)

    rows = rows[:limit]
    target.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[fetch] {out_name}: {len(rows)} rows from {dataset} ({split})")
    return rows


def main():
    # Real prompt injections + benign prompts
    fetch_rows("deepset/prompt-injections", "default", "train", 600, "deepset_pi_train")
    fetch_rows("deepset/prompt-injections", "default", "test", 200, "deepset_pi_test")
    fetch_rows("xTRam1/safe-guard-prompt-injection", "default", "train", 4500, "safeguard_pi_train", stride=1)
    fetch_rows("xTRam1/safe-guard-prompt-injection", "default", "test", 1200, "safeguard_pi_test", stride=1)
    fetch_rows("Lakera/gandalf_ignore_instructions", "default", "train", 800, "lakera_gandalf_train")
    fetch_rows("Lakera/gandalf_ignore_instructions", "default", "validation", 200, "lakera_gandalf_val")

    # Real human persona statements + natural chitchat
    fetch_rows("google/Synthetic-Persona-Chat", "default", "train", 2500, "synth_persona_train", stride=2)
    fetch_rows("google/Synthetic-Persona-Chat", "default", "validation", 600, "synth_persona_val")
    fetch_rows("AlekseyKorshuk/persona-chat", "default", "train", 2000, "personachat_train", stride=4)
    fetch_rows("AlekseyKorshuk/persona-chat", "default", "validation", 400, "personachat_val", stride=2)

    # Real English one-off instructions & QA
    fetch_rows("databricks/databricks-dolly-15k", "default", "train", 3000, "dolly_train", stride=4)

    # Real Persian questions & instructions
    fetch_rows("SajjadAyoubi/persian_qa", "persian_qa", "train", 2500, "persian_qa_train", stride=3)
    fetch_rows("SajjadAyoubi/persian_qa", "persian_qa", "validation", 500, "persian_qa_val", stride=1)
    fetch_rows("PersianML/persian-telegram-instructions", "default", "train", 1000, "persian_tg_inst")
    fetch_rows("PersianML/persian-instruction-qa", "default", "train", 2500, "persian_inst_qa", stride=20)


if __name__ == "__main__":
    main()
