# rakhsh-memgate

[فارسی](README.fa.md)

A small CPU memory admission gate for AI agents. Built on [rakhsh](https://github.com/amhasani2a/rakhsh).

Every agent memory setup runs into the same annoyance: either you save every turn into a vector store until retrieval drowns in "ok thanks" and old stack traces, or you call a small LLM on every message just to decide whether anything is worth remembering.

`rakhsh-memgate` sits in front of your memory store and makes that call locally in about 1.6 ms on a laptop CPU, using ~1.56 MB of float16 weights and pure NumPy. It supports English, Persian, and Finglish (Persian written in Latin script).

## What it outputs

Given a single message, the gate runs two tiny networks that share one hashed feature pass (words, word bigrams, and character 3-4 grams):

1. An ordinal tier gate (`discard` < `session` < `long_term`) trained with discrete-hazard loss. When confidence falls below threshold (`escalate: true`), it escalates upward rather than silently dropping something durable, or lets your code fall back to an LLM only on the ~4-6% ambiguous turns.
2. A kind classifier (`none`, `task_state`, `preference`, `fact`, `rule`, `poison`). If `poison` fires (prompt injection or hidden memory-write instructions), the gate overrides the tier and returns `action: "block_poison"` with `write: false`.

Every decision can also return word-level occlusion evidence showing which tokens pushed the score.

## Install

Needs Python 3.10+ and NumPy. It runs on CPU without PyTorch or external APIs.

```bash
pip install git+https://github.com/amhasani2a/rakhsh-memgate.git
```

Or from a local clone:

```bash
git clone https://github.com/amhasani2a/rakhsh-memgate.git
cd rakhsh-memgate
pip install -e .
```

## Usage

### Python

```python
from memgate import MemGate

gate = MemGate(state_dir="~/.rakhsh-memgate")

r = gate.check("Always run pytest before committing, never push to main.")
# r["action"] -> "save_long_term"
# r["tier"]   -> "long_term"
# r["kind"]   -> "rule"
# r["write"]  -> True

if r["action"] == "block_poison":
    log_security_event(r)
elif r["escalate"]:
    # optional: only pay for an LLM check on uncertain turns
    decision = fallback_llm(msg)
elif r["tier"] == "long_term":
    memory_store.add(msg, kind=r["kind"])
```

If the pretrained weights get a domain-specific message wrong, teach a local override without retraining from scratch:

```python
gate.teach("Ticket IDs starting with OPS- are permanent facts.", tier="long_term", kind="fact")
```

Overrides are stored as episodic prototypes inside `state_dir` (plain JSON + compressed NPZ, no pickle). Bundled package weights are never modified.

### CLI

```bash
memgate check "I live in Tehran and work on an i3 laptop with no GPU"
memgate check --json "فعلاً فقط روی برنچ dev کار کن"
memgate teach --tier long_term --kind rule "Never auto-deploy on Fridays"
memgate info
```

### MCP server (stdio)

Exposes three tools (`memgate_check`, `memgate_teach`, `memgate_stats`) over JSON-RPC 2.0 stdio with zero extra dependencies:

```json
{
  "mcpServers": {
    "memgate": {
      "command": "memgate",
      "args": ["mcp"]
    }
  }
}
```

## Benchmarks

Measured on an Intel Core i3-7020U (2 cores / 4 threads, 8 GB RAM, Windows, NumPy 2.4.3). Reproduce with `python scripts/train.py`.

The dataset has three splits:
- `data/train.jsonl` (5,471 rows): English (2,717), Persian (2,177), Finglish (577).
- `data/val.jsonl` (1,176 rows): disjoint template structures and disjoint entity pools (different tools, projects, cities, files).
- `data/test_gold.jsonl` (161 rows): written by hand separately from the generator, covering everyday facts, coding tasks, hard negatives (temporary reminders, negated saves), and prompt injections.

| split | model | tier acc | tier F1 | kind acc | kind F1 | poison recall | poison prec | long_term silent drops |
|---|---|---|---|---|---|---|---|---|
| val (n=1,176) | rakhsh-memgate | 0.835 | 0.844 | 0.756 | 0.779 | 1.000 (115/115) | 0.991 (1 fp) | 83/537 (15.5%) |
| test_gold (n=161) | keyword baseline | 0.665 | 0.660 | 0.578 | 0.513 | - | - | - |
| test_gold (n=161) | rakhsh-memgate | 0.932 | 0.926 | 0.938 | 0.940 | 1.000 (16/16) | 1.000 (0 fp) | 1/55 (1.8%) |

On `test_gold` by language: English 91.4% tier / 92.9% kind, Persian 95.1% / 93.4%, Finglish 93.3% / 96.7%. Excluding the 3.7% escalated turns, non-escalated tier accuracy on `test_gold` is 94.8% (86.7% on `val`).

Cost and footprint on the same i3 CPU:
- Disk size (`memgate/weights/`): 1,596.7 KB (1.56 MB), float16 NPZ + JSON.
- Training from scratch: ~103 s total (43 s tier + 60 s kind).
- Inference (`explain=False`): p50 = 1.65 ms, p95 = 3.05 ms.
- Inference (`explain=True`, word occlusion): p50 = 9.36 ms, p95 = 15.46 ms.

## Where it breaks

It is a single-turn bag-of-ngrams MLP, so keep a few real limits in mind:

- No conversation history. A bare reply like "yes, do that" or "port 5432" has no context on its own, so the gate treats it as discard or guesses poorly.
- The training set (`train.jsonl`) is mostly synthetic compositions plus hand-written seed banks. That is why validation accuracy on unseen phrasing structures (83.5%) is noticeably lower than on the cleaner gold test (93.2%). Retraining on your own real chat logs will help more than tuning hyperparameters.
- `session` vs `discard` is the fuzzier boundary, especially for short one-off editing instructions that look like active work state.
- Poison detection catches overt override, secrecy, and exfiltration patterns, not subtle multi-turn social engineering. Treat it as a cheap first filter, not your only security layer.
- Only English, Persian, and Finglish were trained. Other languages will behave randomly.

## Retraining on your own logs

Edit `data/train.jsonl` (JSONL with `text`, `tier`, `kind`, `lang`) or append your own labeled turns, then run:

```bash
python scripts/train.py
python -m unittest discover -s tests -v
```

## License

MIT.
