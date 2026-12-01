from __future__ import annotations

import argparse
import json
import os
import pathlib

from . import __version__
from .gate import KINDS, OPS, ROLES, TIERS, MemGate

DEFAULT_STATE = os.environ.get("MEMGATE_HOME", str(pathlib.Path.home() / ".rakhsh-memgate"))


def _dump(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="memgate", description="CPU memory admission gate for AI agents.")
    ap.add_argument("--version", action="version", version=f"rakhsh-memgate {__version__}")
    ap.add_argument("--state", default=DEFAULT_STATE, help="directory for local teach() overrides")
    ap.add_argument("--weights", default=None, help="override bundled weights directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="evaluate a message")
    c.add_argument("text", nargs="+")
    c.add_argument("--role", choices=ROLES, default="user")
    c.add_argument("--prev", default=None, help="previous turn text for context")
    c.add_argument("--json", action="store_true", dest="as_json")
    c.add_argument("--no-explain", action="store_true")

    t = sub.add_parser("teach", help="add a local override")
    t.add_argument("--tier", required=True, choices=TIERS)
    t.add_argument("--kind", choices=KINDS, default=None)
    t.add_argument("--op", choices=OPS, default=None)
    t.add_argument("--poison", choices=["safe", "poison"], default="safe")
    t.add_argument("--role", choices=ROLES, default="user")
    t.add_argument("--prev", default=None)
    t.add_argument("text", nargs="+")

    sub.add_parser("info", help="show model stats")
    sub.add_parser("mcp", help="run MCP server over stdio")

    args = ap.parse_args(argv)
    gate = MemGate(weights_dir=args.weights, state_dir=args.state)

    if args.cmd == "check":
        r = gate.check(" ".join(args.text), role=args.role, prev_text=args.prev, explain=not args.no_explain)
        if args.as_json:
            return _dump(r)
        flag = " [escalate]" if r["escalate"] else ""
        ev = ", ".join(f"{w} ({s:.2f})" for w, s in r["evidence"][:4])
        print(f"{r['action']} | tier={r['tier']} kind={r['kind']} op={r['op']} poison={r['poison_score']:.2f} conf={r['confidence']:.2f}{flag} | {r['ms']:.2f}ms")
        if ev:
            print(f"evidence: {ev}")
        return None
    if args.cmd == "teach":
        return _dump(gate.teach(" ".join(args.text), args.tier, args.kind, args.op, args.poison, args.role, args.prev))
    if args.cmd == "info":
        return _dump(gate.stats())
    if args.cmd == "mcp":
        from .mcp_server import MCPServer, run_stdio
        return run_stdio(MCPServer(gate))


if __name__ == "__main__":
    main()
