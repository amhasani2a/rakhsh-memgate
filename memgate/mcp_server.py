from __future__ import annotations

import json
import sys

from . import __version__
from .gate import KINDS, OPS, ROLES, TIERS, MemGate

TOOLS = [
    {
        "name": "memgate_check",
        "description": "Decide whether a turn should be discarded, kept for the session, saved/updated/forgotten in long-term memory, or blocked as memory poisoning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Message to evaluate."},
                "role": {"type": "string", "enum": ROLES, "default": "user"},
                "prev_text": {"type": "string", "description": "Optional previous turn for context."},
                "explain": {"type": "boolean", "default": True},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memgate_teach",
        "description": "Record a local override without retraining.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "tier": {"type": "string", "enum": TIERS},
                "kind": {"type": "string", "enum": KINDS},
                "op": {"type": "string", "enum": OPS},
                "poison": {"type": "string", "enum": ["safe", "poison"], "default": "safe"},
                "role": {"type": "string", "enum": ROLES, "default": "user"},
                "prev_text": {"type": "string"},
            },
            "required": ["text", "tier"],
        },
    },
    {
        "name": "memgate_stats",
        "description": "Return gate counters and calibration metadata.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class MCPServer:
    def __init__(self, gate: MemGate, actor: str = "agent:mcp"):
        self.gate = gate
        self.actor = actor

    def handle(self, req: dict) -> dict | None:
        mid = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        if mid is None:
            return None
        try:
            if method == "initialize":
                res = {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "rakhsh-memgate", "version": __version__},
                }
            elif method == "tools/list":
                res = {"tools": TOOLS}
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                if name == "memgate_check":
                    data = self.gate.check(
                        args["text"],
                        role=args.get("role", "user"),
                        prev_text=args.get("prev_text"),
                        explain=bool(args.get("explain", True)),
                    )
                elif name == "memgate_teach":
                    data = self.gate.teach(
                        args["text"],
                        args["tier"],
                        args.get("kind"),
                        args.get("op"),
                        args.get("poison", "safe"),
                        args.get("role", "user"),
                        args.get("prev_text"),
                        actor=self.actor,
                    )
                elif name == "memgate_stats":
                    data = self.gate.stats()
                else:
                    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown tool: {name}"}}
                res = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}], "isError": False}
            elif method == "ping":
                res = {}
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method: {method}"}}
            return {"jsonrpc": "2.0", "id": mid, "result": res}
        except Exception as e:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0", "id": mid,
                    "result": {"content": [{"type": "text", "text": str(e)}], "isError": True},
                }
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}}


def run_stdio(server: MCPServer) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = server.handle(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
