"""Stands in for the Swift helper in tests: same JSON-lines protocol, canned answers."""

import json
import sys
import time

TREE = {
    "app": "Notes",
    "bundle": "com.apple.Notes",
    "pid": 42,
    "window": "Notes",
    "truncated": False,
    "nodes": [
        {"id": "e1", "role": "AXWindow", "title": "Notes", "depth": 0, "frame": [0, 0, 1440, 900]},
        {"id": "e2", "role": "AXButton", "desc": "New Note", "depth": 1, "frame": [100, 10, 20, 20],
         "actions": ["AXPress"]},
    ],
}

for line in sys.stdin:
    req = json.loads(line)
    method, params, rid = req["method"], req.get("params", {}), req["id"]
    if method == "ping":
        out = {"id": rid, "result": {"version": "fake", "trusted": True}}
    elif method == "tree":
        out = {"id": rid, "result": TREE}
    elif method == "echo":
        out = {"id": rid, "result": params}
    elif method == "sleep":
        time.sleep(float(params.get("seconds", 10)))
        out = {"id": rid, "result": {}}
    elif method == "die":
        sys.exit(3)
    else:
        out = {"id": rid, "error": {"code": "unknown_method", "message": f"Unknown method {method}.",
                                     "data": {"method": method}}}
    # A stray line first, to prove the client matches responses by id.
    sys.stdout.write(json.dumps({"id": -1, "result": {}}) + "\n")
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
