"""Prepare pinned partitions and run the local, feedback-only search baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .data import _lock, load_market, prepare_data
from .environment import Session
from .scoring import Scorer
from .search import search


def _json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def baseline(args):
    # Pin provenance and panel to one publication even if a prepare runs concurrently.
    with _lock(args.market.parent / ".market.lock", shared=True):
        market = load_market(args.market)
        manifest = args.market.with_name("manifest.json").read_bytes()
    dates = market["close"].index
    f0, f1 = map(pd.Timestamp, args.feedback)
    j0, j1 = map(pd.Timestamp, args.judge)
    if not dates[0] <= f0 < f1 < j0 < j1 <= dates[-1]:
        raise ValueError("require market start <= feedback start < feedback end < judge start < judge end <= market end")
    if args.output.exists():
        raise FileExistsError(f"use a new run directory, not {args.output}")
    settings = {"pool_size": args.pool_size, "top_k": args.top_k, "cost_bps": args.cost_bps}
    visible = {k: v.loc[:f1] for k, v in market.items()}
    session = Session(Scorer(visible, f0, f1, **settings).score)
    expression = search(session, args.seed)
    held_out = None
    if session.submission is not None:
        held_out = Scorer({k: v.loc[:j1] for k, v in market.items()}, j0, j1, **settings).score(session.submission)
    config = {"feedback": args.feedback, "judge": args.judge, **settings, "seed": args.seed,
              "submission_protocol": session.protocol, "budget": session.budget, "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
              "python": platform.python_version(), "versions": {k: version(k) for k in ("numpy", "pandas", "pyarrow")}}
    report = {"method": "local_seeded_search", "attempts": session.attempts, "submitted": expression,
              **session.outcome(held_out),
              "model_calls": 0, "scope": "open-price reference with assumed costs; development smoke only"}
    args.output.mkdir(parents=True, exist_ok=False)
    _json(args.output / "config.json", config)
    (args.output / "manifest.json").write_bytes(manifest)
    _json(args.output / "trace.json", session.trace)
    _json(args.output / "report.json", report)
    print(json.dumps({"run": str(args.output), "submitted": expression, "attempts": session.attempts,
                      "judge_net_active": held_out and held_out["net_active"]}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    p = cmds.add_parser("prepare", help="download ModelScope daily partitions")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--workers", type=int, default=6)
    b = cmds.add_parser("baseline", help="run one feedback / held-out research task")
    b.add_argument("--market", type=Path, required=True)
    b.add_argument("--feedback", nargs=2, metavar=("START", "END"), required=True)
    b.add_argument("--judge", nargs=2, metavar=("START", "END"), required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--seed", type=int, default=17)
    b.add_argument("--top-k", type=int, default=5)
    b.add_argument("--pool-size", type=int, default=30)
    b.add_argument("--cost-bps", type=float, default=10)
    args = parser.parse_args()
    if args.cmd == "prepare":
        print(prepare_data(args.cache, args.output, args.start, args.end, workers=args.workers))
    else:
        baseline(args)


if __name__ == "__main__":
    main()
