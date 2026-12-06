#!/usr/bin/env python3
"""Headless CLI exposing speaker discovery, discrete pool search,
enrollment, and label-override ingestion.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
ASR_DIR = TOOLS_DIR.parent
for p in (str(ASR_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from speaker_turn_matcher import (  # noqa: E402
    discover_candidates_on_disk,
    enroll_or_relabel_discrete,
    ingest_phone_overrides,
    search_discrete_pool,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Headless speaker discovery & enrollment CLI.")
    ap.add_argument("--memory-dir", default=str(ASR_DIR / "speaker_memory_v2"))
    ap.add_argument("--final-out", default=str(ASR_DIR / "final_output_v2"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_disc = sub.add_parser("discover", help="Scan discrete pool for recurring unnamed speakers.")
    p_disc.add_argument("--no-write-plan", action="store_true")

    p_srch = sub.add_parser("search-discrete", help="Find acoustically similar discrete clips.")
    p_srch.add_argument("--fk", default="")
    p_srch.add_argument("--text", default="")
    p_srch.add_argument("--session", default="")
    p_srch.add_argument("--min-sim", type=float, default=0.54)
    p_srch.add_argument("--limit", type=int, default=25)

    p_enr = sub.add_parser("enroll", help="Relabel clips or a recurring candidate and safely enroll.")
    p_enr.add_argument("--name", required=True)
    p_enr.add_argument("--candidate-id", default="")
    p_enr.add_argument("--fks", nargs="*", default=[])
    p_enr.add_argument("--fks-json", default="")

    p_ov = sub.add_parser("ingest-overrides", help="Apply external speakerNameOverrides JSON into local corpus & memory.")
    p_ov.add_argument("--overrides-json", required=True, help="Path to JSON list or {overrides:[...]}")

    args = ap.parse_args(argv)
    mem_dir = Path(args.memory_dir)
    final_out = Path(args.final_out)

    if args.cmd == "discover":
        res = discover_candidates_on_disk(mem_dir, final_out=final_out, update_plan=not args.no_write_plan)
    elif args.cmd == "search-discrete":
        res = search_discrete_pool(
            mem_dir, fk=args.fk, query_text=args.text, session_id=args.session,
            min_sim=args.min_sim, limit=args.limit,
        )
    elif args.cmd == "enroll":
        fks = list(args.fks)
        if args.fks_json:
            raw_fks = json.loads(Path(args.fks_json).read_text(encoding="utf-8"))
            if isinstance(raw_fks, list):
                fks.extend(str(x) for x in raw_fks)
        res = enroll_or_relabel_discrete(mem_dir, final_out, fks, args.name, candidate_id=args.candidate_id)
    elif args.cmd == "ingest-overrides":
        raw = json.loads(Path(args.overrides_json).read_text(encoding="utf-8"))
        ovs = raw.get("overrides", []) if isinstance(raw, dict) else raw
        res = ingest_phone_overrides(mem_dir, final_out, ovs)
    else:
        res = {"ok": False, "error": "unknown_command"}

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
