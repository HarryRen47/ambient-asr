#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-session speaker clustering, interactive/scripted confirmation (skippable),
and thread-safe atomic 0.1s in-place refresh of dialogue/speaker outputs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import threading
from pathlib import Path
from typing import Dict, List

ASR_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ASR_DIR))
sys.path.insert(0, str(ASR_DIR / "tools"))

from speaker_memory import (
    BROADCAST_NAMES,
    SpeakerMemory,
    cluster_global_unknowns,
)

DEFAULT_FINAL_OUT = ASR_DIR / "final_output_v2"
DEFAULT_MEMORY = ASR_DIR / "speaker_memory_v2"
_IO_LOCK = threading.Lock()
_BROADCAST_TEXT_RE = re.compile(
    r"(下一站|换乘地铁|\d+号线|列车即将到达|文明乘车|爱心礼让|请把座位|请.*号.*顾客|门迎服务台|准备就餐|乘客您好)"
)


def is_broadcast_text(text: str) -> bool:
    return bool(_BROADCAST_TEXT_RE.search(text or ""))


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _s2_cache_map(s2_cache_dirs: List[Path] | None = None) -> Dict[str, Path]:
    if s2_cache_dirs is None:
        s2_cache_dirs = [
            DEFAULT_FINAL_OUT / ".stage_cache",
            ASR_DIR / ".cache" / "stage_cache",
        ]
    s2_map = {}
    for cdir in s2_cache_dirs:
        if cdir.exists():
            for p in cdir.glob("*.s2.pkl"):
                s2_map[p.stem] = p
    return s2_map


def collect_local_clusters(
    final_out: Path,
    memory: SpeakerMemory,
    s2_cache_dirs: List[Path] | None = None,
    min_cluster_dur: float = 1.5,
):
    """Collect unmatched speaker clusters across all finalized sessions."""
    s2_map = _s2_cache_map(s2_cache_dirs)
    nodes = []
    auto_matched = []
    for spk_file in sorted(final_out.rglob("*_speakers.json")):
        if spk_file.parent == final_out:
            continue
        stem = spk_file.stem.removesuffix("_speakers")
        session_id = spk_file.parent.name
        s2_path = s2_map.get(f"{session_id}__{stem}.s2")
        if s2_path is None:
            continue
        s2_data = pickle.loads(s2_path.read_bytes())
        embs = s2_data.get("embeddings") or {}
        raw_txt = spk_file.read_text(encoding="utf-8").strip()
        if not raw_txt:
            continue
        spk_doc = json.loads(raw_txt)
        stats = spk_doc.get("speakers") or {}

        for raw_spk, val in embs.items():
            info = stats.get(raw_spk) or {}
            dur = float(info.get("duration", 0.0))
            if dur < min_cluster_dur:
                continue
            e1 = val["e1"] if isinstance(val, dict) else val
            e2 = val.get("e2") if isinstance(val, dict) else None
            name, score, margin = memory.identify(e1, cam_vector=e2)
            if name is not None:
                auto_matched.append({
                    "session_id": session_id,
                    "stem": stem,
                    "speaker": raw_spk,
                    "name": name,
                    "score": round(float(score), 4),
                    "duration": dur,
                })
                continue
            nodes.append({
                "file_key": f"{session_id}/{stem}",
                "session_id": session_id,
                "stem": stem,
                "speakers_json": str(spk_file),
                "speaker": raw_spk,
                "e1": e1,
                "e2": e2,
                "duration": dur,
                "samples": info.get("samples") or [],
            })
    return nodes, auto_matched


def refresh_file_labels(out_dir: Path, stem: str, raw_to_new: Dict[str, str], memory_summary: List[dict]):
    """Thread-safe atomic in-place update of _speakers.json, _dialogue.json, and _dialogue.md."""
    spk_path = out_dir / f"{stem}_speakers.json"
    dlg_path = out_dir / f"{stem}_dialogue.json"
    md_path = out_dir / f"{stem}_dialogue.md"

    with _IO_LOCK:
        if spk_path.exists():
            txt = spk_path.read_text(encoding="utf-8").strip()
            if txt:
                doc = json.loads(txt)
                mapping = doc.get("mapping") or {}
                for raw_spk, new_name in raw_to_new.items():
                    mapping[raw_spk] = new_name
                    if raw_spk in (doc.get("speakers") or {}):
                        doc["speakers"][raw_spk]["name"] = new_name
                doc["mapping"] = mapping
                if isinstance(doc.get("memory"), dict):
                    doc["memory"]["people"] = memory_summary
                _atomic_write_text(spk_path, json.dumps(doc, ensure_ascii=False, indent=2))

        if dlg_path.exists():
            dtxt = dlg_path.read_text(encoding="utf-8").strip()
            if dtxt:
                ddoc = json.loads(dtxt)
                turns = ddoc.get("dialogue") or []
                for t in turns:
                    if t.get("manual_override"):
                        continue
                    rs = t.get("raw_speaker")
                    if rs in raw_to_new:
                        t["speaker"] = raw_to_new[rs]
                    # Keep obvious PA broadcast turns labeled separately instead of polluting people
                    if is_broadcast_text(t.get("text", "")) and raw_to_new.get(rs) not in BROADCAST_NAMES:
                        t["speaker"] = "广播"
                ddoc["dialogue"] = turns
                _atomic_write_text(dlg_path, json.dumps(ddoc, ensure_ascii=False, indent=2))

                if md_path.exists():
                    lines = [f"# {stem} 对话转录\n"]
                    for t in turns:
                        m0, s0 = divmod(int(t["start"]), 60)
                        m1, s1 = divmod(int(t["end"]), 60)
                        lines.append(f"- **[{m0:02d}:{s0:02d}–{m1:02d}:{s1:02d}] {t['speaker']}**：{t['text']}")
                    _atomic_write_text(md_path, "\n".join(lines) + "\n")


def mark_single_turn_label(final_out: Path, sid: str, stem: str, start: float, end: float, new_label: str) -> bool:
    """Manually re-label or isolate a single mis-clustered dialogue turn without touching the whole cluster."""
    out_dir = final_out / sid
    dlg_path = out_dir / f"{stem}_dialogue.json"
    md_path = out_dir / f"{stem}_dialogue.md"
    if not dlg_path.exists():
        return False
    with _IO_LOCK:
        ddoc = json.loads(dlg_path.read_text(encoding="utf-8"))
        turns = ddoc.get("dialogue") or []
        changed = False
        for t in turns:
            if abs(float(t["start"]) - start) < 0.05 and abs(float(t["end"]) - end) < 0.05:
                t["speaker"] = new_label
                t["manual_override"] = True
                changed = True
        if not changed:
            return False
        ddoc["dialogue"] = turns
        _atomic_write_text(dlg_path, json.dumps(ddoc, ensure_ascii=False, indent=2))
        if md_path.exists():
            lines = [f"# {stem} 对话转录\n"]
            for t in turns:
                m0, s0 = divmod(int(t["start"]), 60)
                m1, s1 = divmod(int(t["end"]), 60)
                lines.append(f"- **[{m0:02d}:{s0:02d}–{m1:02d}:{s1:02d}] {t['speaker']}**：{t['text']}")
            _atomic_write_text(md_path, "\n".join(lines) + "\n")
    return True


def build_review_plan(
    final_out: Path = DEFAULT_FINAL_OUT,
    memory_dir: Path = DEFAULT_MEMORY,
    s2_cache_dirs: List[Path] | None = None,
    sim_threshold: float = 0.64,
    apply_anonymous_unification: bool = True,
):
    mem = SpeakerMemory(memory_dir)
    nodes, auto_matched = collect_local_clusters(final_out, mem, s2_cache_dirs)
    global_clusters = cluster_global_unknowns(nodes, sim_threshold=sim_threshold)

    per_file_map: Dict[tuple, Dict[str, str]] = {}
    for am in auto_matched:
        per_file_map.setdefault((am["session_id"], am["stem"]), {})[am["speaker"]] = am["name"]
    if apply_anonymous_unification:
        for gc in global_clusters:
            gid = gc["global_id"]
            for m in gc["members"]:
                stem = m["file_key"].split("/", 1)[1]
                per_file_map.setdefault((m["session_id"], stem), {})[m["speaker"]] = gid

    if per_file_map:
        mem_sum = mem.summary()
        for (sid, stem), rmap in per_file_map.items():
            refresh_file_labels(final_out / sid, stem, rmap, mem_sum)

    review_items = []
    for gc in global_clusters:
        if gc["total_duration"] < 15.0 and gc["file_count"] < 2:
            continue
        review_items.append({
            "global_id": gc["global_id"],
            "file_count": gc["file_count"],
            "session_count": gc["session_count"],
            "total_duration": gc["total_duration"],
            "samples": gc["samples"][:4],
            "members": gc["members"],
        })

    plan_path = final_out / "pending_speaker_review.json"
    plan_payload = {
        "auto_matched_count": len(auto_matched),
        "total_unknown_nodes": len(nodes),
        "total_global_clusters": len(global_clusters),
        "review_candidates": review_items,
    }
    with _IO_LOCK:
        _atomic_write_text(plan_path, json.dumps(plan_payload, ensure_ascii=False, indent=2))
    return plan_payload, global_clusters


def apply_confirmations(
    confirmations: Dict[str, str],
    final_out: Path = DEFAULT_FINAL_OUT,
    memory_dir: Path = DEFAULT_MEMORY,
    s2_cache_dirs: List[Path] | None = None,
    sim_threshold: float = 0.64,
):
    """Apply user confirmations directly using locked members from pending_speaker_review.json (never shifts indices)."""
    plan_path = final_out / "pending_speaker_review.json"
    if not plan_path.exists():
        build_review_plan(final_out, memory_dir, s2_cache_dirs, sim_threshold=sim_threshold)

    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    by_gid = {c["global_id"]: c for c in plan_doc.get("review_candidates", [])}
    s2_map = _s2_cache_map(s2_cache_dirs)
    mem = SpeakerMemory(memory_dir)

    enrolled_summary = []
    cohort_added = 0
    per_file_map: Dict[tuple, Dict[str, str]] = {}
    resolved_gids = set()

    for gid, chosen_name in confirmations.items():
        name = (chosen_name or "").strip()
        if not name or name.lower() in ("skip", "跳过"):
            resolved_gids.add(gid)
            continue
        gc = by_gid.get(gid)
        if not gc:
            continue
        resolved_gids.add(gid)
        is_noise = name in BROADCAST_NAMES
        if gc.get("turn_members"):
            # Turn-level purified candidate: update exact turn_idx entries and enroll audio embeddings
            turns_by_file: Dict[tuple, List[dict]] = {}
            for tm in gc["turn_members"]:
                turns_by_file.setdefault((tm["session_id"], tm["stem"]), []).append(tm)
            for (sid, stem), tms in turns_by_file.items():
                out_dir = final_out / sid
                dlg_path = out_dir / f"{stem}_dialogue.json"
                md_path = out_dir / f"{stem}_dialogue.md"
                wav_path = out_dir / f"{stem}.wav"
                if not dlg_path.exists():
                    continue
                selected_turns = []
                with _IO_LOCK:
                    ddoc = json.loads(dlg_path.read_text(encoding="utf-8"))
                    turns = ddoc.get("dialogue") or []
                    for tm in tms:
                        ti = int(tm["turn_idx"])
                        if 0 <= ti < len(turns):
                            turns[ti]["speaker"] = name
                            turns[ti]["manual_override"] = True
                            selected_turns.append((float(turns[ti]["start"]), float(turns[ti]["end"]), float(tm.get("duration", 0.0))))
                    ddoc["dialogue"] = turns
                    _atomic_write_text(dlg_path, json.dumps(ddoc, ensure_ascii=False, indent=2))
                    if md_path.exists():
                        lines = [f"# {stem} 对话转录\n"]
                        for t in turns:
                            m0, s0 = divmod(int(t["start"]), 60)
                            m1, s1 = divmod(int(t["end"]), 60)
                            lines.append(f"- **[{m0:02d}:{s0:02d}–{m1:02d}:{s1:02d}] {t['speaker']}**：{t['text']}")
                        _atomic_write_text(md_path, "\n".join(lines) + "\n")
                per_file_map[(sid, stem)] = {}
                # Extract clean dual embedding on disk for those turns
                if wav_path.exists() and selected_turns:
                    try:
                        from types import SimpleNamespace
                        import numpy as np
                        import run_transcription_v2 as rtv2
                        import diarizen_pipeline as dp
                        wav, sr = rtv2.load_audio(wav_path)
                        clips = [
                            wav[max(0, int(a * sr)):min(len(wav), int(b * sr))]
                            for a, b, d in selected_turns if (b - a) >= 1.5
                        ]
                        if clips:
                            args_e = SimpleNamespace(embed_device="cuda:0", device="cuda:0")
                            eres = rtv2.get_speaker_embedder(args_e)
                            cam = dp._get_cam_embedder(rtv2.MODEL_CACHE, args_e.device)
                            e1 = dp.batched_funasr_embeddings(eres, clips, batch_size=16, max_len_ratio=1.01)
                            e2 = dp.batched_funasr_embeddings(cam, clips, batch_size=16, max_len_ratio=1.01)
                            tot_d = sum(len(c) / sr for c in clips)
                            if is_noise:
                                for k in range(len(clips)):
                                    if mem.add_cohort(e1[k], e2[k]):
                                        cohort_added += 1
                            else:
                                w = np.array([len(c) for c in clips], dtype=np.float32)
                                w /= w.sum()
                                m1 = (e1 * w[:, None]).sum(axis=0)
                                m2 = (e2 * w[:, None]).sum(axis=0)
                                if mem.add(name, m1, session=stem, duration=tot_d, cam_vector=m2):
                                    enrolled_summary.append({"name": name, "session": stem, "duration": round(tot_d, 1)})
                    except Exception:
                        pass
            continue

        for m in gc.get("members", []):
            sid = m["session_id"]
            stem = m["file_key"].split("/", 1)[1]
            per_file_map.setdefault((sid, stem), {})[m["speaker"]] = name

            s2_path = s2_map.get(f"{sid}__{stem}.s2")
            if s2_path is None or m["duration"] < 2.5:
                continue
            s2_data = pickle.loads(s2_path.read_bytes())
            val = (s2_data.get("embeddings") or {}).get(m["speaker"])
            if val is None:
                continue
            e1 = val["e1"] if isinstance(val, dict) else val
            e2 = val.get("e2") if isinstance(val, dict) else None
            if is_noise:
                if mem.add_cohort(e1, e2):
                    cohort_added += 1
            else:
                if mem.add(name, e1, session=stem, duration=m["duration"], cam_vector=e2):
                    enrolled_summary.append({"name": name, "session": stem, "duration": m["duration"]})

    with _IO_LOCK:
        mem.save()
        if resolved_gids and plan_path.exists():
            plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
            plan_doc["review_candidates"] = [
                c for c in plan_doc.get("review_candidates", []) if c["global_id"] not in resolved_gids
            ]
            _atomic_write_text(plan_path, json.dumps(plan_doc, ensure_ascii=False, indent=2))

    mem_sum = mem.summary()
    for (sid, stem), rmap in per_file_map.items():
        refresh_file_labels(final_out / sid, stem, rmap, mem_sum)

    return {
        "enrolled": enrolled_summary,
        "cohort_added": cohort_added,
        "people": mem_sum,
        "refreshed_files": len(per_file_map),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="Cluster unmatched speakers & unify anonymous labels across files")
    p_plan.add_argument("--final-out", default=str(DEFAULT_FINAL_OUT))
    p_plan.add_argument("--memory", default=str(DEFAULT_MEMORY))
    p_plan.add_argument("--threshold", type=float, default=0.64)

    p_app = sub.add_parser("apply", help="Apply JSON {global_id: name} confirmations and refresh files")
    p_app.add_argument("--json", required=True, help="Path to confirmation mapping JSON")
    p_app.add_argument("--final-out", default=str(DEFAULT_FINAL_OUT))
    p_app.add_argument("--memory", default=str(DEFAULT_MEMORY))
    p_app.add_argument("--threshold", type=float, default=0.64)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        payload, _ = build_review_plan(Path(args.final_out), Path(args.memory), sim_threshold=args.threshold)
        print(json.dumps({
            "auto_matched_count": payload["auto_matched_count"],
            "total_unknown_nodes": payload["total_unknown_nodes"],
            "total_global_clusters": payload["total_global_clusters"],
            "review_candidates_count": len(payload["review_candidates"]),
            "top_10_candidates": [
                {k: v for k, v in c.items() if k != "members"}
                for c in payload["review_candidates"][:10]
            ],
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "apply":
        confs = json.loads(Path(args.json).read_text(encoding="utf-8"))
        res = apply_confirmations(confs, Path(args.final_out), Path(args.memory), sim_threshold=args.threshold)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
