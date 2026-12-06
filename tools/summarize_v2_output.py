# -*- coding: utf-8 -*-
"""Summarize a run_transcription_v2 output directory."""
import sys, json
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent


def main(out_dir: Path):
    rows = []
    for p in sorted(out_dir.glob("*_dialogue.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        mpath = p.with_name(p.name.replace("_dialogue.json", "_manifest.json"))
        m = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        rows.append({
            "audio": d.get("audio_file"),
            "turns": d.get("total_turns"),
            "speakers": d.get("speaker_count"),
            "chars": d.get("total_chars"),
            "mapping": d.get("speaker_mapping", {}),
            "runtime_s": m.get("runtime_seconds"),
            "git_commit": m.get("git_commit"),
        })
    (out_dir / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# v2 批量转写汇总", "", "| 音频 | 说话人数 | 轮次 | 字数 | 耗时(s) |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['audio']} | {r['speakers']} | {r['turns']} | {r['chars']} | {r['runtime_s']} |")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir/'summary.md'} ({len(rows)} files)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "final_output_v2")
