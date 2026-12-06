#!/usr/bin/env python3
"""Consolidated stage-by-stage batched CUDA ASR runner with length bucketing for run_transcription_v2.

Single source of truth for multi-file batch transcription (`run_transcription_v2` Stage 1-4):

Processes a manifest of WAV files across 4 stages so each heavy model loads ONCE:
  Stage 1: FSMN-VAD (loaded once, with 16 kHz resampling)
  Stage 2: DiariZen-v2 + CAM++ + ERes2NetV2 (kept warm across all files via keep_diar_models=True)
  Stage 3: FireRedASR2-LLM 8.3B (length-bucketed across files, in-memory PCM16)
  Stage 4: CT-Transformer (batched across all files) + Qwen3-ForcedAligner-0.6B (loaded ONCE)
           + Safe ITN + Dual-Embedding Turn Refinement + Output Generation
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional


def _make_args(rtv2, *, memory_root: Optional[str] = None, no_memory_save: bool = False):
    d = dict(rtv2.DEFAULTS)
    return SimpleNamespace(
        asr=d["asr"],
        device=d["device"],
        vad_device=d["device"],
        asr_device=d["device"],
        diar_device=d["device"],
        embed_device=d["device"],
        diarizer=d["diarizer"],
        diar_step=d["diar_step"],
        diar_bf16=d["diar_bf16"],
        diarizen_model=d["diarizen_model"],
        align_model=d["align_model"],
        no_align=False,
        pre_split=False,
        no_punc=False,
        punc=True,
        no_itn=False,
        itn=True,
        post_llm=d["post_llm"],
        vad_threshold=d["vad_threshold"],
        merge_gap_ms=d["merge_gap_ms"],
        max_chunk_ms=d["max_chunk_ms"],
        pad_ms=d["pad_ms"],
        num_speakers=0,
        mapping=None,
        memory=memory_root or d["memory_root"],
        no_memory=False,
        memory_threshold=d["memory_threshold"],
        memory_margin=d["memory_margin"],
        no_memory_save=no_memory_save,
        no_confirm=True,
        confirm=False,
        no_clean=False,
        clean=True,
        firered_llm_model=d["firered_llm_model"],
        pyannote_config=d["pyannote_config"],
        noise_gate=d["noise_gate"],
        context_rescore=False,
        no_turn_refine=False,
        no_mixed_split=False,
        auto_enroll=False,
        keep_diar_models=False,
    )


def _cache_path(cache_dir: Path, wav_path: Path, stage: int) -> Path:
    path_hash = hashlib.sha1(str(wav_path.resolve()).encode("utf-8")).hexdigest()[:10]
    return cache_dir / f"{wav_path.parent.name}__{wav_path.stem}__{path_hash}.s{stage}.pkl"


def _cleanup_file_caches(cache_dir: Path, wav_path: Path) -> None:
    for st in (1, 2, 3):
        p = _cache_path(cache_dir, wav_path, st)
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def run_stage_batch(
    pipeline_dir: Path,
    wav_paths: list[Path],
    max_batch_chunks: int = 1200,
    *,
    cache_dir: Optional[Path] = None,
    memory_root: Optional[Path] = None,
    force: bool = False,
    run_discovery: bool = True,
    no_memory_save: bool = False,
    cleanup_cache: bool = True,
) -> dict:
    pipeline_dir = Path(pipeline_dir).resolve()
    for p in (str(pipeline_dir), str(pipeline_dir / "tools"), str(pipeline_dir / "third_party" / "fireredasr2s")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import run_transcription_v2 as rtv2
    from diarizen_pipeline import (
        _get_cam_embedder,
        _resolve_modelscope_or_hf_dir,
        batched_funasr_embeddings,
        get_forced_aligner,
        split_chunks_with_forced_aligner,
    )
    from firered_llm_pipeline import apply_noise_gate, run_firered_llm_pipeline
    from postproc_pipeline import apply_safe_itn, restore_punctuation_ct

    args = _make_args(
        rtv2,
        memory_root=str(memory_root) if memory_root is not None else None,
        no_memory_save=no_memory_save,
    )
    wav_paths = [Path(w) for w in wav_paths]
    todo = wav_paths if force else [w for w in wav_paths if not (w.parent / f"{w.stem}_dialogue.json").exists()]
    if not todo:
        print("=== Stage-Batch Runner: all WAVs already transcribed ===", flush=True)
        return {"totalWavs": 0, "stages": {}, "files": []}

    cache_dir = Path(cache_dir) if cache_dir is not None else (pipeline_dir / "final_output_v2" / ".stage_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"totalWavs": len(todo), "stages": {}, "files": []}
    t_all = time.perf_counter()
    print(f"=== Stage-Batch Runner: {len(todo)} pending WAV(s) ===", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: FSMN-VAD (loaded ONCE, with 16 kHz resampling via load_audio)
    # ------------------------------------------------------------------
    s1_todo = [w for w in todo if force or not _cache_path(cache_dir, w, 1).exists()]
    if s1_todo:
        from funasr import AutoModel

        vad_spec = _resolve_modelscope_or_hf_dir(
            rtv2.DEFAULTS["vad_model"],
            "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch",
            require_file="config.yaml",
        )
        t0 = time.perf_counter()
        print(f"[Stage 1/4] Loading FSMN-VAD once for {len(s1_todo)} file(s)...", flush=True)
        try:
            vad = AutoModel(
                model=vad_spec,
                device=rtv2._funasr_device(args.vad_device),
                disable_update=True,
                disable_pbar=True,
                disable_log=True,
            )
        except Exception:
            vad = AutoModel(
                model=vad_spec,
                device="cpu",
                disable_update=True,
                disable_pbar=True,
                disable_log=True,
            )
        try:
            for i, w in enumerate(s1_todo, 1):
                t_f = time.perf_counter()
                wav, _sr = rtv2.load_audio(w)
                res = vad.generate(
                    input=wav,
                    max_single_segment_time=30000,
                    speech_noise_thres=args.vad_threshold,
                )
                segs = (res[0].get("value") if res and isinstance(res[0], dict) else None) or []
                merged = []
                cur = None
                for a, b in segs:
                    if cur is None:
                        cur = [a, b]
                    elif a - cur[1] <= args.merge_gap_ms and b - cur[0] <= args.max_chunk_ms:
                        cur[1] = b
                    else:
                        merged.append((cur[0] / 1000.0, cur[1] / 1000.0))
                        cur = [a, b]
                if cur:
                    merged.append((cur[0] / 1000.0, cur[1] / 1000.0))
                _cache_path(cache_dir, w, 1).write_bytes(
                    pickle.dumps({"vad_intervals": merged, "vad_sec": round(time.perf_counter() - t_f, 3)})
                )
                if i % 10 == 0 or i == len(s1_todo):
                    print(f"  [Stage 1] {i}/{len(s1_todo)} done ({round(time.perf_counter() - t0, 1)}s)", flush=True)
        finally:
            del vad
            rtv2._release_gpu_cache()
        metrics["stages"]["vad_total_sec"] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------
    # Stage 2: DiariZen-v2 + CAM++ + ERes2NetV2 (kept warm across ALL files!)
    # ------------------------------------------------------------------
    s2_todo = [w for w in todo if force or not _cache_path(cache_dir, w, 2).exists()]
    if s2_todo:
        t0 = time.perf_counter()
        print(f"[Stage 2/4] Running DiariZen + Embeddings (models warm) across {len(s2_todo)} file(s)...", flush=True)
        memory = rtv2.load_memory(args)
        args.keep_diar_models = True
        try:
            for i, w in enumerate(s2_todo, 1):
                t_f = time.perf_counter()
                wav, sr = rtv2.load_audio(w)
                tracks = rtv2.run_diarization(w, wav, sr, args)
                embeddings = rtv2.cluster_embeddings(wav, sr, tracks, args) if memory is not None else {}
                _cache_path(cache_dir, w, 2).write_bytes(
                    pickle.dumps({
                        "tracks": tracks,
                        "embeddings": embeddings,
                        "diar_sec": round(time.perf_counter() - t_f, 3),
                    })
                )
                if i % 10 == 0 or i == len(s2_todo):
                    print(f"  [Stage 2] {i}/{len(s2_todo)} done ({round(time.perf_counter() - t0, 1)}s)", flush=True)
        finally:
            args.keep_diar_models = False
            rtv2.MODEL_CACHE.clear()
            rtv2._release_gpu_cache()
        metrics["stages"]["diarization_total_sec"] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------
    # Stage 3: FireRedASR2-LLM 8.3B with length bucketing across files
    # ------------------------------------------------------------------
    s3_todo = [w for w in todo if force or not _cache_path(cache_dir, w, 3).exists()]
    if s3_todo:
        t0 = time.perf_counter()
        print(f"[Stage 3/4] Collecting & length-bucketing chunks across {len(s3_todo)} file(s)...", flush=True)
        all_items = []
        file_light_chunks = {}
        for w in s3_todo:
            s1 = pickle.loads(_cache_path(cache_dir, w, 1).read_bytes())
            wav, sr = rtv2.load_audio(w)
            f_chunks = rtv2.build_speaker_aware_chunks(s1["vad_intervals"], [], wav, sr, args)
            file_light_chunks[w] = [{k: v for k, v in c.items() if k != "audio"} for c in f_chunks]
            for idx, c in enumerate(f_chunks):
                dur = float(c.get("end", 0.0)) - float(c.get("start", 0.0))
                all_items.append((dur, w, idx, c))

        all_items.sort(key=lambda item: item[0])
        file_texts = {w: [""] * len(file_light_chunks[w]) for w in s3_todo}
        file_metas = {w: [None] * len(file_light_chunks[w]) for w in s3_todo}
        backend = "firered-max"

        for b_start in range(0, len(all_items), max_batch_chunks):
            batch = all_items[b_start:b_start + max_batch_chunks]
            batch_chunks = [item[3] for item in batch]
            t_b = time.perf_counter()
            print(
                f"  [Stage 3] Decoding length-bucketed batch "
                f"({b_start + 1}..{b_start + len(batch)} / {len(all_items)})...",
                flush=True,
            )
            texts, meta_list = run_firered_llm_pipeline(
                chunks=batch_chunks,
                llm_dir=args.firered_llm_model,
                scratch_root=Path(tempfile.gettempdir()) / "asr_v2_tmp",
                mode=backend,
                context_rescore=False,
                release_gpu_fn=rtv2._release_gpu_cache,
            )
            print(f"  [Stage 3] Batch decoded in {round(time.perf_counter() - t_b, 2)}s", flush=True)
            for pos, (_, w, idx, _) in enumerate(batch):
                file_texts[w][idx] = texts[pos]
                file_metas[w][idx] = meta_list[pos] if meta_list else None
            gc.collect()

        for w in s3_todo:
            f_chunks = file_light_chunks[w]
            f_texts = file_texts[w]
            for c, t in zip(f_chunks, f_texts):
                c["text"] = t
            _cache_path(cache_dir, w, 3).write_bytes(
                pickle.dumps({
                    "chunks": f_chunks,
                    "texts": f_texts,
                    "backend": backend,
                    "meta_list": file_metas[w],
                })
            )
        metrics["stages"]["asr_total_sec"] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------
    # Stage 4: CT-Transformer + Cached ForcedAligner + Turn Refinement + Outputs
    # ------------------------------------------------------------------
    print(f"[Stage 4/4] Punctuation, ForcedAligner & output generation for {len(todo)} file(s)...", flush=True)
    t0 = time.perf_counter()
    loaded = []
    all_punc_chunks = []
    for w in todo:
        s1 = pickle.loads(_cache_path(cache_dir, w, 1).read_bytes())
        s2 = pickle.loads(_cache_path(cache_dir, w, 2).read_bytes())
        s3 = pickle.loads(_cache_path(cache_dir, w, 3).read_bytes())
        chunks, filtered_segments = apply_noise_gate(
            s3["chunks"], s2["tracks"], s3["meta_list"], gate_mode=args.noise_gate, backend=s3["backend"]
        )
        if args.clean:
            for c in chunks:
                c["text"] = rtv2.clean_v1(c["text"])
        for c in chunks:
            c["raw_speaker"] = rtv2.assign_speaker(c, s2["tracks"])
        all_punc_chunks.extend(chunks)
        loaded.append((w, s1, s2, s3, chunks, filtered_segments))

    if all_punc_chunks:
        t_punc = time.perf_counter()
        restore_punctuation_ct(all_punc_chunks, device=args.device)
        rtv2._release_gpu_cache()
        print(
            f"  [Stage 4] CT-Transformer done for {len(all_punc_chunks)} chunks "
            f"in {round(time.perf_counter() - t_punc, 2)}s",
            flush=True,
        )

    memory = rtv2.load_memory(args)
    mem_dir = Path(args.memory) if memory is not None else None
    from speaker_turn_matcher import (
        discover_candidates_on_disk,
        load_clerk_guard_matrix,
        rebuild_speaker_mapping_from_turns,
        refine_session_with_audio,
    )

    clerk_mat = load_clerk_guard_matrix(mem_dir) if mem_dir is not None else None
    final_root = (pipeline_dir / "final_output_v2").resolve()

    # Load Qwen3-ForcedAligner ONCE for all files in Stage 4!
    fa_model = get_forced_aligner(args, rtv2.MODEL_CACHE)
    eres_m = rtv2.get_speaker_embedder(args) if memory is not None else None
    try:
        cam_m = _get_cam_embedder(rtv2.MODEL_CACHE, args.embed_device) if memory is not None else None
    except Exception:
        cam_m = None

    try:
        for i, (w, s1, s2, s3, chunks, filtered_segments) in enumerate(loaded, 1):
            wav, sr = rtv2.load_audio(w)
            audio_dur = round(len(wav) / float(sr), 3) if sr > 0 else 0.0
            tracks = s2["tracks"]
            embeddings = s2["embeddings"]
            chunks, align_dt = split_chunks_with_forced_aligner(
                chunks=chunks,
                tracks=tracks,
                wav=wav,
                sr=sr,
                args=args,
                assign_speaker_fn=rtv2.assign_speaker,
                clean_fn=rtv2.clean_v1 if args.clean else (lambda x: (x or "").strip()),
                itn_fn=apply_safe_itn,
                apply_itn=True,
                fa_model=fa_model,
            )
            stats = rtv2.cluster_stats(chunks, tracks)
            suggestions = rtv2.identify_clusters(embeddings, memory, args)
            mapping = rtv2.resolve_mapping(stats, args, suggestions)
            for k, sug in suggestions.items():
                if k in stats:
                    stats[k]["memory"] = sug
            turns = rtv2.build_turns(chunks, tracks, mapping, args.clean)

            turn_refine_info = {"refined": False}
            if memory is not None and not getattr(args, "no_turn_refine", False):
                out_resolved = w.parent.resolve()
                in_final_out = (out_resolved == final_root) or (final_root in out_resolved.parents)
                try:
                    rel_key = (out_resolved / f"{w.stem}_dialogue.json").relative_to(final_root).as_posix()
                except ValueError:
                    rel_key = f"{w.parent.name}/{w.stem}_dialogue.json"
                turns, turn_refine_info = refine_session_with_audio(
                    turns=turns,
                    wav=wav,
                    sr=sr,
                    mem=memory,
                    eres_model=eres_m,
                    cam_model=cam_m,
                    batched_embed_fn=batched_funasr_embeddings,
                    clerk_mat=clerk_mat,
                    rel_key=rel_key,
                    session_id=out_resolved.name,
                    stem=w.stem,
                    has_wav=True,
                    memory_dir=mem_dir,
                    update_queues=(in_final_out and not getattr(args, "no_memory_save", False)),
                    auto_split=not getattr(args, "no_mixed_split", False),
                )
                mapping = rebuild_speaker_mapping_from_turns(turns, mapping)

            added = (
                rtv2.enroll_clusters(embeddings, mapping, stats, memory, args, w)
                if getattr(args, "auto_enroll", False)
                else []
            )
            if memory is not None and getattr(args, "auto_enroll", False) and not getattr(args, "no_memory_save", False):
                memory.save()
            memory_info = {
                "enabled": memory is not None,
                "root": str(mem_dir) if mem_dir is not None else None,
                "threshold": args.memory_threshold,
                "margin": args.memory_margin,
                "suggestions": suggestions,
                "turn_refine": turn_refine_info,
                "enrolled": added,
                "people": memory.summary() if memory is not None else [],
            }
            postproc_info = {
                "punc": True,
                "itn": True,
                "post_llm": False,
                "aligned": True,
                "align_elapsed_s": round(align_dt, 2),
            }
            rtv2.write_outputs(
                w, w.parent, chunks, s3["texts"], s3["backend"], tracks,
                stats, mapping, turns, round(s1["vad_sec"] + s2["diar_sec"] + align_dt, 2),
                args, memory_info, filtered_segments=filtered_segments,
                postproc_info=postproc_info, audio_duration=audio_dur,
            )
            if cleanup_cache:
                _cleanup_file_caches(cache_dir, w)
            metrics["files"].append({
                "wav": str(w),
                "turns": len(turns),
                "speakers": len(stats),
                "vad_sec": s1["vad_sec"],
                "diar_sec": s2["diar_sec"],
                "align_sec": round(align_dt, 2),
                "turn_refine": turn_refine_info.get("counts", {}),
            })
            if i % 10 == 0 or i == len(loaded):
                print(f"  [Stage 4] Finalized {i}/{len(loaded)} file(s)", flush=True)
    finally:
        del fa_model
        rtv2.MODEL_CACHE.clear()
        rtv2._release_gpu_cache()

    metrics["stages"]["postproc_align_total_sec"] = round(time.perf_counter() - t0, 2)

    if run_discovery and mem_dir is not None and not no_memory_save:
        try:
            disc = discover_candidates_on_disk(mem_dir, final_out=pipeline_dir / "final_output_v2", update_plan=True)
            cands = disc.get("candidates", [])
            metrics["speakerDiscovery"] = disc
            metrics["globalSpeakerReview"] = {
                "discretePoolCount": disc.get("discrete_count", 0),
                "globalClusters": len(cands),
                "reviewCandidates": len(cands),
            }
            print(
                f"  [Discrete Speaker Discovery] {disc.get('discrete_count', 0)} discrete clips, "
                f"{len(cands)} high-cohesion recurring candidate(s) ready for optional naming.",
                flush=True,
            )
        except Exception as exc:
            print(f"  [Discrete Speaker Discovery skipped] {exc}", flush=True)

    metrics["totalSeconds"] = round(time.perf_counter() - t_all, 2)
    print(f"=== Stage-Batch Runner finished in {metrics['totalSeconds']}s ===", flush=True)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-dir", required=True)
    parser.add_argument("--wav-list", required=True, help="JSON file listing WAV paths to process")
    parser.add_argument("--max-batch-chunks", type=int, default=1200)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--memory-root", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-discovery", action="store_true")
    parser.add_argument("--no-memory-save", action="store_true")
    args = parser.parse_args(argv)

    wavs = [Path(p) for p in json.loads(Path(args.wav_list).read_text(encoding="utf-8"))]
    metrics = run_stage_batch(
        Path(args.pipeline_dir),
        wavs,
        max_batch_chunks=args.max_batch_chunks,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        memory_root=Path(args.memory_root) if args.memory_root else None,
        force=args.force,
        run_discovery=not args.no_discovery,
        no_memory_save=args.no_memory_save,
    )
    if args.metrics_out:
        Path(args.metrics_out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
