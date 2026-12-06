# -*- coding: utf-8 -*-
"""
Production pipeline v2.4 (zero-pyannote lean architecture: 8.3B N-best MBR + DiariZen/Dual-Embedder + Pure-NumPy + Batched ForcedAligner).

Default (auto on GPU):
  [1] FSMN-VAD intervals (kept intact before ASR to preserve 8.3B accuracy; optional --pre-split)
  [2] Standalone DiariZen-v2 (FP32, step=3.2s) + Batched ERes2NetV2/CAM++ (ratio=1.01) + EigenRatio Spectral Clustering + Pure-NumPy Reconstruction
  [3] FireRedASR2-LLM (8.3B, Two-Stage Left-Padding Batch) Top-3 N-best + hp80_agc MBR consensus
  [4] Calibrated Pure 8.3B + Diarization Noise/Hallucination Gate (balanced default, recoverable filtered_segments)
  [5] CT-Transformer punctuation -> Batched In-Memory Qwen3-ForcedAligner-0.6B -> Char & Clause Viterbi sub-turn split -> Safe-ITN (optional --post-llm)
  [6] clean_v1 repetition cleanup + speaker memory + turn building + Markdown/JSON reports
"""
from __future__ import annotations

import os
import sys
import re
import gc
import json
import time
import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "third_party" / "fireredasr2s"))

from collections import Counter, defaultdict

from diarizen_pipeline import (
    DEFAULT_DIARIZEN_REPO,
    DEFAULT_FA_REPO,
    run_diarizen_diarization,
    split_chunks_with_forced_aligner,
)
from firered_llm_pipeline import apply_noise_gate, run_firered_llm_pipeline
from postproc_pipeline import apply_safe_itn, run_postprocess
from speaker_turn_matcher import (
    load_clerk_guard_matrix,
    rebuild_speaker_mapping_from_turns,
    refine_session_with_audio,
)

PIPELINE_VERSION = "2.4"

DEFAULTS = {
    "asr": "auto",
    "device": "cuda:0",
    "diarizer": "diarizen",
    "diar_step": 3.2,
    "diar_bf16": False,
    "diarizen_model": os.environ.get("DIARIZEN_MODEL", DEFAULT_DIARIZEN_REPO),
    "align_model": os.environ.get("QWEN_ALIGN_MODEL", DEFAULT_FA_REPO),
    "vad_threshold": 0.5,
    "merge_gap_ms": 500,
    "max_chunk_ms": 30000,
    "pad_ms": 250,
    "clean": True,
    "noise_gate": "balanced",
    "punc": True,
    "itn": True,
    "post_llm": "off",
    "num_speakers": 0,
    "firered_llm_model": os.environ.get(
        "FIRERED_LLM_MODEL_DIR",
        str(Path.home() / ".cache" / "modelscope" / "models" / "FireRedASR2-LLM"),
    ),
    "pyannote_config": os.environ.get(
        "PYANNOTE_CONFIG",
        str(
            Path.home()
            / ".cache"
            / "modelscope"
            / "models"
            / "pyannote--speaker-diarization-community-1"
            / "snapshots"
            / "master"
            / "config.yaml"
        ),
    ),
    "vad_model": "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "memory_root": str(ROOT / "speaker_memory_v2"),
    "speaker_embedder": "iic/speech_eres2netv2_sv_zh-cn_16k-common",
    "memory_threshold": 0.55,
    "memory_margin": 0.05,
}

SPEAKER_SUGGESTIONS = ["我", "同伴", "第三人", "广播", "服务员", "路人"]
MODEL_CACHE = {}


# ----------------------------------------------------------------------------
# utils
# ----------------------------------------------------------------------------
def format_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}" if h else f"{m:02d}:{s:05.2f}"


def cjk_len(t: str) -> int:
    return len(re.sub(r"[^\u4e00-\u9fff]", "", t or ""))


def clean_v1(t: str) -> str:
    t = t or ""
    # Require >=3 contiguous repeats so legitimate 2-repeat PA announcements aren't truncated
    t = re.sub(r"(.{6,40}?)\1{2,}", r"\1", t)
    t = re.sub(r"([\u4e00-\u9fff])\1{2,}", r"\1\1", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"(?<![A-Za-z0-9.,!?;:'\"-])\s+|\s+(?![A-Za-z0-9])", "", t)
    return t.strip()


def load_audio(path: Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    sr = int(sr)
    if target_sr and sr != target_sr and len(wav) > 0:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(target_sr, sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    return wav, sr


# ----------------------------------------------------------------------------
# [1] segmentation
# ----------------------------------------------------------------------------
def _funasr_device(device: str) -> str:
    """funasr AutoModel device arg: accepts cuda:N / cpu; mps support is patchy,
    so try mps and let the caller fall back to cpu on failure."""
    return device


def build_vad_intervals(audio_path: Path, args) -> Tuple[List[Tuple[float, float]], np.ndarray, int]:
    from funasr import AutoModel
    from diarizen_pipeline import _resolve_modelscope_or_hf_dir

    wav, sr = load_audio(audio_path)
    vad_spec = _resolve_modelscope_or_hf_dir(
        DEFAULTS["vad_model"],
        "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch",
        require_file="config.yaml",
    )
    try:
        vad = AutoModel(model=vad_spec, device=_funasr_device(args.vad_device),
                        disable_update=True)
    except Exception:
        print(f"    VAD: device {args.vad_device} unsupported by funasr, falling back to cpu")
        vad = AutoModel(model=vad_spec, device="cpu", disable_update=True)
    res = vad.generate(
        input=wav,
        max_single_segment_time=30000,
        speech_noise_thres=args.vad_threshold,
    )
    segs = (res[0].get("value") or []) if (res and isinstance(res[0], dict)) else []
    del vad
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
    return merged, wav, sr


def build_speaker_aware_chunks(
    vad_intervals: List[Tuple[float, float]],
    tracks: List[Tuple[float, float, str]],
    wav: np.ndarray,
    sr: int,
    args,
) -> List[Dict]:
    """Split merged VAD intervals at substantial smoothed speaker-turn boundaries before ASR."""
    pad_s = args.pad_ms / 1000.0
    total_dur = len(wav) / sr
    min_side_dur = 1.50
    chunks: List[Dict] = []

    for va, vb in vad_intervals:
        # Build a 1D non-overlapping timeline inside [va, vb] so overlapping backchannels
        # do not shift split boundaries into the middle of an ongoing utterance.
        pts = {va, vb}
        ov_trks: List[Tuple[float, float, str]] = []
        for ta, tb, spk in tracks:
            oa, ob = max(va, float(ta)), min(vb, float(tb))
            if ob - oa >= 0.25:
                ov_trks.append((oa, ob, spk))
                pts.add(oa)
                pts.add(ob)

        split_spans: List[Tuple[float, float, float, float]] = []
        if ov_trks:
            sorted_pts = sorted(pts)
            timeline: List[List] = []
            for i in range(len(sorted_pts) - 1):
                pa, pb = sorted_pts[i], sorted_pts[i + 1]
                if pb - pa < 0.02:
                    continue
                mid = 0.5 * (pa + pb)
                active = [(tb - ta, spk) for ta, tb, spk in ov_trks if ta <= mid <= tb]
                if active:
                    active.sort(reverse=True)
                    spk = active[0][1]
                else:
                    spk = min(ov_trks, key=lambda x: max(x[0] - mid, mid - x[1], 0.0))[2]
                if timeline and timeline[-1][2] == spk:
                    timeline[-1][1] = pb
                else:
                    timeline.append([pa, pb, spk])

            # Repeatedly absorb any fragment shorter than min_side_dur into its adjacent neighbor
            while len(timeline) >= 2:
                coalesced: List[List] = []
                for seg in timeline:
                    if coalesced and coalesced[-1][2] == seg[2]:
                        coalesced[-1][1] = seg[1]
                    else:
                        coalesced.append(list(seg))
                timeline = coalesced
                if len(timeline) < 2:
                    break
                min_idx = min(range(len(timeline)), key=lambda idx: timeline[idx][1] - timeline[idx][0])
                if timeline[min_idx][1] - timeline[min_idx][0] >= min_side_dur:
                    break
                if min_idx == 0:
                    timeline[1][0] = timeline[0][0]
                    timeline.pop(0)
                elif min_idx == len(timeline) - 1:
                    timeline[-2][1] = timeline[-1][1]
                    timeline.pop(-1)
                else:
                    left_dur = timeline[min_idx - 1][1] - timeline[min_idx - 1][0]
                    right_dur = timeline[min_idx + 1][1] - timeline[min_idx + 1][0]
                    if left_dur >= right_dur or timeline[min_idx - 1][2] == timeline[min_idx + 1][2]:
                        timeline[min_idx - 1][1] = timeline[min_idx][1]
                        timeline.pop(min_idx)
                    else:
                        timeline[min_idx + 1][0] = timeline[min_idx][0]
                        timeline.pop(min_idx)

            if len(timeline) >= 2:
                for ca, cb, _ in timeline:
                    split_spans.append((ca, cb, max(0.0, ca - pad_s), min(total_dur, cb + pad_s)))

        if not split_spans:
            split_spans.append((va, vb, max(0.0, va - pad_s), min(total_dur, vb + pad_s)))

        for ca, cb, audio_a, audio_b in split_spans:
            st, et = int(audio_a * sr), int(audio_b * sr)
            if et - st < 160:
                continue
            chunks.append({"start": ca, "end": cb, "audio": wav[st:et]})
    return chunks


def build_chunks(audio_path: Path, args) -> Tuple[List[Dict], np.ndarray, int]:
    """Standalone VAD chunker (kept for external compatibility)."""
    vad_intervals, wav, sr = build_vad_intervals(audio_path, args)
    chunks = build_speaker_aware_chunks(vad_intervals, [], wav, sr, args)
    return chunks, wav, sr


# ----------------------------------------------------------------------------
# [2] ASR backend (FireRedASR2-LLM 8.3B N-Best MBR)
# ----------------------------------------------------------------------------
def _release_gpu_cache() -> None:
    """释放 MODEL_CACHE 中驻留的模型并强制回收显存，确保加载 8.3B / 后处理大模型前显存充裕。"""
    if MODEL_CACHE:
        MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_asr_backend(args) -> str:
    backend = args.asr
    if backend != "auto":
        return backend
    has_llm = (Path(args.firered_llm_model) / "Qwen2-7B-Instruct").exists()
    if not (has_llm and torch.cuda.is_available()):
        raise FileNotFoundError(
            f"FireRedASR2-LLM model or CUDA unavailable: {args.firered_llm_model}"
        )
    return "firered-max"


def run_asr_with_meta(chunks: List[Dict], args) -> Tuple[List[str], str, Optional[List[Dict]]]:
    backend = _resolve_asr_backend(args)
    print(f">>> ASR backend: {backend}")
    t0 = time.time()
    if backend not in ("firered-llm", "firered-max"):
        raise ValueError(f"unsupported ASR backend in final v2.2 workflow: {backend}")
    texts, meta_list = run_firered_llm_pipeline(
        chunks=chunks,
        llm_dir=args.firered_llm_model,
        scratch_root=Path(tempfile.gettempdir()) / "asr_v2_tmp",
        mode=backend,
        context_rescore=bool(getattr(args, "context_rescore", False)),
        release_gpu_fn=_release_gpu_cache,
    )
    print(f"    ASR done in {time.time() - t0:.1f}s")
    return texts, backend, meta_list


# ----------------------------------------------------------------------------
# [3] diarization
# ----------------------------------------------------------------------------
def _smooth_track_intervals(tracks: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
    """平滑极短瞬态抖动：移除孤立 <0.25s 杂刺，吸收同一人连说中间的 <=0.35s 伪切分，合并 <=0.35s 间隔。"""
    if not tracks:
        return []
    ordered = sorted((float(a), float(b), str(s)) for a, b, s in tracks if float(b) > float(a))
    # 1. Drop tiny isolated <0.25s blips when multiple segments exist
    if len(ordered) > 2:
        ordered = [t for t in ordered if (t[1] - t[0]) >= 0.25] or ordered
    # 2. Coalesce consecutive same speaker within 0.35s
    coalesced: List[List] = []
    for a, b, s in ordered:
        if coalesced and coalesced[-1][2] == s and a - coalesced[-1][1] <= 0.35:
            coalesced[-1][1] = max(coalesced[-1][1], b)
        else:
            coalesced.append([a, b, s])
    # 3. Absorb <=0.35s blip of speaker B sandwiched tightly between speaker A
    if len(coalesced) >= 3:
        out: List[List] = []
        i = 0
        while i < len(coalesced):
            cur = coalesced[i]
            if (
                out
                and i + 1 < len(coalesced)
                and (cur[1] - cur[0]) <= 0.35
                and out[-1][2] == coalesced[i + 1][2]
                and cur[0] - out[-1][1] <= 0.45
                and coalesced[i + 1][0] - cur[1] <= 0.45
            ):
                out[-1][1] = max(out[-1][1], coalesced[i + 1][1])
                i += 2
                continue
            if out and out[-1][2] == cur[2] and cur[0] - out[-1][1] <= 0.35:
                out[-1][1] = max(out[-1][1], cur[1])
            else:
                out.append(list(cur))
            i += 1
        coalesced = out
    return [(round(a, 3), round(b, 3), s) for a, b, s in coalesced]


def _extract_single_cluster_emb(model, wav: np.ndarray, sr: int, tracks, spk: str, max_sec: float = 30.0) -> Optional[np.ndarray]:
    intervals = sorted([(a, b) for a, b, s in tracks if s == spk], key=lambda x: x[1] - x[0], reverse=True)
    chunks, total = [], 0.0
    for a, b in intervals:
        x = wav[max(0, int(a * sr)):min(len(wav), int(b * sr))]
        if len(x) == 0:
            continue
        chunks.append(x)
        total += len(x) / sr
        if total >= max_sec:
            break
    if total < 0.45 or not chunks:
        return None
    x = np.concatenate(chunks)
    e = model.generate(input=x, cache={})[0]["spk_embedding"].cpu().numpy().flatten()
    e = e / max(1e-9, np.linalg.norm(e))
    return e.astype(np.float32)


def refine_diarization_tracks(
    tracks: List[Tuple[float, float, str]], wav: np.ndarray, sr: int, args
) -> List[Tuple[float, float, str]]:
    """去除瞬态毛刺，吸收极小幻觉簇，并使用 ERes2NetV2 谨慎合并同人过拆分簇。"""
    smoothed = _smooth_track_intervals(tracks)
    durs = Counter()
    for a, b, s in smoothed:
        durs[s] += b - a
    if len(durs) <= 1:
        return smoothed

    embedder = get_speaker_embedder(args)
    total_speech = sum(durs.values()) + 1e-6
    major = [s for s, d in durs.most_common() if d >= 3.0]
    embs = {}
    for s in sorted(durs):
        e = _extract_single_cluster_emb(embedder, wav, sr, smoothed, s)
        if e is not None:
            embs[s] = e

    remap = {s: s for s in durs}
    # 1. Absorb tiny phantom micro-clusters (<1.8s and <3% speech) into closest major cluster
    if len(major) >= 2:
        for s, d in durs.items():
            if d < 1.8 and (d / total_speech) < 0.03 and s in embs:
                best_m = max(
                    (m for m in major if m in embs),
                    key=lambda m: float(embs[s] @ embs[m]),
                    default=None,
                )
                if best_m is not None:
                    remap[s] = best_m

    # 2. Conservatively merge obvious ERes2NetV2 over-splits (calibrated to avoid merging different same-gender voices)
    # Only merge if smaller cluster < 8s & cos >= 0.68, or two larger clusters have cos >= 0.78
    changed = True
    while changed:
        changed = False
        active = Counter()
        for a, b, s in smoothed:
            active[remap[s]] += b - a
        cand_spks = [s for s, _ in active.most_common()]
        for i in range(len(cand_spks)):
            si = cand_spks[i]
            if si not in embs:
                continue
            for j in range(i + 1, len(cand_spks)):
                sj = cand_spks[j]
                if sj not in embs:
                    continue
                sim = float(embs[si] @ embs[sj])
                smaller_dur = min(active[si], active[sj])
                if (smaller_dur < 8.0 and sim >= 0.68) or sim >= 0.78:
                    # Merge sj into larger cluster si
                    for k, v in list(remap.items()):
                        if v == sj:
                            remap[k] = si
                    changed = True
                    break
            if changed:
                break

    merged_tracks = [(a, b, remap.get(s, s)) for a, b, s in smoothed]
    final_tracks = _smooth_track_intervals(merged_tracks)
    final_spks = len({s for _, _, s in final_tracks})
    if final_spks != len(durs):
        print(f"    diarization refine: {len(durs)} -> {final_spks} speakers after ERes2NetV2 cleanup")
    return final_tracks


def run_diarization(audio_path: Path, wav: np.ndarray, sr: int, args) -> List[Tuple[float, float, str]]:
    diarizer = getattr(args, "diarizer", DEFAULTS["diarizer"])
    if diarizer != "pyannote":
        return run_diarizen_diarization(
            wav=wav,
            sr=sr,
            args=args,
            model_cache=MODEL_CACHE,
            get_eres_fn=get_speaker_embedder,
            smooth_fn=_smooth_track_intervals,
        )

    from pyannote.audio import Pipeline

    if not Path(args.pyannote_config).exists():
        raise FileNotFoundError(f"pyannote config not found: {args.pyannote_config}")
    key = ("pyannote", args.pyannote_config, args.diar_device)
    if key not in MODEL_CACHE:
        pipe = Pipeline.from_pretrained(str(args.pyannote_config))
        dev = torch.device(args.diar_device.split(":")[0])
        if dev.type in ("cuda", "mps") and (
                (dev.type == "cuda" and torch.cuda.is_available())
                or (dev.type == "mps" and torch.backends.mps.is_available())):
            try:
                pipe.to(dev)
            except Exception:
                print(f"    diarization: device {dev} unsupported, staying on cpu")
        MODEL_CACHE[key] = pipe
    pipe = MODEL_CACHE[key]
    kwargs = {}
    if args.num_speakers and args.num_speakers > 0:
        kwargs["num_speakers"] = args.num_speakers
    t0 = time.time()

    dur = len(wav) / sr
    block_s, ov_s = 600.0, 30.0
    if dur <= block_s + 120.0:
        res = pipe(str(audio_path), **kwargs)
        raw_tracks = [(t.start, t.end, s) for t, s in res.speaker_diarization]
    else:
        # >12m long audio: 10-min overlapping blocks + ERes2NetV2 stitching prevents VBx single-speaker collapse
        embedder = get_speaker_embedder(args)
        step = block_s - ov_s
        global_protos: Dict[str, List[np.ndarray]] = {}
        raw_tracks = []
        cursor = 0.0
        block_idx = 0
        while cursor < dur - 1.0:
            end_s = min(dur, cursor + block_s)
            bw = wav[int(cursor * sr):int(end_s * sr)]
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                bp = Path(tf.name)
            try:
                sf.write(str(bp), bw, sr, subtype="PCM_16")
                res = pipe(str(bp), **kwargs)
                b_tracks = [(t.start, t.end, s) for t, s in res.speaker_diarization]
            finally:
                bp.unlink(missing_ok=True)

            local_spks = sorted({s for _, _, s in b_tracks})
            local_embs = {}
            for ls in local_spks:
                v = _extract_single_cluster_emb(embedder, bw, sr, b_tracks, ls, max_sec=25.0)
                if v is not None:
                    local_embs[ls] = v

            ov_scores = defaultdict(lambda: defaultdict(float))
            if block_idx > 0:
                for la, lb, ls in b_tracks:
                    if la >= ov_s + 1.0:
                        continue
                    ga, gb = cursor + la, cursor + lb
                    for pa, pb, gs in raw_tracks:
                        if pb < cursor - 1.0:
                            continue
                        o = min(gb, pb) - max(ga, pa)
                        if o > 0:
                            ov_scores[ls][gs] += o

            spk_dur = Counter()
            for a, b, s in b_tracks:
                spk_dur[s] += b - a
            used_global = set()
            local_to_global = {}
            for ls, _ in spk_dur.most_common():
                v = local_embs.get(ls)
                best_g, best_score = None, -1.0
                for gs, vecs in global_protos.items():
                    if gs in used_global:
                        continue
                    emb_sim = max((float(v @ pv) for pv in vecs), default=0.0) if v is not None else 0.0
                    ov_tot = sum(ov_scores[ls].values()) + 1e-6
                    ov_frac = ov_scores[ls].get(gs, 0.0) / ov_tot if ov_tot > 1.0 else 0.0
                    comb = emb_sim + 0.25 * ov_frac
                    if comb > best_score:
                        best_score = comb
                        best_g = gs
                if best_g is not None and best_score >= 0.45:
                    local_to_global[ls] = best_g
                    used_global.add(best_g)
                    if v is not None and spk_dur[ls] >= 3.0 and len(global_protos[best_g]) < 12:
                        global_protos[best_g].append(v)
                else:
                    new_g = f"SPEAKER_{len(global_protos):02d}"
                    local_to_global[ls] = new_g
                    used_global.add(new_g)
                    global_protos[new_g] = [v] if v is not None else []

            keep_from = (ov_s / 2.0) if block_idx > 0 else 0.0
            keep_to = (end_s - cursor - ov_s / 2.0) if end_s < dur - 0.5 else (end_s - cursor)
            for a, b, ls in b_tracks:
                ca, cb = max(a, keep_from), min(b, keep_to)
                if cb - ca > 0.05:
                    raw_tracks.append((cursor + ca, cursor + cb, local_to_global[ls]))
            if end_s >= dur - 0.5:
                break
            cursor += step
            block_idx += 1

    tracks = refine_diarization_tracks(raw_tracks, wav, sr, args)
    print(f"    diarization: {len(tracks)} tracks, {len({s for _,_,s in tracks})} speakers, "
          f"{time.time()-t0:.1f}s")
    return tracks


def assign_speaker(chunk: Dict, tracks: List[Tuple[float, float, str]]) -> str:
    best, best_ov = None, 0.0
    for a, b, spk in tracks:
        ov = min(chunk["end"], b) - max(chunk["start"], a)
        if ov > best_ov:
            best, best_ov = spk, ov
    if best is not None:
        return best
    # nearest track
    mid = (chunk["start"] + chunk["end"]) / 2
    if tracks:
        return min(tracks, key=lambda x: min(abs(mid - x[0]), abs(mid - x[1])))[2]
    return "UNKNOWN"


def get_speaker_embedder(args):
    from funasr import AutoModel
    from diarizen_pipeline import _resolve_modelscope_or_hf_dir
    spec = _resolve_modelscope_or_hf_dir(
        DEFAULTS["speaker_embedder"],
        "iic--speech_eres2netv2_sv_zh-cn_16k-common",
        require_file="config.yaml",
    )
    key = ("spk_embed", spec, args.embed_device)
    if key not in MODEL_CACHE:
        try:
            MODEL_CACHE[key] = AutoModel(model=spec,
                                         device=_funasr_device(args.embed_device),
                                         disable_update=True, disable_pbar=True, disable_log=True)
        except Exception:
            MODEL_CACHE[key] = AutoModel(model=spec,
                                         device="cpu", disable_update=True, disable_pbar=True, disable_log=True)
    return MODEL_CACHE[key]


def cluster_embeddings(wav, sr, tracks, args) -> Dict[str, dict | np.ndarray]:
    """Extract normalized dual embeddings (ERes2NetV2 + CAM++) per speaker cluster (up to 30s audio)."""
    eres_model = get_speaker_embedder(args)
    cam_model = None
    try:
        from diarizen_pipeline import _get_cam_embedder
        cam_model = _get_cam_embedder(MODEL_CACHE, args.embed_device)
    except Exception:
        cam_model = None
    out = {}
    for spk in sorted({s for _, _, s in tracks}):
        e1 = _extract_single_cluster_emb(eres_model, wav, sr, tracks, spk, max_sec=30.0)
        if e1 is None:
            continue
        e2 = _extract_single_cluster_emb(cam_model, wav, sr, tracks, spk, max_sec=30.0) if cam_model is not None else None
        out[spk] = {"e1": e1, "e2": e2} if e2 is not None else e1
    return out


def _split_dual(val):
    if isinstance(val, dict):
        return val.get("e1"), val.get("e2")
    return val, None


def load_memory(args):
    root = getattr(args, "memory", None)
    if not root:
        return None
    from speaker_memory import SpeakerMemory
    return SpeakerMemory(root)


def identify_clusters(embeddings: Dict[str, dict | np.ndarray], memory, args) -> Dict[str, dict]:
    """Ask the multi-prototype dual memory (with AS-Norm when cohort ready) for a name suggestion per cluster."""
    out = {}
    if memory is None or not getattr(memory, "people", None):
        return out
    for spk, val in embeddings.items():
        e1, e2 = _split_dual(val)
        name, score, margin = memory.identify(
            e1, threshold=getattr(args, "memory_threshold", DEFAULTS["memory_threshold"]),
            margin=getattr(args, "memory_margin", DEFAULTS["memory_margin"]), top2=True, cam_vector=e2)
        out[spk] = {
            "name": name or "UNKNOWN",
            "accepted": bool(name),
            "score": round(float(score), 4),
            "margin": round(float(margin), 4),
        }
    return out


def enroll_clusters(embeddings, mapping, stats, memory, args, audio_path: Path) -> List[dict]:
    """Enroll confirmed person clusters as new dual-embedding prototypes (or add broadcast to cohort)."""
    if memory is None or getattr(args, "no_memory_save", False):
        return []
    added = []
    session = audio_path.stem
    for spk, val in embeddings.items():
        e1, e2 = _split_dual(val)
        name = mapping.get(spk, "")
        dur = float(stats.get(spk, {}).get("duration", 0.0))
        if dur < 2.5:
            continue
        if not is_person_name(name):
            # Broadcast / passerby labels strengthen the clean AS-Norm impostor cohort
            if name in ("广播", "路人", "服务员", "环境"):
                memory.add_cohort(e1, e2)
            continue
        sc = memory.scores(e1, cam_vector=e2)
        if sc.get(name, 0.0) >= 0.99:
            continue
        if memory.add(name, e1, session=session, duration=dur, cam_vector=e2):
            added.append({"speaker": spk, "name": name, "duration": round(dur, 1)})
    return added


def cluster_stats(chunks: List[Dict], tracks) -> Dict:
    raw = {}
    for c in chunks:
        spk = c.get("raw_speaker") or assign_speaker(c, tracks)
        raw.setdefault(spk, []).append(c)
    out = {}
    for spk, items in raw.items():
        dur = sum(c["end"] - c["start"] for c in items)
        chars = sum(cjk_len(c["text"]) for c in items)
        rms_vals = [float(np.sqrt(np.mean(c["audio"] ** 2) + 1e-12)) for c in items if c.get("audio") is not None and len(c["audio"]) > 0]
        med_db = round(20.0 * np.log10(float(np.median(rms_vals))), 1) if rms_vals else None
        samples = [c["text"] for c in sorted(items, key=lambda x: x["end"] - x["start"], reverse=True)[:3]]
        out[spk] = {"duration": round(dur, 1), "chunks": len(items),
                    "chars": chars, "rms_db": med_db, "samples": samples}
    return out


# ----------------------------------------------------------------------------
# [4] speaker mapping
# ----------------------------------------------------------------------------
GENERIC_RE = re.compile(r"^说话人\d+$")
NON_PERSON = {"广播", "其他", "路人", "服务员", "环境", "UNKNOWN", "unknown"}


def is_person_name(name: str) -> bool:
    if not name:
        return False
    if GENERIC_RE.match(name) or name in NON_PERSON or name.startswith("广播"):
        return False
    return True


def resolve_mapping(stats: Dict, args, suggestions: Dict[str, dict] | None = None
                    ) -> Dict[str, str]:
    raw_ids = list(stats)
    if args.mapping:
        m = json.loads(Path(args.mapping).read_text(encoding="utf-8-sig"))
        if "mapping" in m:
            m = m["mapping"]
        return {k: m.get(k, f"说话人{i+1}") for i, k in enumerate(raw_ids)}

    suggestions = suggestions or {}
    interactive = args.confirm and sys.stdin.isatty()
    fallback_prefix = "路人" if (getattr(args, "memory", None) and not getattr(args, "no_turn_refine", False)) else None
    if not interactive:
        out = {}
        for i, k in enumerate(raw_ids):
            sug = suggestions.get(k)
            out[k] = sug["name"] if sug and sug.get("accepted") else (fallback_prefix or f"说话人{i+1}")
        return out

    print("\n=== 说话人确认 ===")
    for i, k in enumerate(raw_ids):
        s = stats[k]
        print(f"\n[{k}] {s['duration']:.1f}s / {s['chunks']} 段 / {s['chars']} 字")
        for sample in s["samples"]:
            print(f"    · {sample[:80]}")
        sug = suggestions.get(k)
        if sug:
            flag = "高置信" if sug.get("accepted") else "低置信"
            print(f"    声纹记忆建议: {sug['name']}（{flag}, score={sug['score']:.3f}, "
                  f"margin={sug['margin']:.3f}）")
            default = sug["name"] if sug.get("accepted") else SPEAKER_SUGGESTIONS[i] if i < len(SPEAKER_SUGGESTIONS) else f"说话人{i+1}"
        else:
            default = SPEAKER_SUGGESTIONS[i] if i < len(SPEAKER_SUGGESTIONS) else f"说话人{i+1}"
        name = input(f"    名称 [{default}]: ").strip() or default
        stats[k]["name"] = name
    return {k: stats[k].get("name", f"说话人{i+1}") for i, k in enumerate(raw_ids)}


# ----------------------------------------------------------------------------
# [5] turns
# ----------------------------------------------------------------------------
def _concat_turn_text(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    if a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
        return a + " " + b
    return a + b


def build_turns(chunks: List[Dict], tracks, mapping: Dict[str, str], clean: bool) -> List[Dict]:
    labeled = []
    for c in chunks:
        raw = c.get("raw_speaker") or assign_speaker(c, tracks)
        labeled.append({**c, "raw_speaker": raw, "speaker": mapping.get(raw, raw),
                        "text": clean_v1(c["text"]) if clean else c["text"]})

    turns = []
    for c in labeled:
        if not c["text"]:
            continue
        same_speaker = (
            turns
            and turns[-1]["speaker"] == c["speaker"]
            and (
                turns[-1]["raw_speaker"] == c["raw_speaker"]
                or (turns[-1]["speaker"] not in NON_PERSON and not turns[-1]["speaker"].startswith("广播"))
            )
            and c["start"] - turns[-1]["end"] <= 2.0
        )
        if same_speaker:
            turns[-1]["end"] = max(turns[-1]["end"], c["end"])
            turns[-1]["text"] = _concat_turn_text(turns[-1]["text"], c["text"])
        else:
            turns.append({"speaker": c["speaker"], "raw_speaker": c["raw_speaker"],
                          "start": c["start"], "end": max(c["start"] + 0.05, c["end"]), "text": c["text"]})
    for t in turns:
        t["start"] = round(t["start"], 3)
        t["end"] = round(max(t["start"] + 0.05, t["end"]), 3)
        if clean:
            t["text"] = clean_v1(t["text"])
    return turns


# ----------------------------------------------------------------------------
# [6] output
# ----------------------------------------------------------------------------
def write_outputs(audio_path: Path, out_dir: Path, chunks, texts, backend, tracks,
                  stats, mapping, turns, runtime, args, memory_info: Dict | None = None,
                  filtered_segments: List[Dict] | None = None,
                  postproc_info: Dict | None = None,
                  audio_duration: float | None = None) -> Dict:
    memory_info = memory_info or {}
    filtered_segments = filtered_segments or []
    postproc_info = postproc_info or {}
    noise_gate = getattr(args, "noise_gate", "auto")
    stem = audio_path.stem
    md = out_dir / f"{stem}_dialogue.md"
    js = out_dir / f"{stem}_dialogue.json"
    spk = out_dir / f"{stem}_speakers.json"
    man = out_dir / f"{stem}_manifest.json"

    speakers = {k: {"name": mapping.get(k, k), **{kk: vv for kk, vv in v.items() if kk != "name"}}
                for k, v in stats.items()}
    spk.write_text(json.dumps({"audio": audio_path.name, "speakers": speakers,
                               "mapping": mapping,
                               "memory": memory_info}, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# 对话转录报告: {audio_path.name}\n\n")
        f.write(f"- 流水线: v{PIPELINE_VERSION}\n")
        f.write(f"- ASR: {backend}\n")
        f.write(f"- 防噪声门控: {noise_gate}（保留 {len(chunks)} 段，屏蔽冗余/拟声幻觉 {len(filtered_segments)} 段）\n")
        if postproc_info:
            patches = postproc_info.get("llm_patches") or []
            p_desc = "CT-Transformer(开)" if postproc_info.get("punc") else "标点(关)"
            a_desc = f"ForcedAligner({postproc_info.get('align_elapsed_s', 0)}s)" if postproc_info.get("aligned") else "对齐切分(关)"
            l_desc = f"{postproc_info.get('post_llm')}({len(patches)}处同音补丁)" if postproc_info.get("post_llm") != "off" else "大模型补丁(关)"
            i_desc = f"Safe-ITN({postproc_info.get('itn_chunks', 0)}段规范化)" if postproc_info.get("itn") else "ITN(关)"
            f.write(f"- 文本后处理: {p_desc} + {a_desc} + {l_desc} + {i_desc}（共 {postproc_info.get('elapsed_s', 0)}s）\n")
        f.write(f"- 分段: VAD + merge {args.merge_gap_ms}ms + pad {args.pad_ms}ms\n")
        diarizer_name = getattr(args, "diarizer", DEFAULTS["diarizer"])
        if diarizer_name == "diarizen":
            prec_mode = "BF16" if getattr(args, "diar_bf16", False) else "FP32"
            f.write(f"- 分人: DiariZen-v2 ({prec_mode}, step={getattr(args, 'diar_step', DEFAULTS['diar_step']):.1f}s) + ERes2NetV2/CAM++ + 纯NumPy聚类\n")
        else:
            f.write("- 分人: pyannote community-1（自动人数）\n")
        f.write(f"- 说话人数: {len(stats)}\n")
        f.write(f"- 总字数: {sum(cjk_len(t['text']) for t in turns)}\n")
        f.write(f"- 对话轮次: {len(turns)}\n")
        f.write(f"- 总耗时: {runtime:.1f}s\n\n")
        f.write("## 说话人映射\n\n")
        for k, v in mapping.items():
            sug = (memory_info.get("suggestions") or {}).get(k)
            rms_db = stats.get(k, {}).get("rms_db")
            vol_tag = f"（近/响度 {rms_db:.1f} dBFS）" if rms_db is not None else ""
            extra = f"（声纹记忆 score={sug['score']:.3f}, {'采纳' if sug['accepted'] else '未采纳'}）" if sug else ""
            f.write(f"- `{k}` ➔ **{v}**{vol_tag}{extra}\n")
        f.write("\n---\n\n## 对话记录\n\n")
        for t in turns:
            f.write(f"**[{format_time(t['start'])} - {format_time(t['end'])}] {t['speaker']}**\n")
            f.write(f"> {t['text']}\n\n")
        llm_patches = postproc_info.get("llm_patches") or []
        if llm_patches:
            f.write("\n---\n\n## 上下文同音纠错补丁记录（含核心读音相似度，原文保留于 JSON）\n\n")
            for lp in llm_patches:
                f.write(
                    f"- `[{format_time(lp['start'])} - {format_time(lp['end'])}]` "
                    f"`{lp['old']}` ➔ `{lp['new']}`（核心拼音相似度={lp['core_ph']}）\n"
                )
        if filtered_segments:
            f.write("\n---\n\n## 已屏蔽的空白/拟声冗余切片（已同步存入 JSON，随时可回溯）\n\n")
            for fs in filtered_segments:
                f.write(f"- `[{format_time(fs['start'])} - {format_time(fs['end'])}]` `{fs.get('reason','')}`：{fs.get('text','')}\n")

    result = {
        "audio_file": audio_path.name,
        "pipeline_version": PIPELINE_VERSION,
        "asr_backend": backend,
        "noise_gate": noise_gate,
        "postprocess": postproc_info,
        "kept_chunks": len(chunks),
        "filtered_count": len(filtered_segments),
        "total_chars": sum(cjk_len(t["text"]) for t in turns),
        "total_turns": len(turns),
        "speaker_count": len(stats),
        "speaker_mapping": mapping,
        "dialogue": turns,
        "filtered_segments": filtered_segments,
    }
    js.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audio_file": audio_path.name,
        "duration": round(float(audio_duration), 2) if audio_duration is not None else (round(chunks[-1]["end"], 2) if chunks else 0),
        "git_commit": get_git_commit(),
        "asr_backend": backend,
        "diarizer": getattr(args, "diarizer", DEFAULTS["diarizer"]),
        "noise_gate": noise_gate,
        "filtered_count": len(filtered_segments),
        "firered_llm_model": args.firered_llm_model,
        "diarizen_model": getattr(args, "diarizen_model", DEFAULTS["diarizen_model"]),
        "align_model": getattr(args, "align_model", DEFAULTS["align_model"]),
        "pyannote_config": args.pyannote_config,
        "params": {
            "vad_threshold": args.vad_threshold,
            "merge_gap_ms": args.merge_gap_ms,
            "max_chunk_ms": args.max_chunk_ms,
            "pad_ms": args.pad_ms,
            "diar_step": getattr(args, "diar_step", DEFAULTS["diar_step"]),
            "diar_bf16": bool(getattr(args, "diar_bf16", False)),
            "num_speakers": args.num_speakers,
            "clean": args.clean,
            "noise_gate": noise_gate,
            "punc": bool(getattr(args, "punc", True)),
            "aligned": not bool(getattr(args, "no_align", False)),
            "itn": bool(getattr(args, "itn", True)),
            "post_llm": getattr(args, "post_llm", DEFAULTS["post_llm"]),
        },
        "postprocess": postproc_info,
        "runtime_seconds": round(runtime, 1),
        "speaker_count": len(stats),
        "memory": memory_info,
        "outputs": [md.name, js.name, spk.name, man.name],
    }
    man.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def process_file(audio_path: Path, out_dir: Path, args) -> Dict:
    t0 = time.time()
    timings = {}
    print(f"\n=== {audio_path.name} ===")
    ts = time.time()
    vad_intervals, wav, sr = build_vad_intervals(audio_path, args)
    timings["vad"] = time.time() - ts

    ts = time.time()
    tracks = run_diarization(audio_path, wav, sr, args)
    timings["diarization"] = time.time() - ts

    # Extract ERes2NetV2 cluster embeddings while ERes2NetV2 is still warm in cache, then release VRAM before 8.3B
    ts = time.time()
    memory = load_memory(args)
    embeddings = cluster_embeddings(wav, sr, tracks, args) if memory is not None else {}
    timings["embeddings"] = time.time() - ts
    _release_gpu_cache()

    split_tracks = tracks if getattr(args, "pre_split", False) else []
    chunks = build_speaker_aware_chunks(vad_intervals, split_tracks, wav, sr, args)
    print(f">>> chunks: {len(chunks)} (from {len(vad_intervals)} VAD segments, vad {timings['vad']:.1f}s)")

    ts = time.time()
    texts, backend, meta_list = run_asr_with_meta(chunks, args)
    timings["asr"] = time.time() - ts
    for c, t in zip(chunks, texts):
        c["text"] = t

    chunks, filtered_segments = apply_noise_gate(
        chunks, tracks, meta_list, gate_mode=getattr(args, "noise_gate", "balanced"), backend=backend
    )
    if args.clean:
        for c in chunks:
            c["text"] = clean_v1(c["text"])

    for c in chunks:
        c["raw_speaker"] = assign_speaker(c, tracks)

    ts = time.time()
    postproc_info = run_postprocess(
        chunks,
        punc=bool(getattr(args, "punc", True)),
        itn=False,
        post_llm=getattr(args, "post_llm", DEFAULTS["post_llm"]),
        device=args.device,
        release_gpu_fn=_release_gpu_cache,
    )
    chunks, align_dt = split_chunks_with_forced_aligner(
        chunks=chunks,
        tracks=tracks,
        wav=wav,
        sr=sr,
        args=args,
        assign_speaker_fn=assign_speaker,
        clean_fn=clean_v1 if args.clean else (lambda x: (x or "").strip()),
        itn_fn=apply_safe_itn,
        apply_itn=bool(getattr(args, "itn", True)),
    )
    postproc_info["itn"] = bool(getattr(args, "itn", True))
    postproc_info["aligned"] = not bool(getattr(args, "no_align", False))
    postproc_info["align_elapsed_s"] = round(align_dt, 2)
    postproc_info["elapsed_s"] = round(time.time() - ts, 2)
    timings["postprocess"] = time.time() - ts
    timings["align"] = align_dt
    stats = cluster_stats(chunks, tracks)

    if memory is not None:
        print(f">>> memory: {len(memory.people)} people, {len(embeddings)} cluster embeddings")
    suggestions = identify_clusters(embeddings, memory, args)

    mapping = resolve_mapping(stats, args, suggestions)
    for k, sug in suggestions.items():
        if k in stats:
            stats[k]["memory"] = sug
    turns = build_turns(chunks, tracks, mapping, args.clean)

    turn_refine_info = {"refined": False}
    if memory is not None and not getattr(args, "no_turn_refine", False):
        ts_ref = time.time()
        from diarizen_pipeline import _get_cam_embedder, batched_funasr_embeddings
        eres_m = get_speaker_embedder(args)
        try:
            cam_m = _get_cam_embedder(MODEL_CACHE, args.embed_device)
        except Exception:
            cam_m = None
        mem_dir = Path(args.memory)
        clerk_mat = load_clerk_guard_matrix(mem_dir)
        final_root = (ROOT / "final_output_v2").resolve()
        out_resolved = out_dir.resolve()
        in_final_out = (out_resolved == final_root) or (final_root in out_resolved.parents)
        try:
            rel_key = (out_resolved / f"{audio_path.stem}_dialogue.json").relative_to(final_root).as_posix()
        except ValueError:
            rel_key = f"{audio_path.stem}/{audio_path.stem}_dialogue.json"
        sid = out_resolved.name if out_resolved != final_root else audio_path.stem
        has_wav = (out_resolved / f"{audio_path.stem}.wav").exists() or (
            audio_path.resolve().parent == out_resolved and audio_path.suffix.lower() == ".wav"
        )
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
            session_id=sid,
            stem=audio_path.stem,
            has_wav=has_wav,
            memory_dir=mem_dir,
            update_queues=(in_final_out and not getattr(args, "no_memory_save", False)),
            auto_split=not getattr(args, "no_mixed_split", False),
        )
        mapping = rebuild_speaker_mapping_from_turns(turns, mapping)
        timings["turn_refine"] = time.time() - ts_ref
        print(f">>> turn_refine: {turn_refine_info.get('counts', {})} ({timings['turn_refine']:.1f}s)")

    added = enroll_clusters(embeddings, mapping, stats, memory, args, audio_path) if getattr(args, "auto_enroll", False) else []
    if memory is not None and getattr(args, "auto_enroll", False) and not getattr(args, "no_memory_save", False):
        memory.save()
    memory_info = {
        "enabled": memory is not None,
        "root": str(Path(args.memory)) if getattr(args, "memory", None) else None,
        "threshold": getattr(args, "memory_threshold", DEFAULTS["memory_threshold"]),
        "margin": getattr(args, "memory_margin", DEFAULTS["memory_margin"]),
        "suggestions": suggestions,
        "turn_refine": turn_refine_info,
        "enrolled": added,
        "people": memory.summary() if memory is not None else [],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    runtime = time.time() - t0
    audio_dur = len(wav) / sr if sr > 0 else None
    result = write_outputs(audio_path, out_dir, chunks, texts, backend, tracks,
                           stats, mapping, turns, runtime, args, memory_info,
                           filtered_segments=filtered_segments,
                           postproc_info=postproc_info,
                           audio_duration=audio_dur)
    dbg = {
        "tracks": [[round(a, 3), round(b, 3), s] for a, b, s in tracks],
        "chunks": [{"start": round(c["start"], 3), "end": round(c["end"], 3),
                    "speaker": c.get("raw_speaker") or assign_speaker(c, tracks),
                    "text": c["text"][:40]} for c in chunks],
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "device": args.device,
    }
    (out_dir / f"{audio_path.stem}_tracks.json").write_text(
        json.dumps(dbg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f">>> timings: {dbg['timings']}")
    print(f">>> done: {len(turns)} turns, {len(stats)} speakers, {runtime:.1f}s")
    return result


def main():
    ap = argparse.ArgumentParser(description="Production ASR pipeline v2.4 (Zero-pyannote DiariZen + 8.3B + Batched ForcedAligner)")
    ap.add_argument("--input", required=True, help="audio file or folder")
    ap.add_argument("--output", default=str(ROOT / "final_output_v2"))
    ap.add_argument(
        "--asr",
        choices=["auto", "firered-max", "firered-llm"],
        default="auto",
    )
    ap.add_argument(
        "--diarizer",
        choices=["diarizen", "pyannote"],
        default=DEFAULTS["diarizer"],
        help="diarization backend: diarizen (default, zero-pyannote) or legacy pyannote",
    )
    ap.add_argument("--diar-step", type=float, default=DEFAULTS["diar_step"],
                    help="DiariZen sliding hop seconds (default 3.2s = step 0.2)")
    ap.add_argument("--diar-bf16", action="store_true",
                    help="use BF16 autocast for DiariZen (default FP32 avoids sparse-hour drift)")
    ap.add_argument("--diarizen-model", default=DEFAULTS["diarizen_model"])
    ap.add_argument("--align-model", default=DEFAULTS["align_model"])
    ap.add_argument("--no-align", action="store_true",
                    help="disable Qwen3-ForcedAligner-0.6B word-level turn splitting")
    ap.add_argument("--pre-split", action="store_true",
                    help="legacy pre-ASR speaker split on VAD segments (off by default in v2.4)")
    ap.add_argument(
        "--context-rescore",
        action="store_true",
        help="optional Qwen2-7B-Instruct disable_adapter N-best rescoring (off by default)",
    )
    ap.add_argument(
        "--noise-gate",
        choices=["balanced", "strict", "off"],
        default=DEFAULTS["noise_gate"],
        help="anti-blank/hallucination gate: balanced (default, recommended), strict, or off",
    )
    ap.add_argument("--no-punc", action="store_true", help="disable CT-Transformer punctuation restoration")
    ap.add_argument("--no-itn", action="store_true", help="disable safe Chinese spoken-number ITN")
    ap.add_argument(
        "--post-llm",
        choices=["off", "qwen3-8b-fp8"],
        default=DEFAULTS["post_llm"],
        help="optional post-ASR context homophone patcher (default: off in v2.4)",
    )
    ap.add_argument("--device", default=DEFAULTS["device"], help="default device for all stages")
    ap.add_argument("--vad-device", default=None, help="override device for FSMN-VAD")
    ap.add_argument("--asr-device", default=None, help="override device for ASR model")
    ap.add_argument("--diar-device", default=None, help="override device for diarizer")
    ap.add_argument("--embed-device", default=None, help="override device for speaker embedder")
    ap.add_argument("--vad-threshold", type=float, default=DEFAULTS["vad_threshold"])
    ap.add_argument("--merge-gap-ms", type=int, default=DEFAULTS["merge_gap_ms"])
    ap.add_argument("--max-chunk-ms", type=int, default=DEFAULTS["max_chunk_ms"])
    ap.add_argument("--pad-ms", type=int, default=DEFAULTS["pad_ms"])
    ap.add_argument("--num-speakers", type=int, default=0, help="0 = auto (default)")
    ap.add_argument("--mapping", default=None, help="JSON mapping raw speaker -> name")
    ap.add_argument("--memory", default=DEFAULTS["memory_root"],
                    help="speaker memory root (default: speaker_memory_v2)")
    ap.add_argument("--no-memory", action="store_true", help="disable speaker memory")
    ap.add_argument("--memory-threshold", type=float, default=DEFAULTS["memory_threshold"])
    ap.add_argument("--memory-margin", type=float, default=DEFAULTS["memory_margin"])
    ap.add_argument("--no-memory-save", action="store_true",
                    help="use memory for suggestions without updating 8788 review queues")
    ap.add_argument("--auto-enroll", action="store_true",
                    help="opt-in auto enroll new cluster prototypes (disabled by default to keep core memory clean)")
    ap.add_argument("--no-turn-refine", action="store_true",
                    help="disable per-turn dual-gate/broadcast/anchor refinement")
    ap.add_argument("--no-mixed-split", action="store_true",
                    help="disable automatic sliding-window mixed-turn splitting during live inference")
    ap.add_argument("--no-confirm", action="store_true", help="do not prompt; use resolved names/路人")
    ap.add_argument("--no-clean", action="store_true", help="disable clean_v1")
    ap.add_argument("--firered-llm-model", default=DEFAULTS["firered_llm_model"])
    ap.add_argument("--pyannote-config", default=DEFAULTS["pyannote_config"])
    args = ap.parse_args()
    args.confirm = not args.no_confirm
    args.clean = not args.no_clean
    args.punc = not args.no_punc
    args.itn = not args.no_itn
    if args.no_memory:
        args.memory = None
    args.vad_device = args.vad_device or args.device
    args.asr_device = args.asr_device or args.device
    args.diar_device = args.diar_device or args.device
    args.embed_device = args.embed_device or args.device

    inp = Path(args.input)
    out = Path(args.output)
    if inp.is_file():
        files = [inp]
    elif inp.is_dir():
        files = sorted(inp.glob("*.wav"))
    else:
        raise SystemExit(f"input not found: {inp}")
    if not files:
        raise SystemExit("no wav files found")

    for f in files:
        process_file(f, out, args)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
