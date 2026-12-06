# -*- coding: utf-8 -*-
"""
Zero-pyannote acoustic diarization and post-ASR forced-alignment splitting for pipeline v2.4.

Combines:
1. Standalone pure-PyTorch DiariZen-v2 (pruned WavLM-Large + Conformer, FP32 default, 3.2s hop)
   with safe-bucketed batched dual-embedder clustering (ERes2NetV2 + CAM++, max_len_ratio=1.01)
   and Pure-NumPy timeline reconstruction (no pyannote dependency).
2. Batched in-memory Qwen3-ForcedAligner-0.6B word/character timestamp alignment +
   two-level (character + clause) Viterbi speaker decoding.
"""
from __future__ import annotations

import gc
import math
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
THIRD_PARTY_DIR = ROOT / "third_party"
if str(THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_DIR))

DEFAULT_DIARIZEN_REPO = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"
DEFAULT_CAM_MODEL = "iic/speech_campplus_sv_zh-cn_16k-common"
DEFAULT_FA_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"

_PUNC_CLAUSE_SPLIT_RE = re.compile(r"([，。？！；、,?!;])")
_PUNC_END_RE = re.compile(r"[。？！?!]$")
_PUNC_COMMA_RE = re.compile(r"[，、；,;]$")
_ALNUM_CJK_RE = re.compile(r"[\u4e00-\u9fffa-zA-Z0-9]")


def _load_toml(path: Path) -> dict:
    try:
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f)
    except ImportError:
        import toml
        return toml.load(path.as_posix())


def _resolve_diarizen_snapshot(spec: str = DEFAULT_DIARIZEN_REPO) -> Path:
    """Resolve local HuggingFace cache snapshot for DiariZen-v2, downloading if missing."""
    p = Path(spec)
    if p.exists():
        return p
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{spec.replace('/', '--')}" / "snapshots"
    if hf_hub.exists():
        snaps = sorted(d for d in hf_hub.iterdir() if d.is_dir() and (d / "pytorch_model.bin").exists())
        if snaps:
            return snaps[-1]
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=spec))


def _resolve_modelscope_or_hf_dir(spec: str, fallback_ms_dir_name: str = "", require_file: str = "") -> str:
    """Prefer local ModelScope snapshot on disk to guarantee offline startup.

    If `require_file` is given (e.g. 'config.yaml' for FunASR local dirs), a directory
    without that file is skipped so FunASR can fall back to its registered model key.
    """
    def _ok(cand: Path) -> bool:
        if not cand.exists():
            return False
        if require_file and not (cand / require_file).exists():
            return False
        return True

    p = Path(spec)
    if _ok(p):
        return str(p)
    if fallback_ms_dir_name:
        ms_snap = Path.home() / ".cache" / "modelscope" / "models" / fallback_ms_dir_name / "snapshots" / "master"
        if _ok(ms_snap):
            return str(ms_snap)
    ms_auto = Path.home() / ".cache" / "modelscope" / "models" / spec.replace("/", "--")
    if ms_auto.exists():
        snaps = sorted(d for d in (ms_auto / "snapshots").iterdir() if d.is_dir()) if (ms_auto / "snapshots").exists() else []
        if snaps and _ok(snaps[-1]):
            return str(snaps[-1])
        if _ok(ms_auto):
            return str(ms_auto)
    hf_snaps = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{spec.replace('/', '--')}" / "snapshots"
    if hf_snaps.exists():
        snaps = sorted(d for d in hf_snaps.iterdir() if d.is_dir())
        if snaps and _ok(snaps[-1]):
            return str(snaps[-1])
    return spec


def _build_standalone_diarizen(snap_dir: Path, device: str) -> Tuple[torch.nn.Module, dict]:
    """Instantiate DiariZen-v2 directly from vendored WavLM + Conformer modules."""
    from diarizen_lean.conformer import ConformerEncoder
    from diarizen_lean.wav2vec2.model import wav2vec2_model as wavlm_model
    from diarizen_lean.wavlm_config import get_config

    cfg = _load_toml(snap_dir / "config.toml")
    ma = dict(cfg["model"]["args"])
    ckpt = torch.load(snap_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    class StandaloneDiariZen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wavlm_model = wavlm_model(**get_config(ma["wavlm_src"]))
            self.weight_sum = torch.nn.Linear(ma["wavlm_layer_num"], 1, bias=False)
            self.proj = torch.nn.Linear(ma["wavlm_feat_dim"], ma["attention_in"])
            self.lnorm = torch.nn.LayerNorm(ma["attention_in"])
            self.conformer = ConformerEncoder(
                attention_in=ma["attention_in"],
                ffn_hidden=ma["ffn_hidden"],
                num_head=ma["num_head"],
                num_layer=ma["num_layer"],
                kernel_size=31,
                dropout=ma["dropout"],
                use_posi=ma["use_posi"],
                output_activate_function=ma["output_activate_function"],
            )
            self.classifier = torch.nn.Linear(ma["attention_in"], sd["classifier.weight"].shape[0])

        def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
            reps, _ = self.wavlm_model.extract_features(waveforms)
            x = self.lnorm(self.proj(self.weight_sum(torch.stack(reps, dim=-1)).squeeze(-1)))
            return torch.softmax(self.classifier(self.conformer(x)), dim=-1)

    model = StandaloneDiariZen().to(device).eval()
    model.load_state_dict(sd, strict=True)
    return model, ma


def _powerset_to_multilabel(probs: np.ndarray, max_spk_chunk: int = 4, max_spk_frame: int = 2) -> np.ndarray:
    """Decode DiariZen powerset frame probabilities (B, T, P) directly into multi-label activations (B, T, C)."""
    combos = [()]
    for r in range(1, max_spk_frame + 1):
        combos.extend(combinations(range(max_spk_chunk), r))
    if len(combos) != probs.shape[-1]:
        raise ValueError(f"Powerset dimension mismatch: expected {len(combos)}, got {probs.shape[-1]}")

    cls_idx = np.argmax(probs, axis=-1)
    B, T = cls_idx.shape
    ml = np.zeros((B, T, max_spk_chunk), dtype=np.float32)
    for ci, spk_tuple in enumerate(combos):
        if not spk_tuple:
            continue
        mask = cls_idx == ci
        if np.any(mask):
            for s in spk_tuple:
                ml[:, :, s] += mask
    return ml


def batched_funasr_embeddings(
    auto_model,
    clips: List[np.ndarray],
    batch_size: int = 16,
    max_len_ratio: float = 1.01,
) -> np.ndarray:
    """
    Safe length-bucketed GPU embedding extraction for FunASR ERes2NetV2 / CAM++.
    Strict max_len_ratio=1.01 avoids TSTP zero-padding distortion (mean cosine >= 0.9995 vs bs=1).
    """
    from funasr.models.campplus.utils import extract_feature

    n = len(clips)
    if n == 0:
        return np.zeros((0, 192), dtype=np.float32)

    order = sorted(range(n), key=lambda i: len(clips[i]))
    out = np.zeros((n, 192), dtype=np.float32)
    model = auto_model.model
    device = next(model.parameters()).device
    model.eval()

    i = 0
    while i < n:
        base_len = max(1, len(clips[order[i]]))
        j = i + 1
        while j < n and (j - i) < batch_size and len(clips[order[j]]) <= int(base_len * max_len_ratio) + 16:
            j += 1
        batch_idx = order[i:j]
        tensors = [torch.from_numpy(clips[idx].astype(np.float32)) for idx in batch_idx]
        feats, _, _ = extract_feature(tensors)
        feats = feats.to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            embs = model(feats).detach().cpu().numpy().astype(np.float32)
        embs /= np.maximum(1e-9, np.linalg.norm(embs, axis=1, keepdims=True))
        for k, idx in enumerate(batch_idx):
            out[idx] = embs[k]
        i = j
    return out


def _spectral_cluster_eigen_ratio(
    embs: np.ndarray,
    weights: Optional[np.ndarray] = None,
    min_k: int = 2,
    max_k: int = 5,
    k_keep_frac: float = 0.25,
    power: float = 2.0,
    single_med_thr: float = 0.72,
    eigen_ratio: bool = True,
) -> np.ndarray:
    """Weighted cosine spectral clustering with affinity sharpening and eigen-ratio estimation."""
    from sklearn.cluster import KMeans

    n = len(embs)
    if n <= 2:
        return np.zeros(n, dtype=np.int32)
    max_k = min(max_k, n - 1)
    min_k = min(min_k, max_k)
    if max_k <= 1:
        return np.zeros(n, dtype=np.int32)

    Xn = embs / np.maximum(1e-9, np.linalg.norm(embs, axis=1, keepdims=True))
    raw_cos = Xn @ Xn.T
    S = np.clip(raw_cos, 0.0, 1.0)
    if power != 1.0:
        S = S ** power
    np.fill_diagonal(S, 1.0)

    # Global single-speaker shortcut when all clean embeddings are mutually very close
    if min_k < max_k:
        off_diag = raw_cos[~np.eye(n, dtype=bool)]
        if np.median(off_diag) >= single_med_thr:
            return np.zeros(n, dtype=np.int32)

    k_keep = max(2, int(round(k_keep_frac * n)))
    for i in range(n):
        row = S[i].copy()
        row[i] = 0.0
        idx = min(k_keep, n - 1)
        thr = float(np.partition(row, -idx)[-idx])
        row[row < max(0.15, thr)] = 0.0
        S[i] = row
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 1.0)

    d = np.sum(S, axis=1) + 1e-9
    d_inv_sqrt = 1.0 / np.sqrt(d)
    L_sym = np.eye(n) - (d_inv_sqrt[:, None] * S * d_inv_sqrt[None, :])
    eigvals, eigvecs = np.linalg.eigh(L_sym)

    hi = min(max_k, n - 1)
    lo_gap_idx = max(1, min_k - 1)
    if min_k == max_k:
        best_k = min_k
    elif eigen_ratio:
        ratios = [
            float((eigvals[k + 1] - eigvals[k]) / max(1e-4, eigvals[k] + 0.02))
            for k in range(lo_gap_idx, hi)
        ]
        best_k = int(np.argmax(ratios)) + lo_gap_idx + 1 if ratios else min_k
    else:
        gaps = np.diff(eigvals[: hi + 1])
        best_k = int(np.argmax(gaps[lo_gap_idx:])) + lo_gap_idx + 1
    best_k = max(min_k, min(hi, best_k))

    U = eigvecs[:, :best_k].copy()
    U /= np.maximum(1e-9, np.linalg.norm(U, axis=1, keepdims=True))
    km = KMeans(n_clusters=best_k, n_init=30, random_state=42)
    return km.fit_predict(U, sample_weight=weights).astype(np.int32)


def pure_numpy_reconstruct_and_to_tracks(
    seg_data: np.ndarray,
    cnt_data: np.ndarray,
    hard_clusters: np.ndarray,
    sw_seg: Tuple[float, float, float],
    sw_cnt: Tuple[float, float, float],
) -> List[Tuple[float, float, str]]:
    """
    Pure-NumPy replacement for pyannote.audio's SpeakerDiarization.reconstruct + to_annotation.
    Overlap-adds chunk speaker activations into global frames and picks per-frame Top-cnt speakers.
    """
    num_chunks, num_frames, num_spks = seg_data.shape
    seg_start, seg_dur, seg_step = sw_seg
    cnt_start, _, cnt_step = sw_cnt

    frame_step = seg_dur / num_frames
    total_end = seg_start + (num_chunks - 1) * seg_step + seg_dur
    n_tot_frames = max(1, int(math.ceil((total_end - seg_start) / frame_step)) + 2)

    valid_ids = hard_clusters[hard_clusters >= 0]
    K = int(np.max(valid_ids)) + 1 if len(valid_ids) > 0 else 0
    if K == 0:
        return []

    scores = np.zeros((n_tot_frames, K), dtype=np.float32)
    weights = np.zeros(n_tot_frames, dtype=np.float32)
    f_offsets = np.arange(num_frames, dtype=np.float32) * frame_step

    for ci in range(num_chunks):
        c_t0 = seg_start + ci * seg_step
        f_idx = np.round((c_t0 + f_offsets - seg_start) / frame_step).astype(np.int32)
        valid_f = (f_idx >= 0) & (f_idx < n_tot_frames)
        fi = f_idx[valid_f]
        weights[fi] += 1.0
        # Avoid double-counting when two local speaker slots map to the same global cluster
        chunk_gid_max: Dict[int, np.ndarray] = {}
        for si in range(num_spks):
            gid = int(hard_clusters[ci, si])
            if 0 <= gid < K:
                vals = seg_data[ci, valid_f, si]
                if gid in chunk_gid_max:
                    chunk_gid_max[gid] = np.maximum(chunk_gid_max[gid], vals)
                else:
                    chunk_gid_max[gid] = vals
        for gid, vals in chunk_gid_max.items():
            scores[fi, gid] += vals
    scores /= np.maximum(1.0, weights[:, None])

    cnt_flat = np.asarray(cnt_data).reshape(-1)
    cnt_len = len(cnt_flat)
    frame_times = seg_start + (np.arange(n_tot_frames) + 0.5) * frame_step
    cnt_idx = np.clip(np.round((frame_times - cnt_start - 0.5 * cnt_step) / cnt_step).astype(np.int32), 0, max(0, cnt_len - 1))
    n_active_per_frame = np.clip(cnt_flat[cnt_idx], 0, K).astype(np.int32)

    active_mask = np.zeros((n_tot_frames, K), dtype=bool)
    order = np.argsort(-scores, axis=1, kind="mergesort")
    rows_arange = np.arange(n_tot_frames)
    for k in range(K):
        rank_k = order[:, k]
        pick = (k < n_active_per_frame) & (scores[rows_arange, rank_k] > 0.0)
        active_mask[pick, rank_k[pick]] = True

    raw_tracks: List[Tuple[float, float, str]] = []
    for k in range(K):
        col = active_mask[:, k]
        if not np.any(col):
            continue
        padded = np.concatenate([[False], col, [False]])
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        spk_lbl = f"SPEAKER_{k:02d}"
        for st, en in zip(starts, ends):
            t0 = round(seg_start + float(st) * frame_step, 3)
            t1 = round(seg_start + float(en) * frame_step, 3)
            if t1 - t0 > 0.05:
                raw_tracks.append((t0, t1, spk_lbl))
    return raw_tracks


def _get_cam_embedder(model_cache: dict, device: str):
    from funasr import AutoModel
    spec = _resolve_modelscope_or_hf_dir(
        DEFAULT_CAM_MODEL, "iic--speech_campplus_sv_zh-cn_16k-common", require_file="config.yaml"
    )
    key = ("diar_cam", spec, device)
    if key not in model_cache:
        try:
            model_cache[key] = AutoModel(model=spec, device=device, disable_update=True, disable_pbar=True, disable_log=True)
        except Exception:
            model_cache[key] = AutoModel(model=spec, device="cpu", disable_update=True, disable_pbar=True, disable_log=True)
    return model_cache[key]


def _get_diarizen_model(model_cache: dict, model_spec: str, device: str) -> Tuple[torch.nn.Module, dict]:
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    key = ("diarizen_v2", model_spec, dev)
    if key not in model_cache:
        snap = _resolve_diarizen_snapshot(model_spec)
        model_cache[key] = _build_standalone_diarizen(snap, dev)
    return model_cache[key]


def run_diarizen_diarization(
    wav: np.ndarray,
    sr: int,
    args,
    model_cache: dict,
    get_eres_fn: Callable,
    smooth_fn: Callable[[List[Tuple[float, float, str]]], List[Tuple[float, float, str]]],
) -> List[Tuple[float, float, str]]:
    """
    Run DiariZen-v2 + Dual ERes2NetV2/CAM++ spectral clustering + Pure-NumPy reconstruction.
    Processes long audio in 10-min overlapping blocks and clusters globally so speaker IDs
    never drift across hours while keeping peak VRAM under ~3.4 GB.
    """
    t0 = time.time()
    diar_dev = getattr(args, "diar_device", args.device)
    step_s = float(getattr(args, "diar_step", 3.2))
    use_bf16 = bool(getattr(args, "diar_bf16", False)) and diar_dev.startswith("cuda") and torch.cuda.is_available()
    model_spec = getattr(args, "diarizen_model", DEFAULT_DIARIZEN_REPO)

    dz_m, ma = _get_diarizen_model(model_cache, model_spec, diar_dev)
    dz_dev = next(dz_m.parameters()).device
    eres = get_eres_fn(args)
    cam = _get_cam_embedder(model_cache, getattr(args, "embed_device", diar_dev))

    total_dur = len(wav) / sr
    if total_dur < 0.25:
        return []

    win_block_s, ov_s = 600.0, 30.0
    step_block_s = win_block_s - ov_s
    chunk_s = 16.0
    win_n = int(round(chunk_s * sr))
    hop_n = int(round(step_s * sr))
    bs_dz = 8

    all_X: List[np.ndarray] = []
    all_W: List[float] = []
    win_records: List[dict] = []

    pos = 0.0
    while pos < total_dur - 0.5:
        end = min(total_dur, pos + win_block_s)
        seg_w = wav[int(pos * sr):int(end * sr)]
        if len(seg_w) < sr:
            break
        n_sw = len(seg_w)
        starts = list(range(0, max(1, n_sw - win_n + hop_n), hop_n))
        windows = [
            seg_w[s0:s0 + win_n] if len(seg_w[s0:s0 + win_n]) == win_n else np.pad(seg_w[s0:s0 + win_n], (0, win_n - len(seg_w[s0:s0 + win_n])))
            for s0 in starts
        ]
        w_arr = np.stack(windows, axis=0)

        probs_all = []
        with torch.inference_mode():
            for bi in range(0, len(w_arr), bs_dz):
                bx = torch.from_numpy(w_arr[bi:bi + bs_dz]).to(dz_dev, dtype=torch.float32)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p = dz_m(bx)
                probs_all.append(p.float().cpu().numpy())
        probs = np.concatenate(probs_all, axis=0)
        seg_ml = _powerset_to_multilabel(probs, ma["max_speakers_per_chunk"], ma["max_speakers_per_frame"])
        seg_ml = median_filter(seg_ml, size=(1, 11, 1), mode="reflect")
        nc, nf, ns = seg_ml.shape
        frame_step = chunk_s / nf

        tot_end_w = (nc - 1) * step_s + chunk_s
        n_cnt = max(1, int(math.ceil(tot_end_w / frame_step)) + 2)
        cnt_acc = np.zeros(n_cnt, dtype=np.float32)
        cnt_w = np.zeros(n_cnt, dtype=np.float32)
        foff = np.arange(nf, dtype=np.int32)
        per_chunk_cnt = np.sum(seg_ml, axis=2)
        for ci in range(nc):
            idx0 = int(round((ci * step_s) / frame_step))
            fi = idx0 + foff
            vf = fi < n_cnt
            cnt_acc[fi[vf]] += per_chunk_cnt[ci, vf]
            cnt_w[fi[vf]] += 1.0
        cnt_global = np.round(cnt_acc / np.maximum(1.0, cnt_w)).astype(np.int8)[:, None]

        single = (np.sum(seg_ml, axis=2, keepdims=True) < 2).astype(np.float32)
        clean = seg_ml * single
        num_clean = np.sum(seg_ml * (np.sum(seg_ml, axis=2, keepdims=True) == 1), axis=1)

        clips: List[np.ndarray] = []
        ptrs: List[Tuple[int, int, int]] = []
        for ci in range(nc):
            s0 = ci * hop_n
            cw = seg_w[s0:min(n_sw, s0 + win_n)]
            if len(cw) < 6400:
                continue
            valid_f = max(1, min(nf, int(round((len(cw) / sr) / frame_step))))
            for si in range(ns):
                m = seg_ml[ci, :valid_f, si]
                cm = clean[ci, :valid_f, si]
                fc = float(np.mean(cm > 0.5)) * len(cw) / sr
                fr = float(np.mean(m > 0.5)) * len(cw) / sr
                u = cm if fc >= 0.45 else (m if fr >= 0.45 else None)
                if u is None:
                    continue
                sel = cw[u[np.round(np.linspace(0, len(u) - 1, len(cw))).astype(np.int32)] > 0.5]
                if len(sel) >= 6400:
                    clips.append(sel)
                    ptrs.append((ci, si, valid_f))

        embs = np.full((nc, ns, 384), np.nan, dtype=np.float32)
        if clips:
            e1 = batched_funasr_embeddings(eres, clips, batch_size=16, max_len_ratio=1.01)
            e2 = batched_funasr_embeddings(cam, clips, batch_size=16, max_len_ratio=1.01)
            comb = np.concatenate([e1 * 0.5, e2 * 0.5], axis=-1)
            comb /= np.maximum(1e-9, np.linalg.norm(comb, axis=1, keepdims=True))
            for (ci, si, valid_f), vec in zip(ptrs, comb):
                embs[ci, si] = vec
                # Count clean frames within the unpadded region only
                clean_valid = float(np.sum(clean[ci, :valid_f, si] > 0.5))
                if clean_valid >= 0.15 * valid_f:
                    all_X.append(vec)
                    all_W.append(clean_valid)

        win_records.append({
            "off": pos, "end": end, "seg_ml": seg_ml, "cnt": cnt_global, "embs": embs,
            "step_s": step_s, "frame_step": frame_step,
        })
        if end >= total_dur - 0.1:
            break
        pos += step_block_s

    # Free heavy neural models before downstream 8.3B ASR unless caller keeps them for batch reuse
    if not getattr(args, "keep_diar_models", False):
        for k_drop in [k for k in model_cache if k[0] in ("diarizen_v2", "diar_cam")]:
            model_cache.pop(k_drop, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not win_records:
        return []

    if not all_X:
        # Ultra-short audio (<2.4s solo speech) or single active slot fallback -> assign single SPEAKER_00
        raw_fallback: List[Tuple[float, float, str]] = []
        for wd in win_records:
            seg_ml, cnt_g = wd["seg_ml"], wd["cnt"]
            nc, _, ns = seg_ml.shape
            hard = np.where(np.sum(seg_ml, axis=1) > 0, np.int8(0), np.int8(-2))
            local_tr = pure_numpy_reconstruct_and_to_tracks(
                seg_ml, cnt_g, hard, (0.0, chunk_s, wd["step_s"]), (0.0, wd["frame_step"], wd["frame_step"])
            )
            off, wend = wd["off"], wd["end"]
            mid_lo = 0.0 if off == 0 else off + 15.0
            mid_hi = total_dur if wend >= total_dur - 0.5 else wend - 15.0
            for a, b, s in local_tr:
                ga, gb = max(mid_lo, a + off), min(mid_hi, b + off)
                if gb - ga > 0.05:
                    raw_fallback.append((ga, gb, s))
        return smooth_fn(raw_fallback)

    X_arr = np.stack(all_X, axis=0)
    W_arr = np.asarray(all_W, dtype=np.float64)
    if len(X_arr) > 2400:
        # Subsample uniformly on multi-hour recordings so eigendecomposition stays < 1.5s
        idx_sub = np.linspace(0, len(X_arr) - 1, 2400, dtype=np.int32)
        X_sub, W_sub = X_arr[idx_sub], W_arr[idx_sub]
    else:
        X_sub, W_sub = X_arr, W_arr

    num_spk_override = int(getattr(args, "num_speakers", 0) or 0)
    if num_spk_override > 0:
        min_k = max_k = min(num_spk_override, len(X_sub))
        use_eigen = False
    else:
        min_k, max_k = 2, 5
        use_eigen = True

    t_clust = _spectral_cluster_eigen_ratio(
        X_sub, W_sub, min_k=min_k, max_k=max_k, k_keep_frac=0.25, power=2.0, eigen_ratio=use_eigen
    )
    uniq, counts = np.unique(t_clust, return_counts=True)
    if len(uniq) > 1 and num_spk_override <= 0:
        major = [k for k, ck in zip(uniq, counts) if ck >= max(2, int(0.03 * len(t_clust)))] or [uniq[int(np.argmax(counts))]]
        if len(major) < len(uniq):
            mc = np.vstack([np.average(X_sub[t_clust == k], axis=0, weights=W_sub[t_clust == k]) for k in major])
            mc /= np.maximum(1e-9, np.linalg.norm(mc, axis=1, keepdims=True))
            for ik, k in enumerate(t_clust):
                if k not in major:
                    t_clust[ik] = major[int(np.argmax(X_sub[ik] @ mc.T))]
            _, t_clust = np.unique(t_clust, return_inverse=True)

    K = int(np.max(t_clust)) + 1
    cents = []
    for k in range(K):
        ik = np.where(t_clust == k)[0]
        ek, wk = X_sub[ik], W_sub[ik]
        c0 = np.average(ek, axis=0, weights=wk)
        c0 /= max(1e-9, np.linalg.norm(c0))
        if len(ek) >= 5:
            kn = max(3, int(round(0.80 * len(ek))))
            ti = np.argsort(ek @ c0)[-kn:]
            c0 = np.average(ek[ti], axis=0, weights=wk[ti])
            c0 /= max(1e-9, np.linalg.norm(c0))
        cents.append(c0)
    cents_mat = np.vstack(cents)

    all_tracks: List[Tuple[float, float, str]] = []
    for wd in win_records:
        seg_ml, cnt_g, embs = wd["seg_ml"], wd["cnt"], wd["embs"]
        nc, _, ns = seg_ml.shape
        valid = ~np.any(np.isnan(embs), axis=2)
        flat = embs.reshape(-1, 384)
        vf = ~np.any(np.isnan(flat), axis=1)
        soft = np.full((len(flat), K), -2.0, dtype=np.float32)
        if np.any(vf):
            fe = flat[vf] / np.maximum(1e-9, np.linalg.norm(flat[vf], axis=1, keepdims=True))
            soft[vf] = fe @ cents_mat.T
        hard = np.argmax(soft.reshape(nc, ns, K), axis=2).astype(np.int8)
        hard[~valid] = -2
        hard[np.sum(seg_ml, axis=1) == 0] = -2
        local_tr = pure_numpy_reconstruct_and_to_tracks(
            seg_ml, cnt_g, hard, (0.0, chunk_s, wd["step_s"]), (0.0, wd["frame_step"], wd["frame_step"])
        )
        off, wend = wd["off"], wd["end"]
        mid_lo = 0.0 if off == 0 else off + 15.0
        mid_hi = total_dur if wend >= total_dur - 0.5 else wend - 15.0
        for a, b, s in local_tr:
            ga, gb = max(mid_lo, a + off), min(mid_hi, b + off)
            if gb - ga > 0.05:
                all_tracks.append((round(ga, 3), round(gb, 3), s))

    final_tracks = smooth_fn(all_tracks)
    prec_tag = "BF16" if use_bf16 else "FP32"
    print(f"    diarization (DiariZen {prec_tag} step={step_s:.1f}s + ERes2NetV2/CAM++): "
          f"{len(final_tracks)} tracks, {len({s for _, _, s in final_tracks})} speakers, {time.time() - t0:.1f}s")
    return final_tracks


# ----------------------------------------------------------------------------
# Post-ASR Forced Aligner + Two-Level (Char & Clause) Viterbi Splitter
# ----------------------------------------------------------------------------
def _strip_for_align(text: str) -> Tuple[str, List[int]]:
    plain_chars, orig_indices = [], []
    for idx, ch in enumerate(text or ""):
        if _ALNUM_CJK_RE.match(ch):
            plain_chars.append(ch)
            orig_indices.append(idx)
    return "".join(plain_chars), orig_indices


def _split_clauses_with_punc(text: str) -> List[str]:
    parts = _PUNC_CLAUSE_SPLIT_RE.split(text or "")
    out: List[str] = []
    i = 0
    while i < len(parts):
        seg = parts[i].strip()
        if i + 1 < len(parts) and _PUNC_CLAUSE_SPLIT_RE.match(parts[i + 1]):
            seg += parts[i + 1]
            i += 2
        else:
            i += 1
        if seg and _ALNUM_CJK_RE.search(seg):
            out.append(seg)
    return out


def _map_tokens_to_clauses(clauses: List[str], toks: List[dict], seg_start: float, seg_end: float) -> list:
    flat_chars: List[Tuple[str, float, float]] = []
    for tok in toks or []:
        w = tok["w"]
        t0, t1 = float(tok["t0"]), float(tok["t1"])
        alnum = [c for c in w if _ALNUM_CJK_RE.match(c)]
        if not alnum:
            continue
        dt = max(0.04, t1 - t0) / len(alnum)
        for j, ch in enumerate(alnum):
            flat_chars.append((ch, t0 + j * dt, t0 + (j + 1) * dt))

    total_chars = sum(len(_strip_for_align(c)[0]) for c in clauses)
    if not flat_chars or total_chars == 0:
        tot_w = max(1, total_chars)
        cur = seg_start
        res = []
        for cl in clauses:
            nc = max(1, len(_strip_for_align(cl)[0]))
            dur = (seg_end - seg_start) * (nc / tot_w)
            res.append((cl, cur, cur + dur, []))
            cur += dur
        return res

    mapped = []
    pos = 0
    n_tok = len(flat_chars)
    for cl in clauses:
        plain, _ = _strip_for_align(cl)
        nc = len(plain)
        if nc == 0:
            continue
        take = min(nc, max(0, n_tok - pos))
        sub = flat_chars[pos:pos + take]
        pos += take
        if sub:
            mapped.append((cl, sub[0][1], sub[-1][2], [(c, a, b, 1.0) for c, a, b in sub]))
        else:
            t_last = flat_chars[-1][2] if flat_chars else seg_end
            mapped.append((cl, t_last, max(t_last + 0.08, seg_end), []))
    return mapped


def _frame_speaker_scores(t0: float, t1: float, tracks: List[Tuple[float, float, str]]) -> Dict[str, float]:
    out: Dict[str, float] = defaultdict(float)
    for a, b, s in tracks:
        o = min(t1, float(b)) - max(t0, float(a))
        if o > 0:
            out[s] += o
    return out


def _viterbi_split_clause(
    cl: str,
    mchars: list,
    tracks: List[Tuple[float, float, str]],
    cand_min_sec: float = 0.38,
    sw_pause: float = 0.16,
    sw_cont: float = 0.50,
    min_split_chars: int = 2,
    fallback_bounds: Tuple[float, float] = (0.0, 0.0),
) -> List[Tuple[str, float, float]]:
    """Split a long unpunctuated clause across characters when >=2 speakers clearly share it."""
    if len(mchars) < 5 or not tracks:
        ca, cb = (mchars[0][1], mchars[-1][2]) if mchars else fallback_bounds
        return [(cl, ca, cb)]

    t0_all, t1_all = mchars[0][1], mchars[-1][2]
    sc_all = _frame_speaker_scores(t0_all, t1_all, tracks)
    cands = [s for s, d in sorted(sc_all.items(), key=lambda x: x[1], reverse=True) if d >= cand_min_sec]
    if len(cands) < 2:
        return [(cl, t0_all, t1_all)]

    n = len(mchars)
    K = len(cands)
    dp = np.full((n, K), -1e9, dtype=np.float64)
    bp = np.zeros((n, K), dtype=np.int32)
    _, ca0, cb0, _ = mchars[0]
    em0 = _frame_speaker_scores(ca0, cb0, tracks)
    for k, spk in enumerate(cands):
        dp[0, k] = em0.get(spk, 0.0)

    for i in range(1, n):
        _, ca, cb, _ = mchars[i]
        gap = ca - mchars[i - 1][2]
        sw_cost = sw_pause if gap >= 0.22 else sw_cont
        em = _frame_speaker_scores(ca, cb, tracks)
        for k, spk in enumerate(cands):
            ev = em.get(spk, 0.0)
            for pk in range(K):
                val = dp[i - 1, pk] + ev - (sw_cost if pk != k else 0.0)
                if val > dp[i, k]:
                    dp[i, k] = val
                    bp[i, k] = pk

    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        path[i] = int(bp[i + 1, path[i + 1]])

    alnum_pos = [idx for idx, ch in enumerate(cl) if _ALNUM_CJK_RE.match(ch)]
    if len(alnum_pos) != n:
        return [(cl, t0_all, t1_all)]

    char_spks: List[str] = [""] * len(cl)
    for ci, pos in enumerate(alnum_pos):
        char_spks[pos] = cands[path[ci]]
    for i in range(len(char_spks)):
        if not char_spks[i]:
            char_spks[i] = char_spks[i - 1] if i > 0 else cands[path[0]]

    runs = []
    cur_txt, cur_spk, first_mc, seen = [], char_spks[0], 0, 0
    for idx, ch in enumerate(cl):
        spk = char_spks[idx]
        if spk != cur_spk and cur_txt:
            sub = "".join(cur_txt).strip()
            a = mchars[first_mc][1]
            b = mchars[max(first_mc, seen - 1)][2]
            if sub:
                runs.append([sub, round(a, 3), round(b, 3), cur_spk])
            cur_txt = [ch]
            cur_spk = spk
            first_mc = min(n - 1, seen)
        else:
            cur_txt.append(ch)
        if _ALNUM_CJK_RE.match(ch):
            seen += 1
    if cur_txt:
        sub = "".join(cur_txt).strip()
        a = mchars[min(first_mc, n - 1)][1]
        b = mchars[-1][2]
        if sub:
            runs.append([sub, round(a, 3), round(b, 3), cur_spk])

    changed = True
    while changed and len(runs) >= 2:
        changed = False
        new_runs = []
        i = 0
        while i < len(runs):
            txt, a, b, spk = runs[i]
            nc = len(re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]", "", txt))
            if nc < min_split_chars:
                if new_runs:
                    new_runs[-1][0] += txt
                    new_runs[-1][2] = max(new_runs[-1][2], b)
                    changed = True
                elif i + 1 < len(runs):
                    runs[i + 1][0] = txt + runs[i + 1][0]
                    runs[i + 1][1] = min(a, runs[i + 1][1])
                    changed = True
                else:
                    new_runs.append([txt, a, b, spk])
            elif new_runs and new_runs[-1][3] == spk:
                new_runs[-1][0] += txt
                new_runs[-1][2] = max(new_runs[-1][2], b)
                changed = True
            else:
                new_runs.append([txt, a, b, spk])
            i += 1
        runs = new_runs

    return [(txt, a, max(a + 0.05, b)) for txt, a, b, _ in runs]


def get_forced_aligner(args, model_cache: dict | None = None):
    """Load Qwen3-ForcedAligner-0.6B (optionally cached across files in a stage batch)."""
    fa_spec = _resolve_modelscope_or_hf_dir(getattr(args, "align_model", DEFAULT_FA_REPO), "Qwen--Qwen3-ForcedAligner-0.6B")
    fa_device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    fa_dtype = torch.bfloat16 if fa_device.startswith("cuda") else torch.float32
    key = ("qwen3_forced_aligner", fa_spec, fa_device)
    if model_cache is not None and key in model_cache:
        return model_cache[key]
    from qwen_asr import Qwen3ForcedAligner
    model = Qwen3ForcedAligner.from_pretrained(fa_spec, dtype=fa_dtype, device_map=fa_device)
    if model_cache is not None:
        model_cache[key] = model
    return model


def split_chunks_with_forced_aligner(
    chunks: List[Dict],
    tracks: List[Tuple[float, float, str]],
    wav: np.ndarray,
    sr: int,
    args,
    assign_speaker_fn: Callable[[Dict, List[Tuple[float, float, str]]], str],
    clean_fn: Callable[[str], str],
    itn_fn: Optional[Callable[[str], str]] = None,
    apply_itn: bool = False,
    fa_model=None,
) -> Tuple[List[Dict], float]:
    """
    Align punctuated ASR chunks with batched in-memory Qwen3-ForcedAligner-0.6B (bs=8)
    and decode sub-turn speaker labels with Character-level + Clause-level Viterbi.
    Falls back cleanly if no ForcedAligner model or CUDA/CPU aligner is disabled.
    """
    if not chunks or not tracks or getattr(args, "no_align", False):
        out = []
        for c in chunks:
            txt = itn_fn(c["text"]) if (apply_itn and itn_fn is not None) else c["text"]
            if txt:
                out.append({**c, "text": txt, "raw_speaker": assign_speaker_fn(c, tracks)})
        return out, 0.0

    t0 = time.time()
    owns_model = fa_model is None
    if owns_model:
        try:
            fa_model = get_forced_aligner(args, model_cache=None)
        except Exception as exc:
            print(f"    [ForcedAligner] unavailable ({exc}); skipping word-level split")
            out = []
            for c in chunks:
                txt = itn_fn(c["text"]) if (apply_itn and itn_fn is not None) else c["text"]
                if txt:
                    out.append({**c, "text": txt, "raw_speaker": assign_speaker_fn(c, tracks)})
            return out, 0.0

    pad_s = getattr(args, "pad_ms", 250) / 1000.0
    total_dur = len(wav) / sr
    tasks = []
    for idx, c in enumerate(chunks):
        plain, _ = _strip_for_align(clean_fn(c.get("text") or ""))
        if len(plain) < 2:
            continue
        aa = max(0.0, float(c["start"]) - pad_s)
        ab = min(total_dur, float(c["end"]) + pad_s)
        seg = wav[int(aa * sr):int(ab * sr)]
        if len(seg) >= int(0.15 * sr):
            tasks.append((idx, seg, plain, aa))

    def _extract_toks(r, aa: float) -> List[dict]:
        items_r = getattr(r, "items", r)
        toks = []
        for a_it in items_r:
            txt = getattr(a_it, "text", getattr(a_it, "word", ""))
            if txt:
                st = float(getattr(a_it, "start_time", 0.0)) + aa
                ed = float(getattr(a_it, "end_time", st)) + aa
                toks.append({"w": txt, "t0": round(st, 3), "t1": round(max(st + 0.04, ed), 3)})
        return toks

    fa_items: List[List[dict]] = [[] for _ in chunks]
    try:
        sorted_tasks = sorted(tasks, key=lambda x: len(x[1]))
        bs = 8
        for i in range(0, len(sorted_tasks), bs):
            sub = sorted_tasks[i:i + bs]
            audios = [(t[1], sr) for t in sub]
            texts = [t[2] for t in sub]
            try:
                res_list = fa_model.align(audio=audios, text=texts, language="Chinese")
                for (idx, _, _, aa), r in zip(sub, res_list):
                    fa_items[idx] = _extract_toks(r, aa)
            except Exception as batch_exc:
                print(f"    [ForcedAligner] batch failed ({batch_exc}); retrying items individually")
                for idx, seg, plain, aa in sub:
                    try:
                        r_one = fa_model.align(audio=[(seg, sr)], text=[plain], language="Chinese")[0]
                        fa_items[idx] = _extract_toks(r_one, aa)
                    except Exception:
                        fa_items[idx] = []
    finally:
        if owns_model:
            del fa_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    valid_spks = sorted({s for _, _, s in tracks})
    K = len(valid_spks)
    spk_idx = {s: i for i, s in enumerate(valid_spks)}
    punc_pen, comma_pen, mid_pen = 0.01, 0.06, 0.30

    subturns: List[Dict] = []
    for ci, c in enumerate(chunks):
        punc_txt = clean_fn(c.get("text") or "")
        if not punc_txt:
            continue
        default_spk = assign_speaker_fn(c, tracks)
        clauses = _split_clauses_with_punc(punc_txt)
        if not clauses:
            txt_out = itn_fn(punc_txt) if (apply_itn and itn_fn is not None) else punc_txt
            if txt_out:
                subturns.append({**c, "text": txt_out, "raw_speaker": default_spk})
            continue

        mapped = _map_tokens_to_clauses(clauses, fa_items[ci], float(c["start"]), float(c["end"]))
        units: List[Tuple[str, float, float]] = []
        for cl, ca, cb, mchars in mapped:
            for sub, sa, sb in _viterbi_split_clause(cl, mchars, tracks, fallback_bounds=(ca, cb)):
                units.append((sub, sa, max(sa + 0.05, sb)))

        if not units:
            continue

        m = len(units)
        emissions = np.zeros((m, K), dtype=np.float64)
        for ui, (_, sa, sb) in enumerate(units):
            dur = max(0.05, sb - sa)
            ov = _frame_speaker_scores(sa, sb, tracks)
            if not ov:
                emissions[ui, spk_idx[default_spk]] = 0.1 * dur
            else:
                for s, d in ov.items():
                    if s in spk_idx:
                        emissions[ui, spk_idx[s]] = d

        dp = np.zeros((m, K), dtype=np.float64)
        bp = np.zeros((m, K), dtype=np.int32)
        dp[0] = emissions[0]
        for ui in range(1, m):
            prev_txt = units[ui - 1][0]
            gap = units[ui][1] - units[ui - 1][2]
            sw = (
                punc_pen if (_PUNC_END_RE.search(prev_txt) or gap >= 0.28)
                else (comma_pen if (_PUNC_COMMA_RE.search(prev_txt) or gap >= 0.12) else mid_pen)
            )
            for k in range(K):
                sc = dp[ui - 1] - sw
                sc[k] = dp[ui - 1, k]
                bp_k = int(np.argmax(sc))
                dp[ui, k] = sc[bp_k] + emissions[ui, k]
                bp[ui, k] = bp_k

        path = [0] * m
        path[-1] = int(np.argmax(dp[-1]))
        for ui in range(m - 2, -1, -1):
            path[ui] = int(bp[ui + 1, path[ui + 1]])

        for ui, (sub, sa, sb) in enumerate(units):
            final_sub = itn_fn(sub) if (apply_itn and itn_fn is not None) else sub
            final_sub = clean_fn(final_sub)
            if not final_sub:
                continue
            s_idx = max(0, int(round(sa * sr)))
            e_idx = min(len(wav), int(round(sb * sr)))
            sub_audio = wav[s_idx:e_idx] if e_idx > s_idx else c.get("audio")
            subturns.append({
                "start": round(sa, 3),
                "end": round(sb, 3),
                "text": final_sub,
                "raw_speaker": valid_spks[path[ui]],
                "audio": sub_audio,
                "asr_meta": c.get("asr_meta", {}),
            })

    dt = time.time() - t0
    print(f"    [ForcedAligner + CharVit] {len(chunks)} chunks -> {len(subturns)} sub-turns in {dt:.1f}s")
    return subturns, dt
