#!/usr/bin/env python3
"""Shared turn-level speaker matching, 5-type broadcast classification, mixed-turn
splitting, clerk-guard verification, and incremental web-queue synchronization.

Used identically by both offline full-archive recleaning (`speaker_reclean.py`)
and live transcription (`run_transcription_v2.py`) so new audio automatically
gets the exact calibrated precision and enrolled speaker names without polluting
the clean core voiceprint memory.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from speaker_memory import SpeakerMemory, _norm
from speaker_review import _IO_LOCK, _atomic_write_text

MAX_DISCRETE_POOL = 4000


@contextmanager
def _memory_file_lock(memory_dir: Path):
    """Thread + cross-process lock protecting speaker_memory_v2 JSON/NPZ writes."""
    memory_dir.mkdir(parents=True, exist_ok=True)
    lock_path = memory_dir / ".memory.lock"
    with _IO_LOCK:
        fh = open(lock_path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            fh.close()


def _safe_under_root(root: Path, rel_or_name: str) -> Optional[Path]:
    """Resolve `root / rel_or_name` and verify it stays strictly within `root`."""
    try:
        base = root.resolve()
        cand = (base / rel_or_name).resolve()
        cand.relative_to(base)
        return cand
    except Exception:
        return None

BROADCAST_CATEGORIES = (
    "广播-地铁",
    "广播-餐厅叫号",
    "广播-导航/车机",
    "广播-媒体/电台",
    "广播-商场/其他",
)

_RE_SUBWAY = re.compile(
    r"(?:列车即将|这个车即将|即将到达|即将进站)"
    r"|以.{1,15}站为终点"
    r"|去往.{1,12}(?:方向|国家体育场|鸟巢|国家网球中心|国家园)"
    r"|换乘(?:地铁)?[一二三四五六七八九十\d]+号线"
    r"|请勿在车厢内|乘车安全|文明乘车|使用电子设备|请勿外放声音|需要帮助的乘客|爱心礼让请把座位让给|搭乘垂直电梯|手推车的乘客"
    r"|[\u4e00-\u9fa5]{2,8}站.{0,12}station\b"
    r"|(?:下一站.{0,20}(?:站|换乘|去往|next\s*station|乘客))"
    r"|(?:we.{0,12}(?:now\s*)?arriving\s*(?:at|in)|next\s*station)",
    re.I,
)
_RE_RESTAURANT = re.compile(
    r"(?:门迎|门面|门宁|门员|门营|门厅)(?:服务台|总台|后台|餐台|柜台|平台).{0,8}准备(?:就餐|进餐|就绪)"
    r"|(?:小桌|中桌|大桌|专桌).{0,12}(?:号|套).{0,14}(?:顾客|服务台|准备(?:就餐|进餐|就绪)|号至|号。?$)"
    r"|尊贵的.{0,8}顾客.{0,12}(?:餐台|服务台|准备)"
    r"|\d+号.{0,12}顾客到.{0,10}(?:服务台|门迎)"
    r"|^准备(?:就餐|进餐)[。！]?$",
    re.I,
)
_RE_NAVI = re.compile(
    r"(?:请)?起步直行|靠右直行|沿辅路行驶|右侧[一二三四\d]*车道|最右侧车道|向右车道方向直行"
    r"|(?:随后|前方)\s*\d+\s*米.{0,8}(?:右转|左转|掉头|直行)"
    r"|(?:右转|左转)随后.{0,8}\d+米"
    r"|过当前红绿灯|红绿灯.{0,6}(?:随后|掉头|直行|\d+米)|事故易发.{0,8}请注意观察"
    r"|到达目的地附近导航结束|到达终点.{0,6}检查|请注意观察对向直行车辆|注意避让直行车辆",
    re.I,
)
_RE_MEDIA = re.compile(
    r"正在收听|中国之声|经济之声|电台节目|节目预告|歌声中吸取力量|精神内核|诠释了中国人自强不息",
    re.I,
)
_RE_MALL = re.compile(
    r"欢迎光临.{0,8}(?:本店|商场|购物中心)|商场营业时间|请保管好您的随身物品|尊敬的顾客.{0,15}温馨提示",
    re.I,
)
_RE_PA_CONT = re.compile(
    r"准备(?:就餐|进餐|就绪)|服务台|的乘客|号线|感谢您的支持|为您服务|请勿外放|乘车安全|arriving|next\s*station|\bstation\b",
    re.I,
)


def norm_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize embedding vectors along the last axis."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-9)


def classify_broadcast(text: str, current_label: str = "") -> Optional[str]:
    """Classify public-address / navigation / media speech into 5 structured categories."""
    t = (text or "").strip()
    if not t:
        return None
    if _RE_SUBWAY.search(t):
        return "广播-地铁"
    if _RE_RESTAURANT.search(t):
        return "广播-餐厅叫号"
    if _RE_NAVI.search(t):
        return "广播-导航/车机"
    if _RE_MEDIA.search(t):
        return "广播-媒体/电台"
    if _RE_MALL.search(t):
        return "广播-商场/其他"
    if current_label == "广播" or current_label == "广播-其他":
        return "广播-商场/其他"
    if current_label in BROADCAST_CATEGORIES:
        return current_label
    return None


def safe_turn_bounds(turns: List[dict], idx: int) -> Tuple[float, float]:
    """Return sane positive [start, end] seconds even when raw metadata has clamped end."""
    a = float(turns[idx].get("start", 0.0))
    b = float(turns[idx].get("end", 0.0))
    if b <= a:
        nxt = float(turns[idx + 1].get("start", a + 2.0)) if idx + 1 < len(turns) else a + 2.0
        b = min(max(a + 1.5, a + 0.5), max(a + 2.0, nxt))
    return a, b


def load_clerk_guard_matrix(memory_dir: Path) -> Optional[np.ndarray]:
    """Load confirmed 路人/store-clerk ERes2NetV2 vectors from discrete_pool (or pre-exported clerk_guard.npz)."""
    idx_path = memory_dir / "discrete_index.json"
    vec_path = memory_dir / "discrete_pool.npz"
    if idx_path.exists() and vec_path.exists():
        try:
            items = json.loads(idx_path.read_text(encoding="utf-8"))
            with np.load(str(vec_path)) as z:
                e1 = z["e1"].astype(np.float32) if "e1" in z else np.zeros((0, 192), dtype=np.float32)
            if len(items) == len(e1) and len(items) > 0:
                vecs = [
                    e1[i] for i, it in enumerate(items)
                    if it.get("manual_override") and float(it.get("duration", 0.0)) >= 1.5
                ]
                if vecs:
                    return norm_rows(np.stack(vecs))
        except Exception:
            pass
    guard_path = memory_dir / "clerk_guard.npz"
    if guard_path.exists():
        try:
            with np.load(str(guard_path)) as z:
                mat = z["mat"].astype(np.float32) if "mat" in z else np.zeros((0, 192), dtype=np.float32)
            if len(mat) > 0:
                return norm_rows(mat)
        except Exception:
            pass
    return None


def _split_text_across_segments(txt: str, segs: List[Tuple[float, float, str]], t0: float, t1: float) -> Optional[List[str]]:
    """Split utterance text ONLY along complete sentence boundaries (never cutting mid-word)."""
    clauses = [c.strip() for c in re.split(r"(?<=[。！？?!])", txt) if c.strip()]
    if len(clauses) < len(segs):
        return None
    total_dur = max(t1 - t0, 1e-6)
    fracts = [(b - t0) / total_dur for _, b, _ in segs[:-1]]
    total_chars = max(sum(len(c) for c in clauses), 1)
    out = []
    ci = 0
    cum = 0
    for s_idx, f in enumerate(fracts):
        target = int(round(f * total_chars))
        buf = []
        while ci < len(clauses) - (len(segs) - s_idx - 1):
            buf.append(clauses[ci])
            cum += len(clauses[ci])
            ci += 1
            if cum >= target:
                break
        if not buf:
            return None
        out.append("".join(buf))
    rest = "".join(clauses[ci:])
    if not rest:
        return None
    out.append(rest)
    return out


def split_mixed_turns_in_memory(
    mem: SpeakerMemory,
    turns: List[dict],
    wav_16k: np.ndarray,
    sr: int,
    eres_model,
    cam_model,
    candidate_indices: List[Tuple[int, float, float]],
    batched_embed_fn,
) -> Dict[int, List[dict]]:
    """Split long multi-speaker turns using sliding 1.4s dual-model voiceprint windows."""
    if not candidate_indices or eres_model is None or cam_model is None or len(wav_16k) == 0:
        return {}

    win_clips = []
    win_refs = []  # (idx, w0, w1)
    for idx, a, b in candidate_indices:
        cur = a
        while cur + 1.1 <= b + 1e-6:
            w1 = min(b, cur + 1.4)
            i0 = max(0, int(round(cur * sr)))
            i1 = min(len(wav_16k), int(round(w1 * sr)))
            if i1 - i0 >= int(0.8 * sr):
                win_clips.append(wav_16k[i0:i1])
                win_refs.append((idx, cur, w1))
            cur += 0.6

    if not win_clips:
        return {}

    w_e1 = norm_rows(batched_embed_fn(eres_model, win_clips, batch_size=32))
    w_e2 = norm_rows(batched_embed_fn(cam_model, win_clips, batch_size=32))

    win_by_turn: Dict[int, List[Tuple[float, float, Optional[str]]]] = {}
    for k, (idx, w0, w1) in enumerate(win_refs):
        raw, _ = mem.score_with_mode(w_e1[k], cam_vector=w_e2[k], use_asnorm=False)
        rs = sorted(raw.items(), key=lambda x: -x[1])
        lbl = rs[0][0] if (rs and rs[0][1] >= 0.55 and (len(rs) < 2 or rs[0][1] - rs[1][1] >= 0.04)) else None
        win_by_turn.setdefault(idx, []).append((w0, w1, lbl))

    proposed_clips = []
    proposed_meta = []  # (idx, turn_a, turn_b, cleaned_segs)
    proposed_slice_refs = []
    for idx, wlist in win_by_turn.items():
        if len(wlist) < 3:
            continue
        labels = [x[2] for x in wlist]
        for i in range(1, len(labels) - 1):
            if labels[i] is None and labels[i - 1] is not None and labels[i - 1] == labels[i + 1]:
                labels[i] = labels[i - 1]
        for i in range(1, len(labels) - 1):
            if labels[i] != labels[i - 1] and labels[i - 1] is not None and labels[i - 1] == labels[i + 1]:
                labels[i] = labels[i - 1]

        segs: List[List] = []
        turn_a, turn_b = wlist[0][0], wlist[-1][1]
        for wi, (w0, w1, _) in enumerate(wlist):
            lb = labels[wi] or "路人"
            mid = 0.5 * (w0 + w1)
            if not segs:
                segs.append([turn_a, mid, lb])
            elif segs[-1][2] == lb:
                segs[-1][1] = mid
            else:
                segs[-1][1] = w0
                segs.append([w0, mid, lb])
        segs[-1][1] = turn_b

        cleaned = []
        for s in segs:
            if cleaned and (s[1] - s[0]) < 1.1:
                cleaned[-1][1] = s[1]
            else:
                cleaned.append(s)
        no_gap = []
        for si, s in enumerate(cleaned):
            if s[2] not in mem.people and no_gap and si + 1 < len(cleaned) and cleaned[si + 1][2] in mem.people:
                mid = 0.5 * (s[0] + s[1])
                no_gap[-1][1] = mid
                cleaned[si + 1][0] = mid
            elif not no_gap and s[2] not in mem.people and si + 1 < len(cleaned) and cleaned[si + 1][2] in mem.people:
                cleaned[si + 1][0] = s[0]
            elif no_gap and s[2] not in mem.people and si == len(cleaned) - 1:
                no_gap[-1][1] = s[1]
            else:
                if no_gap and no_gap[-1][2] == s[2]:
                    no_gap[-1][1] = s[1]
                else:
                    no_gap.append(s)
        cleaned = no_gap

        distinct_named = {s[2] for s in cleaned if s[2] in mem.people}
        if len(cleaned) >= 2 and len(distinct_named) >= 2:
            meta_idx = len(proposed_meta)
            proposed_meta.append((idx, turn_a, turn_b, [(s[0], s[1], s[2]) for s in cleaned]))
            for ci, (sa, sb, _) in enumerate(cleaned):
                i0 = max(0, int(round(sa * sr)))
                i1 = min(len(wav_16k), max(i0 + int(0.8 * sr), int(round(sb * sr))))
                proposed_clips.append(wav_16k[i0:i1])
                proposed_slice_refs.append((meta_idx, ci))

    if not proposed_clips:
        return {}

    p_e1 = norm_rows(batched_embed_fn(eres_model, proposed_clips, batch_size=32))
    p_e2 = norm_rows(batched_embed_fn(cam_model, proposed_clips, batch_size=32))
    seg_preds: Dict[Tuple[int, int], str] = {}
    for k, (m_idx, s_idx) in enumerate(proposed_slice_refs):
        best_p, _, _ = mem.identify_strict(p_e1[k], cam_vector=p_e2[k])
        seg_preds[(m_idx, s_idx)] = best_p or "路人"

    replacements: Dict[int, List[dict]] = {}
    for m_idx, (idx, turn_a, turn_b, segs) in enumerate(proposed_meta):
        orig = turns[idx]
        ver_segs = [(sa, sb, seg_preds[(m_idx, si)]) for si, (sa, sb, _) in enumerate(segs)]
        merged: List[Tuple[float, float, str]] = []
        for sa, sb, sp in ver_segs:
            if merged and merged[-1][2] == sp:
                merged[-1] = (merged[-1][0], sb, sp)
            else:
                merged.append((sa, sb, sp))
        named_set = {s[2] for s in merged if s[2] in mem.people}
        if len(merged) >= 2 and named_set and len({s[2] for s in merged}) >= 2:
            texts = _split_text_across_segments(orig.get("text", ""), merged, turn_a, turn_b)
            if not texts:
                continue
            sub_turns = []
            for (sa, sb, sp), sub_txt in zip(merged, texts):
                nt = dict(orig)
                nt["start"] = round(float(sa), 2)
                nt["end"] = round(float(sb), 2)
                nt["speaker"] = sp
                nt["text"] = sub_txt
                nt.pop("manual_override", None)
                sub_turns.append(nt)
            replacements[idx] = sub_turns
    return replacements


def match_dialogue_turns(
    turns: List[dict],
    mem: SpeakerMemory,
    e1_by_idx: Dict[int, np.ndarray],
    e2_by_idx: Dict[int, Optional[np.ndarray]],
    dur_by_idx: Optional[Dict[int, float]] = None,
    clerk_mat: Optional[np.ndarray] = None,
    split_replacements: Optional[Dict[int, List[dict]]] = None,
) -> Tuple[List[dict], Dict[int, dict], dict]:
    """Run unified 4-stage turn identification (Broadcast -> Strict Dual-Gate ->
    Same-Track/Same-File Anchor Rescue -> Fragment Continuation / 路人 fallback).

    Returns `(new_turns, meta_by_new_idx, stats)` without mutating input `turns`.
    """
    split_replacements = split_replacements or {}
    dur_by_idx = dur_by_idx or {}
    orig_tracks = [t.get("raw_speaker") or t.get("speaker", "") for t in turns]
    preds: List[Optional[str]] = [None] * len(turns)
    file_anchors: Dict[str, List[np.ndarray]] = defaultdict(list)
    file_luren_e1: List[np.ndarray] = []

    kept_manual = 0
    upgraded_pa = 0
    same_track_rescued = 0
    anchor_rescued = 0
    short_emb_rescued = 0

    # Pass 1: Legacy cleanup, 5-type broadcasts, manual overrides, and strict dual-gate matching
    for i, t in enumerate(turns):
        old = t.get("speaker", "")
        txt = t.get("text", "")
        mo = bool(t.get("manual_override", False))
        dur_i = float(dur_by_idx.get(i, float(t.get("end", 0.0)) - float(t.get("start", 0.0))))
        v1 = e1_by_idx.get(i)
        v2 = e2_by_idx.get(i)

        if mo and old in ("说话人_待定", "我/同伴(交叠)"):
            mo = False

        pa = classify_broadcast(txt, old)
        if pa:
            preds[i] = pa
            if mo and not old.startswith("广播-"):
                upgraded_pa += 1
            continue
        if old.startswith("广播-"):
            preds[i] = old
            continue
        if mo:
            preds[i] = old
            kept_manual += 1
            if v1 is not None and dur_i >= 1.5:
                if old in mem.people:
                    file_anchors[old].append(v1)
                elif old == "路人":
                    file_luren_e1.append(v1)
            continue

        if i in split_replacements:
            preds[i] = "__SPLIT__"
            continue

        if v1 is None or dur_i < 0.8:
            preds[i] = "__SHORT__"
            continue

        matched, top_r, _ = mem.identify_strict(v1, cam_vector=v2)
        if matched and clerk_mat is not None and len(clerk_mat) > 0:
            if float(np.max(clerk_mat @ v1)) > top_r + 0.05:
                matched = None
        if matched and dur_i >= 1.5:
            file_anchors[matched].append(v1)
        preds[i] = matched or "__UNK__"

    # Pass 1.5: High-purity same-track and same-file acoustic anchor context rescue
    rs_sec = defaultdict(Counter)
    for i, t in enumerate(turns):
        rs = t.get("raw_speaker", "")
        if preds[i] in mem.people and rs:
            rs_sec[rs][preds[i]] += max(0.5, float(t.get("end", 0.0)) - float(t.get("start", 0.0)))
    dom_by_rs = {}
    for rs, cnt in rs_sec.items():
        tot_s = sum(cnt.values())
        top_sp, top_s = cnt.most_common(1)[0]
        if tot_s >= 6.0 and (top_s / tot_s) >= 0.80:
            dom_by_rs[rs] = top_sp

    file_luren_mat = np.stack(file_luren_e1) if file_luren_e1 else None
    file_anchor_mats = {k: np.stack(v) for k, v in file_anchors.items() if v}

    for i, t in enumerate(turns):
        if preds[i] != "__UNK__":
            continue
        v1 = e1_by_idx.get(i)
        if v1 is None:
            continue
        v2 = e2_by_idx.get(i)
        raw, _ = mem.score_with_mode(v1, cam_vector=v2, use_asnorm=False)
        asn, _ = mem.score_with_mode(v1, cam_vector=v2, use_asnorm=True)
        rtop = sorted(raw.items(), key=lambda x: -x[1])
        atop = sorted(asn.items(), key=lambda x: -x[1])
        if not rtop or not atop:
            continue
        rb, r1 = rtop[0][0], float(rtop[0][1])
        rm = r1 - (float(rtop[1][1]) if len(rtop) > 1 else 0.0)
        ab, a1 = atop[0][0], float(atop[0][1])
        am = a1 - (float(atop[1][1]) if len(atop) > 1 else -5.0)
        c_max = float(np.max(clerk_mat @ v1)) if (clerk_mat is not None and len(clerk_mat) > 0) else 0.0
        fl_max = float(np.max(file_luren_mat @ v1)) if file_luren_mat is not None else 0.0

        rs = t.get("raw_speaker", "")
        if (
            rs in dom_by_rs
            and rb == dom_by_rs[rs]
            and ab == rb
            and r1 >= 0.540
            and rm >= 0.060
            and a1 >= 3.00
            and am >= 1.20
            and c_max <= r1 + 0.03
            and fl_max <= r1 + 0.03
        ):
            preds[i] = rb
            same_track_rescued += 1
            continue

        if rb == ab and rb in file_anchor_mats and r1 >= 0.560 and rm >= 0.080 and a1 >= 3.20 and am >= 1.50:
            best_anc = float(np.max(file_anchor_mats[rb] @ v1))
            oth_anc = max((float(np.max(m @ v1)) for pk, m in file_anchor_mats.items() if pk != rb), default=0.0)
            if best_anc >= 0.68 and (best_anc - oth_anc) >= 0.10 and c_max <= r1 + 0.02 and fl_max <= best_anc - 0.05:
                preds[i] = rb
                anchor_rescued += 1

    # Build post-Pass-1.5 dominant track centroids for Pass 2 short-turn (0.5-0.8s) acoustic verification
    rs_sec_post: Dict[str, Counter] = defaultdict(Counter)
    rs_vecs_post: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    for i, t in enumerate(turns):
        rs_i = t.get("raw_speaker", "")
        sp_i = preds[i]
        if sp_i in mem.people and rs_i:
            dur_i = float(dur_by_idx.get(i, float(t.get("end", 0.0)) - float(t.get("start", 0.0))))
            rs_sec_post[rs_i][sp_i] += max(0.5, dur_i)
            v1_i = e1_by_idx.get(i)
            if v1_i is not None and dur_i >= 0.8:
                rs_vecs_post[(rs_i, sp_i)].append(v1_i)
    dom_short_by_rs: Dict[str, str] = {}
    dom_centroid: Dict[str, np.ndarray] = {}
    for rs_i, cnt in rs_sec_post.items():
        tot_s = sum(cnt.values())
        top_sp, top_s = cnt.most_common(1)[0]
        pur = top_s / tot_s if tot_s > 0 else 0.0
        if (tot_s >= 6.0 and pur >= 0.80) or (tot_s >= 3.0 and pur >= 0.99):
            vecs = rs_vecs_post.get((rs_i, top_sp))
            if vecs:
                cent = np.mean(np.stack(vecs), axis=0).astype(np.float32)
                norm_c = float(np.linalg.norm(cent))
                if norm_c > 1e-8:
                    dom_short_by_rs[rs_i] = top_sp
                    dom_centroid[rs_i] = cent / norm_c

    # Pass 2: Short fragments (<0.8s) & discrete 路人 fallback (no synthetic 说话人1 IDs)
    for i, pl in enumerate(preds):
        if pl == "__SHORT__":
            t = turns[i]
            txt = (t.get("text", "") or "").strip()
            prev = preds[i - 1] if i > 0 else None
            nxt = preds[i + 1] if i + 1 < len(preds) else None
            if prev and prev.startswith("广播-") and _RE_PA_CONT.search(txt):
                preds[i] = prev
            elif prev in mem.people and prev == nxt and orig_tracks[i] == orig_tracks[i - 1]:
                preds[i] = prev
            elif (
                prev in mem.people
                and orig_tracks[i] == orig_tracks[i - 1]
                and float(t.get("start", 0.0)) - float(turns[i - 1].get("end", 0.0)) < 1.2
            ):
                preds[i] = prev
            else:
                v1 = e1_by_idx.get(i)
                dur_i = float(dur_by_idx.get(i, float(t.get("end", 0.0)) - float(t.get("start", 0.0))))
                rs_i = t.get("raw_speaker", "")
                if (
                    v1 is not None
                    and dur_i >= 0.5
                    and rs_i in dom_short_by_rs
                    and rs_i in dom_centroid
                ):
                    cand_sp = dom_short_by_rs[rs_i]
                    sim_c = float(v1 @ dom_centroid[rs_i])
                    v2 = e2_by_idx.get(i)
                    raw_s, _ = mem.score_with_mode(v1, cam_vector=v2, use_asnorm=False)
                    rtop_s = sorted(raw_s.items(), key=lambda x: -x[1])
                    c_max_s = (
                        float(np.max(clerk_mat @ v1))
                        if (clerk_mat is not None and len(clerk_mat) > 0)
                        else 0.0
                    )
                    if (
                        rtop_s
                        and rtop_s[0][0] == cand_sp
                        and float(rtop_s[0][1]) >= 0.45
                        and sim_c >= 0.45
                        and c_max_s <= float(rtop_s[0][1]) + 0.03
                    ):
                        preds[i] = cand_sp
                        short_emb_rescued += 1
                    else:
                        preds[i] = "路人"
                else:
                    preds[i] = "路人"
        elif pl == "__UNK__":
            preds[i] = "路人"

    new_turns: List[dict] = []
    meta_by_new_idx: Dict[int, dict] = {}
    for i, t in enumerate(turns):
        if preds[i] == "__SPLIT__":
            for nt in split_replacements[i]:
                new_turns.append(nt)
            continue
        nt = dict(t)
        if nt.get("manual_override") and nt.get("speaker") in ("说话人_待定", "我/同伴(交叠)"):
            nt.pop("manual_override", None)
        nt["speaker"] = preds[i] or "路人"
        nt.pop("suggestion", None)
        new_turns.append(nt)
        new_i = len(new_turns) - 1
        v1 = e1_by_idx.get(i)
        dur_i = float(dur_by_idx.get(i, max(0.0, float(nt.get("end", 0.0)) - float(nt.get("start", 0.0)))))
        if v1 is None or dur_i < 0.8:
            continue
        v2 = e2_by_idx.get(i)
        raw_sc, _ = mem.score_with_mode(v1, cam_vector=v2, use_asnorm=False)
        asn_sc, _ = mem.score_with_mode(v1, cam_vector=v2, use_asnorm=True)
        rtop = sorted(raw_sc.items(), key=lambda x: -x[1])
        atop = sorted(asn_sc.items(), key=lambda x: -x[1])
        top_p = rtop[0][0] if rtop else ""
        top_r = round(float(rtop[0][1]), 3) if rtop else 0.0
        top_m = round(float(rtop[0][1] - rtop[1][1]), 3) if len(rtop) > 1 else top_r
        top_a = round(float(atop[0][1]), 2) if atop else 0.0
        c_sim = round(float(np.max(clerk_mat @ v1)), 3) if (clerk_mat is not None and len(clerk_mat) > 0) else 0.0

        info: dict = {"e1": v1, "e2": v2 if v2 is not None else np.zeros(192, dtype=np.float32), "duration": dur_i}
        if nt["speaker"] in mem.people:
            self_r = round(float(raw_sc.get(nt["speaker"], 0.0)), 3)
            other_r = max((float(v) for k, v in raw_sc.items() if k != nt["speaker"]), default=0.0)
            conf = round(self_r + 0.3 * (self_r - other_r) - max(0.0, c_sim - 0.48) * 1.1, 3)
            info["turn_score"] = {
                "raw": self_r,
                "margin": round(self_r - other_r, 3),
                "asn": round(float(asn_sc.get(nt["speaker"], 0.0)), 2),
                "clerk_sim": c_sim,
                "conf": conf,
                "top1": top_p,
            }
        elif nt["speaker"] == "路人" and dur_i >= 1.5:
            # Emit one-tap suggestion on phone ONLY for genuine high-suspected boundary turns (never clerks)
            if (
                not nt.get("manual_override")
                and top_p in mem.people
                and (top_r >= 0.575 or (top_r >= 0.545 and top_a >= 4.8))
                and c_sim < top_r + 0.05
            ):
                nt["suggestion"] = top_p
            info["discrete_meta"] = {
                "top_person": top_p,
                "top_raw": top_r,
                "top_margin": top_m,
                "top_asn": top_a,
            }
        meta_by_new_idx[new_i] = info

    return new_turns, meta_by_new_idx, {
        "kept_manual": kept_manual,
        "upgraded_pa": upgraded_pa,
        "same_track_rescued": same_track_rescued,
        "anchor_rescued": anchor_rescued,
        "short_emb_rescued": short_emb_rescued,
        "split_turns": len(split_replacements),
    }


def upsert_session_review_queues(
    memory_dir: Path,
    rel_key: str,
    session_id: str,
    stem: str,
    has_wav: bool,
    new_turns: List[dict],
    meta_by_new_idx: Dict[int, dict],
) -> dict:
    """Incrementally merge one session's turn_scores & discrete boundary clips into 8788 queues."""
    prefix = f"{rel_key}#"
    new_scores: Dict[str, dict] = {}
    new_disc_items: List[dict] = []
    new_disc_e1: List[np.ndarray] = []
    new_disc_e2: List[np.ndarray] = []

    for new_i, nt in enumerate(new_turns):
        m = meta_by_new_idx.get(new_i)
        if not m:
            continue
        fk = f"{rel_key}#{new_i}"
        if "turn_score" in m:
            new_scores[fk] = m["turn_score"]
        elif "discrete_meta" in m:
            dm = m["discrete_meta"]
            new_disc_items.append({
                "fk": fk,
                "rel": rel_key,
                "session_id": session_id,
                "stem": stem,
                "turn_idx": new_i,
                "start": round(float(nt["start"]), 2),
                "end": round(float(nt["end"]), 2),
                "duration": round(float(m["duration"]), 1),
                "text": (nt.get("text") or "").strip(),
                "has_wav": has_wav,
                "manual_override": bool(nt.get("manual_override", False)),
                **dm,
            })
            new_disc_e1.append(m["e1"])
            new_disc_e2.append(m["e2"])

    with _memory_file_lock(memory_dir):
        ts_path = memory_dir / "turn_scores.json"
        ts_data = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else {}
        ts_data = {k: v for k, v in ts_data.items() if not k.startswith(prefix)}
        ts_data.update(new_scores)
        _atomic_write_text(ts_path, json.dumps(ts_data, ensure_ascii=False))

        idx_path = memory_dir / "discrete_index.json"
        vec_path = memory_dir / "discrete_pool.npz"
        if idx_path.exists() and vec_path.exists():
            old_items = json.loads(idx_path.read_text(encoding="utf-8"))
            with np.load(str(vec_path)) as z:
                old_e1 = z["e1"].astype(np.float32) if "e1" in z else np.zeros((0, 192), dtype=np.float32)
                old_e2 = z["e2"].astype(np.float32) if "e2" in z else np.zeros((0, 192), dtype=np.float32)
        else:
            old_items, old_e1, old_e2 = [], np.zeros((0, 192), dtype=np.float32), np.zeros((0, 192), dtype=np.float32)

        keep_idx = [i for i, it in enumerate(old_items) if not str(it.get("fk", "")).startswith(prefix)]
        merged_items = [old_items[i] for i in keep_idx] + new_disc_items
        parts_e1 = ([old_e1[keep_idx]] if keep_idx else []) + ([np.stack(new_disc_e1)] if new_disc_e1 else [])
        parts_e2 = ([old_e2[keep_idx]] if keep_idx else []) + ([np.stack(new_disc_e2)] if new_disc_e2 else [])
        merged_e1 = np.vstack(parts_e1).astype(np.float32) if parts_e1 else np.zeros((0, 192), dtype=np.float32)
        merged_e2 = np.vstack(parts_e2).astype(np.float32) if parts_e2 else np.zeros((0, 192), dtype=np.float32)

        # Cap discrete pool size (FIFO eviction of oldest unconfirmed entries) to keep O(N^2) discovery bounded
        if len(merged_items) > MAX_DISCRETE_POOL:
            excess = len(merged_items) - MAX_DISCRETE_POOL
            drop_set = set()
            for idx_m, it_m in enumerate(merged_items):
                if len(drop_set) >= excess:
                    break
                if not it_m.get("manual_override"):
                    drop_set.add(idx_m)
            if len(drop_set) < excess:
                for idx_m in range(len(merged_items)):
                    if len(drop_set) >= excess:
                        break
                    drop_set.add(idx_m)
            keep_cap = [idx_m for idx_m in range(len(merged_items)) if idx_m not in drop_set]
            merged_items = [merged_items[i] for i in keep_cap]
            merged_e1 = merged_e1[keep_cap]
            merged_e2 = merged_e2[keep_cap]

        tmp_v = memory_dir / "discrete_pool.tmp.npz"
        np.savez_compressed(tmp_v, e1=merged_e1, e2=merged_e2)
        tmp_v.replace(vec_path)
        _atomic_write_text(idx_path, json.dumps(merged_items, ensure_ascii=False, indent=2))

    return {"added_scores": len(new_scores), "added_discrete": len(new_disc_items)}


def refine_session_with_audio(
    turns: List[dict],
    wav: np.ndarray,
    sr: int,
    mem: SpeakerMemory,
    eres_model,
    cam_model,
    batched_embed_fn,
    clerk_mat: Optional[np.ndarray] = None,
    rel_key: str = "",
    session_id: str = "",
    stem: str = "",
    has_wav: bool = True,
    memory_dir: Optional[Path] = None,
    update_queues: bool = False,
    auto_split: bool = True,
) -> Tuple[List[dict], dict]:
    """Refine live ASR turns against enrolled SpeakerMemory with direct original names."""
    if not turns or mem is None or not getattr(mem, "people", None):
        return turns, {"refined": False}

    # Resample to 16k in memory if needed
    if sr != 16000 and len(wav) > 0:
        n_tgt = max(1, int(round(len(wav) * 16000.0 / sr)))
        wav_16k = np.interp(
            np.linspace(0.0, len(wav) - 1, n_tgt),
            np.arange(len(wav), dtype=np.float64),
            wav.astype(np.float64),
        ).astype(np.float32)
        sr_use = 16000
    else:
        wav_16k = np.asarray(wav, dtype=np.float32)
        sr_use = sr

    clip_idxs: List[int] = []
    clips: List[np.ndarray] = []
    dur_by_idx: Dict[int, float] = {}
    for i, t in enumerate(turns):
        a, b = safe_turn_bounds(turns, i)
        dur = max(0.0, b - a)
        dur_by_idx[i] = dur
        if dur >= 0.5 and eres_model is not None:
            i0 = max(0, int(round(a * sr_use)))
            i1 = min(len(wav_16k), int(round(b * sr_use)))
            if i1 - i0 >= int(0.5 * sr_use):
                clip_idxs.append(i)
                clips.append(wav_16k[i0:i1])

    e1_by_idx: Dict[int, np.ndarray] = {}
    e2_by_idx: Dict[int, Optional[np.ndarray]] = {}
    if clips and eres_model is not None:
        e1_mat = norm_rows(batched_embed_fn(eres_model, clips, batch_size=32))
        e2_mat = norm_rows(batched_embed_fn(cam_model, clips, batch_size=32)) if cam_model is not None else None
        for k, idx in enumerate(clip_idxs):
            e1_by_idx[idx] = e1_mat[k]
            e2_by_idx[idx] = e2_mat[k] if e2_mat is not None else None

    split_replacements: Dict[int, List[dict]] = {}
    if auto_split and cam_model is not None:
        split_cands = []
        for idx in clip_idxs:
            t = turns[idx]
            if classify_broadcast(t.get("text", ""), t.get("speaker", "")) is not None:
                continue
            if len([c for c in re.split(r"(?<=[。！？?!])", t.get("text", "")) if c.strip()]) < 2:
                continue
            a, b = safe_turn_bounds(turns, idx)
            if b - a < 4.0:
                continue
            raw, _ = mem.score_with_mode(e1_by_idx[idx], cam_vector=e2_by_idx.get(idx), use_asnorm=False)
            rs = sorted(raw.items(), key=lambda x: -x[1])
            if len(rs) >= 2 and rs[0][1] >= 0.60 and rs[1][1] >= 0.58 and (rs[0][1] - rs[1][1]) < 0.08:
                split_cands.append((idx, a, b))
        if split_cands:
            split_replacements = split_mixed_turns_in_memory(
                mem, turns, wav_16k, sr_use, eres_model, cam_model, split_cands, batched_embed_fn
            )

    new_turns, meta_by_new_idx, stats = match_dialogue_turns(
        turns, mem, e1_by_idx, e2_by_idx,
        dur_by_idx=dur_by_idx,
        clerk_mat=clerk_mat,
        split_replacements=split_replacements,
    )

    queue_info = {}
    if update_queues and memory_dir is not None and rel_key:
        queue_info = upsert_session_review_queues(
            memory_dir, rel_key, session_id, stem, has_wav, new_turns, meta_by_new_idx
        )

    counts = Counter(t["speaker"] for t in new_turns)
    return new_turns, {
        "refined": True,
        "scored_turns": len(clip_idxs),
        "counts": dict(counts),
        **stats,
        **queue_info,
    }


def rebuild_speaker_mapping_from_turns(
    turns: List[dict],
    base_mapping: Dict[str, str],
) -> Dict[str, str]:
    """Derive a clean raw_speaker -> dominant refined name mapping for reports."""
    by_raw: Dict[str, Counter] = defaultdict(Counter)
    for t in turns:
        rs = t.get("raw_speaker") or t.get("speaker") or "未知"
        sp = t.get("speaker") or "路人"
        dur = max(0.5, float(t.get("end", 0.0)) - float(t.get("start", 0.0)))
        by_raw[rs][sp] += dur
    out = {}
    for rs in set(base_mapping) | set(by_raw):
        if rs in by_raw and by_raw[rs]:
            out[rs] = by_raw[rs].most_common(1)[0][0]
        else:
            prev = base_mapping.get(rs, "路人")
            out[rs] = "路人" if str(prev).startswith("说话人") else prev
    return out


def rewrite_dialogue_md(md_path: Path, stem: str, turns: List[dict]) -> None:
    """Keep Markdown dialogue output aligned with updated speakers/splits."""
    header = ""
    if md_path.exists():
        old_txt = md_path.read_text(encoding="utf-8", errors="ignore")
        marker = "## 对话记录"
        pos = old_txt.find(marker)
        if pos != -1:
            header = old_txt[:pos + len(marker)] + "\n\n"
    if header:
        lines = []
        for t in turns:
            m0, s0 = divmod(float(t["start"]), 60.0)
            m1, s1 = divmod(float(t["end"]), 60.0)
            lines.append(f"**[{int(m0):02d}:{s0:05.2f} - {int(m1):02d}:{s1:05.2f}] {t['speaker']}**\n> {t['text']}\n")
        _atomic_write_text(md_path, header + "\n".join(lines))
    else:
        lines = [f"# {stem} 对话转录\n"]
        for t in turns:
            m0, s0 = divmod(int(t["start"]), 60)
            m1, s1 = divmod(int(t["end"]), 60)
            lines.append(f"- **[{m0:02d}:{s0:02d}–{m1:02d}:{s1:02d}] {t['speaker']}**：{t['text']}")
        _atomic_write_text(md_path, "\n".join(lines) + "\n")


def load_discrete_pool_files(memory_dir: Path) -> Tuple[List[dict], np.ndarray, np.ndarray]:
    """Load discrete_index.json and dual embeddings discrete_pool.npz cleanly."""
    idx_path = memory_dir / "discrete_index.json"
    vec_path = memory_dir / "discrete_pool.npz"
    items = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    if vec_path.exists():
        with np.load(str(vec_path)) as z:
            e1 = z["e1"].astype(np.float32) if "e1" in z else np.zeros((0, 192), dtype=np.float32)
            e2 = z["e2"].astype(np.float32) if "e2" in z else np.zeros((0, 192), dtype=np.float32)
    else:
        e1 = np.zeros((0, 192), dtype=np.float32)
        e2 = np.zeros((0, 192), dtype=np.float32)
    return items, norm_rows(e1) if len(e1) else e1, norm_rows(e2) if len(e2) else e2


def save_discrete_pool_files(memory_dir: Path, items: List[dict], e1: np.ndarray, e2: np.ndarray) -> None:
    """Atomically persist discrete_pool.npz and discrete_index.json."""
    tmp_v = memory_dir / "discrete_pool.tmp.npz"
    np.savez_compressed(tmp_v, e1=e1.astype(np.float32), e2=e2.astype(np.float32))
    tmp_v.replace(memory_dir / "discrete_pool.npz")
    _atomic_write_text(memory_dir / "discrete_index.json", json.dumps(items, ensure_ascii=False, indent=2))


def extract_recurring_candidates(
    discrete_items: List[dict],
    disc_e1: np.ndarray,
    disc_e2: np.ndarray,
    mem: SpeakerMemory,
    clerk_mat: Optional[np.ndarray] = None,
) -> List[dict]:
    """Identify tight cross-file recurring unknown voices from the discrete pool (like HanQin/LeiQian)."""
    cands_idx = []
    for i, it in enumerate(discrete_items):
        if not it.get("has_wav") or it.get("manual_override"):
            continue
        raw, _ = mem.score_with_mode(disc_e1[i], cam_vector=disc_e2[i], use_asnorm=False)
        if raw and max(raw.values()) >= 0.58:
            continue
        if clerk_mat is not None and len(clerk_mat) > 0 and float(np.max(clerk_mat @ disc_e1[i])) >= 0.65:
            continue
        cands_idx.append(i)

    if len(cands_idx) < 3:
        return []

    sub_e1 = disc_e1[cands_idx]
    sub_e2 = disc_e2[cands_idx]
    S = 0.7 * (sub_e1 @ sub_e1.T) + 0.3 * (sub_e2 @ sub_e2.T)
    np.fill_diagonal(S, 0.0)
    deg = (S >= 0.68).sum(axis=1)
    order = np.argsort(-deg)
    used = np.zeros(len(cands_idx), dtype=bool)
    clusters = []
    for seed in order:
        if used[seed] or deg[seed] < 2:
            continue
        grp = [int(seed)]
        nbrs = [int(j) for j in np.argsort(-S[seed]) if not used[j] and j != seed and S[seed, j] >= 0.66]
        for j in nbrs:
            sims = S[j, grp]
            if float(sims.min()) >= 0.54 and float(sims.mean()) >= 0.67:
                grp.append(j)
        if len(grp) < 6:
            continue
        orig_idxs = [cands_idx[g] for g in grp]
        files = {discrete_items[k]["rel"] for k in orig_idxs}
        tot_dur = sum(float(discrete_items[k]["duration"]) for k in orig_idxs)
        if (len(files) >= 4 and tot_dur >= 60.0) or (len(files) >= 2 and tot_dur >= 90.0 and len(grp) >= 8):
            for g in grp:
                used[g] = True
            clusters.append((len(files), tot_dur, orig_idxs))

    clusters.sort(key=lambda x: (-x[0], -x[1]))
    out = []
    for rank, (nf, tot_dur, orig_idxs) in enumerate(clusters, 1):
        sessions = {discrete_items[k]["session_id"] for k in orig_idxs}
        samples = []
        turn_members = []
        for k in sorted(orig_idxs, key=lambda idx: -discrete_items[idx]["duration"]):
            it = discrete_items[k]
            if len(samples) < 5 and it["text"] and it["text"] not in samples:
                samples.append(it["text"])
            turn_members.append({
                "file_key": it["fk"],
                "session_id": it["session_id"],
                "stem": it["stem"],
                "turn_idx": it["turn_idx"],
                "start": it.get("start"),
                "end": it.get("end"),
                "duration": it["duration"],
                "text": it["text"],
            })
        out.append({
            "global_id": f"候选声音{rank}",
            "file_count": nf,
            "session_count": len(sessions),
            "total_duration": round(tot_dur, 1),
            "samples": samples,
            "turn_members": turn_members,
        })
    return out


def discover_candidates_on_disk(
    memory_dir: Path,
    final_out: Optional[Path] = None,
    update_plan: bool = True,
) -> dict:
    """Headless scan of discrete pool for recurring unnamed voices needing optional enrollment."""
    mem = SpeakerMemory(str(memory_dir))
    items, disc_e1, disc_e2 = load_discrete_pool_files(memory_dir)
    if len(items) == 0:
        return {"ok": True, "discrete_count": 0, "candidates": []}
    clerk_vecs = [disc_e1[i] for i, it in enumerate(items) if it.get("manual_override") and float(it.get("duration", 0.0)) >= 1.5]
    clerk_mat = np.stack(clerk_vecs) if clerk_vecs else None
    recurring = extract_recurring_candidates(items, disc_e1, disc_e2, mem, clerk_mat=clerk_mat)
    if update_plan and final_out is not None:
        plan_path = final_out / "pending_speaker_review.json"
        with _IO_LOCK:
            plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
            plan["total_global_clusters"] = len(recurring)
            plan["discrete_pool_count"] = len(items)
            plan["review_candidates"] = recurring
            _atomic_write_text(plan_path, json.dumps(plan, ensure_ascii=False, indent=2))
    return {
        "ok": True,
        "discrete_count": len(items),
        "candidate_count": len(recurring),
        "candidates": recurring,
    }


def search_discrete_pool(
    memory_dir: Path,
    fk: str = "",
    query_text: str = "",
    session_id: str = "",
    min_sim: float = 0.54,
    limit: int = 25,
) -> dict:
    """Headless voiceprint search across discrete_pool by clip fk or session+text snippet."""
    items, e1, e2 = load_discrete_pool_files(memory_dir)
    if not items or len(e1) == 0:
        return {"ok": False, "error": "discrete_pool_empty"}

    q_idx = None
    if fk:
        for i, it in enumerate(items):
            if it.get("fk") == fk:
                q_idx = i
                break
    if q_idx is None and (query_text or session_id):
        q_low = query_text.strip().lower()
        cands = []
        for i, it in enumerate(items):
            if session_id and it.get("session_id") != session_id:
                continue
            txt = (it.get("text") or "").lower()
            if q_low and q_low not in txt:
                continue
            cands.append((float(it.get("duration", 0.0)), i))
        if cands:
            cands.sort(reverse=True)
            q_idx = cands[0][1]
    if q_idx is None:
        return {"ok": False, "error": "query_clip_not_found_in_discrete_pool"}

    sims = 0.7 * (e1 @ _norm(e1[q_idx])) + 0.3 * (e2 @ _norm(e2[q_idx]))
    order = np.argsort(-sims)
    matches = []
    for idx in order[:max(1, limit)]:
        s = float(sims[idx])
        if idx != q_idx and s < min_sim:
            break
        it = dict(items[int(idx)])
        it["similarity"] = round(s, 3)
        matches.append(it)
    return {"ok": True, "query": items[q_idx], "matches": matches}


def _should_enroll_vector(
    mem: SpeakerMemory,
    chosen_name: str,
    v1: np.ndarray,
    clerk_mat: Optional[np.ndarray],
) -> bool:
    p_sess = (mem.people.get(chosen_name) or {}).get("sessions") or []
    existing = [mem.vectors[s["key"]] for s in p_sess if s["key"] in mem.vectors]
    if existing and float(np.max(np.stack(existing) @ v1)) > 0.94:
        return False
    if len(existing) >= 4:
        sims_self = sorted([float(v1 @ ov) for ov in existing], reverse=True)
        self_top3 = float(np.mean(sims_self[:3]))
        if self_top3 < 0.56:
            return False
        if clerk_mat is not None and len(clerk_mat) > 0 and float(np.max(clerk_mat @ v1)) - self_top3 >= 0.03:
            return False
    return True


def enroll_or_relabel_discrete(
    memory_dir: Path,
    final_out: Path,
    target_fks: List[str],
    chosen_name: str,
    candidate_id: str = "",
) -> dict:
    """Apply label updates across target discrete fks, safely enroll voiceprints, and list updated sessions."""
    mem = SpeakerMemory(str(memory_dir))
    mem.max_prototypes = max(mem.max_prototypes, 54)
    items, e1, e2 = load_discrete_pool_files(memory_dir)
    fk_to_pos = {it["fk"]: idx for idx, it in enumerate(items)}

    plan_path = final_out / "pending_speaker_review.json"
    if candidate_id and not target_fks and plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        cand = next((c for c in plan.get("review_candidates", []) if c.get("global_id") == candidate_id), None)
        if cand:
            target_fks = [tm["file_key"] for tm in cand.get("turn_members", [])]

    is_pa_or_passer = chosen_name == "路人" or chosen_name.startswith("广播")
    by_file: Dict[str, List[Tuple[int, Optional[int]]]] = {}
    matched_positions = set()
    for fk in target_fks:
        if "#" not in fk:
            continue
        rel, ti_str = fk.rsplit("#", 1)
        by_file.setdefault(rel, []).append((int(ti_str), fk_to_pos.get(fk)))
        if fk in fk_to_pos:
            matched_positions.add(fk_to_pos[fk])

    clerk_mat = None
    if not is_pa_or_passer:
        clerk_vecs = [
            e1[idx] for idx, it in enumerate(items)
            if float(it.get("duration", 0.0)) >= 1.5 and idx not in matched_positions and it.get("manual_override")
        ]
        clerk_mat = np.stack(clerk_vecs) if clerk_vecs else None

    updated_files = 0
    enrolled_cnt = 0
    updated_sessions: List[dict] = []
    with _memory_file_lock(memory_dir):
        for rel, turn_refs in by_file.items():
            dlg_path = _safe_under_root(final_out, rel)
            if dlg_path is None or not dlg_path.exists():
                continue
            ddoc = json.loads(dlg_path.read_text(encoding="utf-8"))
            turns = ddoc.get("dialogue") or []
            changed = False
            for ti, pos in turn_refs:
                if 0 <= ti < len(turns):
                    turns[ti]["speaker"] = chosen_name
                    turns[ti]["manual_override"] = True
                    turns[ti].pop("suggestion", None)
                    changed = True
                    if not is_pa_or_passer and pos is not None and float(items[pos].get("duration", 0.0)) >= 1.7:
                        if _should_enroll_vector(mem, chosen_name, e1[pos], clerk_mat):
                            if mem.add(chosen_name, e1[pos], session=items[pos]["stem"], duration=float(items[pos]["duration"]), cam_vector=e2[pos]):
                                enrolled_cnt += 1
                    elif is_pa_or_passer and pos is not None and float(items[pos].get("duration", 0.0)) >= 2.0:
                        raw, _ = mem.score_with_mode(e1[pos], cam_vector=e2[pos], use_asnorm=False)
                        if not raw or max(raw.values()) < 0.48:
                            mem.add_cohort(e1[pos], e2[pos])
            if changed:
                ddoc["dialogue"] = turns
                _atomic_write_text(dlg_path, json.dumps(ddoc, ensure_ascii=False, indent=2))
                stem = dlg_path.stem.removesuffix("_dialogue")
                rewrite_dialogue_md(dlg_path.with_name(f"{stem}_dialogue.md"), stem, turns)
                updated_files += 1
                updated_sessions.append({
                    "session_id": dlg_path.parent.name,
                    "stem": stem,
                    "rel": rel,
                    "dialogue_path": str(dlg_path),
                })

        if matched_positions:
            if chosen_name != "路人":
                keep_idx = [i for i in range(len(items)) if i not in matched_positions]
                save_discrete_pool_files(memory_dir, [items[i] for i in keep_idx], e1[keep_idx], e2[keep_idx])
            else:
                for pos in matched_positions:
                    items[pos]["manual_override"] = True
                _atomic_write_text(memory_dir / "discrete_index.json", json.dumps(items, ensure_ascii=False, indent=2))

        if candidate_id and plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            plan["review_candidates"] = [c for c in plan.get("review_candidates", []) if c.get("global_id") != candidate_id]
            plan["total_global_clusters"] = len(plan["review_candidates"])
            _atomic_write_text(plan_path, json.dumps(plan, ensure_ascii=False, indent=2))

        mem.save()

    return {
        "ok": True,
        "name": chosen_name,
        "updated_files": updated_files,
        "updated_sessions": updated_sessions,
        "enrolled_protos": enrolled_cnt,
        "people": mem.summary(),
    }


def ingest_phone_overrides(
    memory_dir: Path,
    final_out: Path,
    overrides: List[dict],
) -> dict:
    """Apply external speakerNameOverrides down to exact dialogue turns & feed clean labels into SpeakerMemory."""
    if not overrides:
        return {"ok": True, "applied_turns": 0, "updated_files": 0, "enrolled_protos": 0, "cohort_added": 0}

    mem = SpeakerMemory(str(memory_dir))
    mem.max_prototypes = max(mem.max_prototypes, 54)
    items, e1, e2 = load_discrete_pool_files(memory_dir)
    fk_to_pos = {it["fk"]: idx for idx, it in enumerate(items)}
    clerk_vecs = [e1[i] for i, it in enumerate(items) if it.get("manual_override") and float(it.get("duration", 0.0)) >= 1.5]
    clerk_mat = np.stack(clerk_vecs) if clerk_vecs else None

    by_session: Dict[str, List[dict]] = defaultdict(list)
    for ov in overrides:
        sid = str(ov.get("sessionID") or ov.get("session_id") or "").strip()
        # Accept both legacy 'name' and iOS CloudLinkClient 'newSpeaker'
        name = str(ov.get("newSpeaker") or ov.get("name") or "").strip()
        if sid and name:
            norm_ov = dict(ov)
            norm_ov["name"] = name
            by_session[sid].append(norm_ov)

    applied_turns = 0
    updated_files = 0
    enrolled_cnt = 0
    cohort_added = 0
    matched_positions = set()
    removed_positions = set()

    with _memory_file_lock(memory_dir):
        for sid, sess_ovs in by_session.items():
            sess_dir = _safe_under_root(final_out, sid)
            if sess_dir is None or not sess_dir.exists():
                continue
            for dlg_path in sorted(sess_dir.glob("*_dialogue.json")):
                rel = dlg_path.relative_to(final_out).as_posix()
                stem = dlg_path.stem.removesuffix("_dialogue")
                ddoc = json.loads(dlg_path.read_text(encoding="utf-8"))
                turns = ddoc.get("dialogue") or []
                changed = False
                for ov in sess_ovs:
                    # Scope override to matching audioAssetID / stem when provided
                    ov_asset = str(ov.get("audioAssetID") or ov.get("audio_asset_id") or ov.get("stem") or "").strip()
                    if ov_asset:
                        ov_stem = ov_asset.split(":", 1)[-1].removesuffix(".wav").removesuffix(".m4a")
                        if ov_asset != stem and ov_stem != stem and ov_asset != f"audio:{stem}":
                            continue

                    target_name = str(ov["name"]).strip()
                    ov_a = ov.get("start")
                    ov_b = ov.get("end")
                    ov_raw = str(ov.get("rawSpeaker") or ov.get("oldSpeaker") or "").strip()
                    is_pa_or_passer = target_name == "路人" or target_name.startswith("广播")

                    cand_indices: List[int] = []
                    if ov_a is not None and ov_b is not None:
                        a_f, b_f = float(ov_a), float(ov_b)
                        mid = 0.5 * (a_f + b_f)
                        for idx, t in enumerate(turns):
                            ta, tb = float(t.get("start", 0.0)), float(t.get("end", 0.0))
                            if min(tb, b_f) - max(ta, a_f) > 0.15 or (ta - 0.25 <= mid <= tb + 0.25):
                                cand_indices.append(idx)
                    if not cand_indices and ov_raw:
                        for idx, t in enumerate(turns):
                            if t.get("raw_speaker") == ov_raw or t.get("speaker") == ov_raw:
                                cand_indices.append(idx)

                    for idx in cand_indices:
                        turns[idx]["speaker"] = target_name
                        turns[idx]["manual_override"] = True
                        turns[idx].pop("suggestion", None)
                        changed = True
                        applied_turns += 1
                        pos = fk_to_pos.get(f"{rel}#{idx}")
                        if pos is not None:
                            matched_positions.add(pos)
                            dur_i = float(items[pos].get("duration", 0.0))
                            if not is_pa_or_passer:
                                removed_positions.add(pos)
                                if dur_i >= 1.7 and _should_enroll_vector(mem, target_name, e1[pos], clerk_mat):
                                    if mem.add(target_name, e1[pos], session=items[pos]["stem"], duration=dur_i, cam_vector=e2[pos]):
                                        enrolled_cnt += 1
                            elif dur_i >= 2.0:
                                raw, _ = mem.score_with_mode(e1[pos], cam_vector=e2[pos], use_asnorm=False)
                                if not raw or max(raw.values()) < 0.48:
                                    mem.add_cohort(e1[pos], e2[pos])
                                    cohort_added += 1

                if changed:
                    ddoc["dialogue"] = turns
                    _atomic_write_text(dlg_path, json.dumps(ddoc, ensure_ascii=False, indent=2))
                    rewrite_dialogue_md(dlg_path.with_name(f"{stem}_dialogue.md"), stem, turns)
                    updated_files += 1

        # Always mark non-removed matched positions as manual_override=True even when mixed with person renames
        kept_manual_positions = matched_positions - removed_positions
        for pos in kept_manual_positions:
            items[pos]["manual_override"] = True

        if removed_positions:
            keep_idx = [i for i in range(len(items)) if i not in removed_positions]
            save_discrete_pool_files(memory_dir, [items[i] for i in keep_idx], e1[keep_idx], e2[keep_idx])
        elif kept_manual_positions:
            _atomic_write_text(memory_dir / "discrete_index.json", json.dumps(items, ensure_ascii=False, indent=2))

        if enrolled_cnt or cohort_added:
            mem.save()

    return {
        "ok": True,
        "applied_turns": applied_turns,
        "updated_files": updated_files,
        "enrolled_protos": enrolled_cnt,
        "cohort_added": cohort_added,
    }
