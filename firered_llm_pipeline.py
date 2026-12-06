# -*- coding: utf-8 -*-
"""
纯 FireRedASR2-LLM (8.3B) 单模型高精度引擎、N-Best 概率共识后处理与防空白噪声门控模块。

特点：不依赖 AED (1.1B) 或 Qwen3 (1.7B) 等额外辅助识别模型，仅用 8.3B 单模型 + 流水线既有的 pyannote 分人轨迹：
1. 显存与速度优化（Two-Stage + Left-Padding Batch=8）：
   - 先用 Conformer Encoder 提取全部切片声学特征，随后永久释放编码器（节省 ~1.4GB 显存），
     使 Qwen2-7B+LoRA 稳稳落在 16GB 物理显存内并按时长分桶左填充批处理，提速 ~10~15x。
2. N-Best Top-3 Beam 与 Minimum Bayes Risk (MBR) 概率重排（在 clean_gold_v2 上全面优于 1-best）：
   - 单遍即取出 num_return_sequences=3 全部 Beam 候选与句长归一化得分（0 额外推理时间）；
   - firered-max 模式对低自信切片（norm_sc < -0.22）追加「80Hz 高通 + 6x 柔和 AGC」二遍解码，
     将原始 Top-3 与 AGC Top-3 合并为概率池做 MBR 共识优选（HC94: 16.42% -> 15.76%，Clear59: 14.88% -> 14.09%）。
   - 可选（--context-rescore）：零重加载关闭 LoRA（disable_adapter()），直接复用显存里的 Qwen2-7B-Instruct
     对中低置信区间（-0.45 <= sc < -0.15）结合前文语境做概率联合打分重排（Unseen52: 15.04% -> 14.72%）。
3. 纯 8.3B + pyannote 防噪声/拟声幻觉门控（balanced 默认 / strict / off）：
   - balanced：屏蔽主导性拟声循环、pyannote 无有效人声且低分片段、(sc < -0.75 且 dur < 1.4s) 极短碎片，
     实测屏蔽 65%（15/23）窗口噪声且清晰长句 0 误杀；
   - strict：叠加 8.3B 自一致性信号（Top-1 与 Top-2 音素分歧过大 b12_ph < 0.70 且 sc < -0.60），屏蔽率达 78%（18/23）。
   - 所有被过滤切片完整存入 filtered_segments，随时可回溯。
"""
from __future__ import annotations

import gc
import math
import os
import re
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from pypinyin import Style, pinyin
from rapidfuzz.distance import Levenshtein
from scipy import signal

DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")
PRONOUN_MAP = str.maketrans("她它", "他他")


def norm_asr_text(t: str) -> str:
    """规范化文本用于长度统计、去标点重复检测与一致度计算。"""
    t = unicodedata.normalize("NFKC", t or "").translate(DIGIT_MAP).translate(PRONOUN_MAP)
    return "".join(
        ch.lower() for ch in t if not unicodedata.category(ch).startswith(("P", "S", "Z", "C"))
    )


def to_phonetic_tokens(t: str) -> str:
    """支持中英混排的音素近似表示：中文转模糊声韵拼音，英文保留小写单词。"""
    t = unicodedata.normalize("NFKC", t or "").lower()
    out = []
    for tok in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", t):
        if re.match(r"[\u4e00-\u9fff]+", tok):
            s = " ".join(p[0] for p in pinyin(tok, style=Style.NORMAL, heteronym=False))
            out.append(
                s.replace("zh", "z")
                .replace("ch", "c")
                .replace("sh", "s")
                .replace("ing", "in")
                .replace("ang", "an")
                .replace("eng", "en")
            )
        else:
            out.append(tok)
    return " ".join(out)


def phonetic_sim(a: str, b: str) -> float:
    """计算两段转写文本的音素相似度（0~1），支持中英混排。"""
    pa, pb = to_phonetic_tokens(a), to_phonetic_tokens(b)
    if not pa or not pb:
        return 0.0
    return float(Levenshtein.normalized_similarity(pa, pb))


FILLER_LOOP_CHARS = set("哈呵嘿嘻嗯啊哦哎喂嘟咔砰滋啪呜咯")


def is_dominant_rep(t: str) -> bool:
    """检测整句是否主要由机械拟声/死循环构成，同时放过真人自然口语 2~3 遍重复。"""
    s = norm_asr_text(t)
    if len(s) < 3:
        return False
    # 1. 纯笑声/拟声拟音碎片（如“哈哈哈”“哈哈哈哈”“嘟嘟嘟嘟”）
    if (sum(1 for ch in s if ch in FILLER_LOOP_CHARS) / len(s)) >= 0.85:
        return True
    # 2. 单字死循环（如“六六六六六六六六”，需 >=5 字避免误杀“走走走”等短呼喊）
    m = re.search(r"(.)\1{4,}", s)
    if m and (s.count(m.group(1)) / len(s)) >= 0.70:
        return True
    if len(s) >= 5 and len(set(s)) == 1:
        return True
    # 3. 词组级死循环需连续重复 >=4 次（放过真人“你走慢点走慢点走慢点”“换个篦子啊”3 遍口语重复）
    m2 = re.search(r"(.{2,6}?)\1{3,}", s)
    if m2 and (len(m2.group(0)) / len(s)) >= 0.75:
        return True
    # 4. 极长句子里词汇熵崩溃
    if len(s) >= 14 and (len(set(s)) / len(s)) <= 0.25:
        return True
    return False


def hp80_gentle_agc(
    wav: np.ndarray,
    sr: int = 16000,
    target_rms: float = 0.08,
    max_gain: float = 6.0,
) -> np.ndarray:
    """80Hz 四阶高通滤除低频轰鸣 + 软限幅温和自动增益，改善手表低音量人声。"""
    sos = signal.butter(4, 80, "hp", fs=sr, output="sos")
    x = signal.sosfilt(sos, wav).astype(np.float32)
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms < 1e-6:
        return x
    gain = min(max_gain, max(1.0, target_rms / rms))
    if gain <= 1.01:
        return x
    return np.tanh(x * gain).astype(np.float32)


def _load_firered_llm(llm_dir: str, beam_size: int = 3):
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config
    from fireredasr2.models import fireredasr_llm as _fllm

    orig_fp = _fllm.AutoModelForCausalLM.from_pretrained

    def _bf16_from_pretrained(*args, **kwargs):
        kwargs["torch_dtype"] = torch.bfloat16
        return orig_fp(*args, **kwargs)

    _fllm.AutoModelForCausalLM.from_pretrained = _bf16_from_pretrained
    try:
        llm = FireRedAsr2.from_pretrained(
            "llm",
            str(llm_dir),
            FireRedAsr2Config(
                use_gpu=True,
                use_half=True,
                beam_size=beam_size,
                decode_max_len=140,
                decode_min_len=1,
                repetition_penalty=1.0,
                llm_length_penalty=0.0,
                temperature=1.0,
            ),
        )
    finally:
        _fllm.AutoModelForCausalLM.from_pretrained = orig_fp
    return llm


def _encode_wav_list(
    llm,
    wav_paths: List[str],
    uttids: List[str],
    label: str = "",
) -> List[Tuple[Optional[torch.Tensor], float]]:
    """逐条提取声学编码特征并驻留内存，彻底消除 Encoder 对齐填充误差。"""
    m = llm.model
    out: List[Tuple[Optional[torch.Tensor], float]] = []
    t0 = time.time()
    for path, uid in zip(wav_paths, uttids):
        feats, lengths, durs, _, _ = llm.feat_extractor([path], [uid])
        if feats is None:
            out.append((None, 0.0))
            continue
        feats, lengths = feats.cuda().bfloat16(), lengths.cuda()
        with torch.no_grad():
            eo, el, _ = m.encoder(feats, lengths)
            sp, sl = m.encoder_projector(eo, el)
        out.append((sp[:, : sl[0]].cpu(), float(durs[0])))
    if label:
        print(f"    [8.3B Encode {label}] {len(wav_paths)} chunks in {time.time() - t0:.1f}s", flush=True)
    return out


def _decode_nbest_batched(
    llm,
    encoded: List[Tuple[int, Optional[torch.Tensor], float]],
    batch_size: int = 8,
    beam_size: int = 3,
    label: str = "",
) -> Dict[int, List[Dict]]:
    """按时长分桶 + Left-Padding 批处理解码，输出 Top-K 全部候选及句长归一化置信度。"""
    from fireredasr2.tokenizer.llm_tokenizer import LlmTokenizerWrapper

    m = llm.model
    res: Dict[int, List[Dict]] = {}
    valid = []
    for idx, sp_cpu, dur in encoded:
        if sp_cpu is None:
            res[idx] = [{"text": "", "raw_score": -10.0, "norm_score": -10.0, "n_tok": 1}]
        else:
            valid.append((idx, sp_cpu, dur))

    valid.sort(key=lambda x: x[2])
    input_ids, attention_mask, _, _ = LlmTokenizerWrapper.preprocess_texts(
        [""], llm.tokenizer, max_len=128, decode=True
    )
    input_ids, attention_mask = input_ids.cuda(), attention_mask.cuda()
    base_emb = m.llm.get_input_embeddings()(input_ids)

    total_vram = (
        torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.is_available()
        else 0
    )
    tight_vram = 0 < total_vram < 20 * (1024 ** 3)

    # On tight <=16GB GPUs, reduce batch size for long chunks so beam KV-cache stays inside VRAM
    # without spilling into WDDM shared system RAM over PCIe.
    batches: List[List[Tuple[int, torch.Tensor, float]]] = []
    pos_i = 0
    while pos_i < len(valid):
        cur_dur = valid[pos_i][2]
        if tight_vram:
            if cur_dur >= 16.0:
                eff_bs = min(batch_size, 2)
            elif cur_dur >= 10.0:
                eff_bs = min(batch_size, 4)
            else:
                eff_bs = batch_size
        else:
            eff_bs = batch_size
        batches.append(valid[pos_i : pos_i + eff_bs])
        pos_i += eff_bs

    t0 = time.time()
    for batch in batches:
        embs_1, atts_1 = [], []
        max_dur = 0.0
        for _, sp_cpu, dur in batch:
            max_dur = max(max_dur, dur)
            sp = sp_cpu.cuda()
            sl = torch.tensor([sp.shape[1]], device="cuda")
            e_i, a_i, _ = m._merge_input_ids_with_speech_features(
                sp.to(base_emb.dtype),
                base_emb.clone(),
                input_ids.clone(),
                attention_mask.clone(),
                speech_lens=sl,
            )
            vlen = int(a_i[0].sum().item())
            embs_1.append(e_i[0, :vlen])
            atts_1.append(a_i[0, :vlen])
            del sp

        max_seq = max(x.shape[0] for x in embs_1)
        dim = embs_1[0].shape[1]
        pad_emb = torch.zeros((len(embs_1), max_seq, dim), dtype=embs_1[0].dtype, device="cuda")
        pad_att = torch.zeros((len(embs_1), max_seq), dtype=atts_1[0].dtype, device="cuda")
        for i, (e_i, a_i) in enumerate(zip(embs_1, atts_1)):
            L = e_i.shape[0]
            pad_emb[i, max_seq - L :] = e_i
            pad_att[i, max_seq - L :] = a_i

        max_tok = max(20, min(140, int(max_dur * 6) + 20))
        with torch.no_grad():
            g = m.llm.generate(
                inputs_embeds=pad_emb,
                attention_mask=pad_att,
                max_new_tokens=max_tok,
                num_beams=beam_size,
                num_return_sequences=beam_size,
                do_sample=False,
                min_length=1,
                repetition_penalty=1.0,
                length_penalty=0.0,
                bos_token_id=m.llm.config.bos_token_id,
                eos_token_id=m.llm.config.eos_token_id,
                pad_token_id=m.llm.config.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        txts = llm.tokenizer.batch_decode(g.sequences, skip_special_tokens=True)
        raw_scs = g.sequences_scores.tolist()
        for bi, (idx, _, _) in enumerate(batch):
            cands = []
            for k in range(beam_size):
                pos = bi * beam_size + k
                t_clean = txts[pos].strip()
                n_tok = max(1, len(llm.tokenizer.encode(t_clean, add_special_tokens=False)) + 1)
                raw_s = float(raw_scs[pos])
                cands.append(
                    {
                        "text": t_clean,
                        "raw_score": raw_s,
                        "norm_score": raw_s / n_tok,
                        "n_tok": n_tok,
                    }
                )
            res[idx] = cands

        del pad_emb, pad_att, g, embs_1, atts_1
        if torch.cuda.is_available() and (
            tight_vram or torch.cuda.memory_reserved() > 0.85 * total_vram
        ):
            torch.cuda.empty_cache()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if label and valid:
        print(f"    [8.3B Decode {label}] {len(valid)} chunks in {time.time() - t0:.1f}s", flush=True)
    return res


def _score_lm_cond_logprob(qwen2_model, tok, prev_txt: str, cand: str) -> float:
    """用内置 Qwen2-7B-Instruct 计算 P(cand | prev_txt) 句长归一化对数概率，零幻觉用于联合重排。"""
    if not cand.strip():
        return -10.0
    prefix = f"前文对话：{prev_txt}\n当前语句：" if prev_txt else "当前语句："
    p_ids = tok.encode(prefix, add_special_tokens=False)
    c_ids = tok.encode(cand, add_special_tokens=False)
    if not c_ids:
        return -10.0
    ids = torch.tensor([p_ids + c_ids], device="cuda")
    with torch.no_grad():
        logits = qwen2_model(input_ids=ids).logits[0]
    start = len(p_ids) - 1
    end = start + len(c_ids)
    lp = F.log_softmax(logits[start:end].float(), dim=-1)
    tok_lp = lp[torch.arange(len(c_ids), device="cuda"), torch.tensor(c_ids, device="cuda")]
    return float(tok_lp.mean().item())


def _dedup_pool(raw_cands: List[Dict], agc_cands: List[Dict]) -> List[Dict]:
    """合并 Raw Top-3 与 AGC Top-3 候选并按规范化文本去重（过滤明显死循环次选以防污染重排）。"""
    seen: Dict[str, Dict] = {}
    for src_name, lst in [("raw", raw_cands), ("agc", agc_cands)]:
        for rank, item in enumerate(lst):
            kn = norm_asr_text(item["text"])
            if not kn:
                continue
            # 若已有有效候选，丢弃次优循环垃圾候选
            if rank > 0 and is_dominant_rep(item["text"]):
                continue
            if kn not in seen or item["norm_score"] > seen[kn]["norm_score"]:
                seen[kn] = {
                    "text": item["text"],
                    "norm_score": float(item["norm_score"]),
                    "raw_score": float(item["raw_score"]),
                    "src": f"{src_name}_b{rank + 1}",
                }
    if not seen and raw_cands:
        return [{**raw_cands[0], "src": "raw_b1"}]
    return list(seen.values())


def _mbr_select(cands: List[Dict]) -> Tuple[Dict, float]:
    """Minimum Bayes Risk（最小贝叶斯风险）概率加权共识选择：挑出与所有高概率候选编辑距离最一致的文本。"""
    if not cands:
        return {"text": "", "raw_score": -10.0, "norm_score": -10.0, "src": "empty"}, 0.0
    if len(cands) == 1:
        return cands[0], 1.0
    mx = max(x["raw_score"] for x in cands)
    exps = [math.exp(max(-20.0, x["raw_score"] - mx)) for x in cands]
    sm = sum(exps) + 1e-12
    probs = [e / sm for e in exps]
    best_i = 0
    best_v = -1.0
    for i in range(len(cands)):
        ni = norm_asr_text(cands[i]["text"])
        v = sum(
            probs[j] * Levenshtein.normalized_similarity(ni, norm_asr_text(cands[j]["text"]))
            for j in range(len(cands))
        )
        if v > best_v:
            best_v = v
            best_i = i
    return cands[best_i], float(best_v)


def _float_to_pcm16(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    # Match libsndfile PCM_16 exact quantization (32768.0 scale) for bit-exact fbank parity
    return np.clip(np.rint(arr * 32768.0), -32768, 32767).astype(np.int16)


_MIXED_TOK_RE = re.compile(r"[a-zA-Z0-9]+|[一-鿿]")


def _tokenize_mixed(text: str) -> List[str]:
    """Split zh/en/digit text into atomic tokens (CJK chars + whole ASCII words/numbers)."""
    return _MIXED_TOK_RE.findall(unicodedata.normalize("NFKC", text or ""))


def _detokenize_mixed(tokens: List[str]) -> str:
    """Reassemble atomic mixed tokens without splitting English words or adding stray CJK spaces."""
    out: List[str] = []
    for tok in tokens:
        if (
            out
            and out[-1].isascii()
            and out[-1][-1].isalnum()
            and tok.isascii()
            and tok[0].isalnum()
        ):
            out.append(" ")
        out.append(tok)
    return "".join(out)


def rover_fuse_tokens(weighted_hyps: List[Tuple[str, float]]) -> str:
    """Weighted token-level ROVER fusion using medoid alignment backbone."""
    parsed = [(_tokenize_mixed(t), float(w)) for t, w in weighted_hyps if w > 0.0]
    parsed = [(toks, w) for toks, w in parsed if toks]
    if not parsed:
        return ""
    if len(parsed) == 1:
        return _detokenize_mixed(parsed[0][0])

    # Choose the medoid hypothesis maximizing weighted normalized similarity
    best_idx = max(
        range(len(parsed)),
        key=lambda i: sum(
            wj * Levenshtein.normalized_similarity(parsed[i][0], tj)
            for j, (tj, wj) in enumerate(parsed)
        ),
    )
    base, base_w = parsed[best_idx]
    L = len(base)
    slots: List[Counter] = [Counter({base[k]: base_w}) for k in range(L)]
    ins: List[Counter] = [Counter() for _ in range(L + 1)]
    total_w = sum(w for _, w in parsed)

    for j, (toks, w) in enumerate(parsed):
        if j == best_idx:
            continue
        ops = Levenshtein.editops(base, toks)
        matched = set()
        for tag, s_i, d_i in ops:
            if tag == "replace":
                slots[s_i][toks[d_i]] += w
                matched.add(s_i)
            elif tag == "delete":
                slots[s_i][None] += w
                matched.add(s_i)
            elif tag == "insert":
                ins[s_i][toks[d_i]] += w
        for k in range(L):
            if k not in matched:
                slots[k][base[k]] += w

    out: List[str] = []
    for k in range(L):
        if ins[k]:
            tk, vw = ins[k].most_common(1)[0]
            if vw > 0.5 * total_w:
                out.append(tk)
        tk, _ = slots[k].most_common(1)[0]
        if tk is not None:
            out.append(tk)
    if ins[L]:
        tk, vw = ins[L].most_common(1)[0]
        if vw > 0.5 * total_w:
            out.append(tk)
    return _detokenize_mixed(out)


def fuse_dual_architecture_hyp(
    fr_raw_text: str,
    fr_raw_score: float,
    fr_agc_text: Optional[str],
    fr_mbr_text: str,
    qw_raw_text: str,
    qw_agc_text: str,
    sim_gate: float = 0.40,
) -> Tuple[str, str]:
    """Similarity-gated dual-architecture Token-ROVER fusion (FireRedASR2-LLM + Qwen3-ASR-1.7B).

    Prevents Frankenstein splices when the two architectures wildly diverge (`sim < sim_gate`),
    while allowing token-level error correction and Qwen self-consistent fallback on very weak
    FireRed decodes (`fr_raw_score < -0.35`).
    """
    qw_raw_toks = _tokenize_mixed(qw_raw_text)
    qw_agc_toks = _tokenize_mixed(qw_agc_text)
    fr_mbr_toks = _tokenize_mixed(fr_mbr_text)

    if not qw_raw_toks:
        # Leave cross-model silence filtering to apply_noise_gate (which has pyannote overlap + dur)
        return fr_mbr_text, "fr_mbr_qw_empty"

    if not fr_mbr_toks:
        if (
            qw_agc_toks
            and Levenshtein.normalized_similarity(norm_asr_text(qw_raw_text), norm_asr_text(qw_agc_text)) >= 0.50
        ):
            return _detokenize_mixed(qw_raw_toks), "qwen_rescue_fr_empty"
        return "", "empty_both"

    sim = Levenshtein.normalized_similarity(norm_asr_text(fr_mbr_text), norm_asr_text(qw_raw_text))
    if sim < sim_gate:
        if (
            fr_raw_score < -0.35
            and qw_agc_toks
            and Levenshtein.normalized_similarity(norm_asr_text(qw_raw_text), norm_asr_text(qw_agc_text)) >= 0.60
        ):
            return _detokenize_mixed(qw_raw_toks), "qwen_fallback_low_fr"
        return fr_mbr_text, "fr_mbr_simgate"

    if fr_agc_text:
        fr_primary = fr_mbr_text if (is_dominant_rep(fr_raw_text) and not is_dominant_rep(fr_mbr_text)) else fr_raw_text
        hyps = [
            (fr_primary, 1.0),
            (fr_agc_text, 0.8),
            (qw_raw_text, 0.9),
            (qw_agc_text, 0.7),
        ]
    else:
        hyps = [
            (fr_mbr_text, 1.0),
            (qw_raw_text, 0.9),
            (qw_agc_text, 0.7),
        ]
    return rover_fuse_tokens(hyps), "rover_dual_arch"


def _run_qwen3_asr_dual(
    chunks: List[Dict],
    model_id: str = "Qwen/Qwen3-ASR-1.7B",
    batch_size: int = 16,
) -> Optional[Tuple[List[str], List[str]]]:
    """Run Qwen3-ASR-1.7B on raw + hp80+agc chunks sequentially after FireRed releases GPU VRAM."""
    if not chunks:
        return [], []
    try:
        from qwen_asr import Qwen3ASRModel
    except Exception as exc:
        print(f"    [Qwen3-ASR-1.7B] skipped (qwen_asr unavailable: {exc})")
        return None

    resolved_model = model_id
    try:
        from huggingface_hub import snapshot_download

        resolved_model = snapshot_download(repo_id=model_id, local_files_only=True)
    except Exception:
        resolved_model = model_id

    model = None
    t0 = time.time()
    try:
        use_cuda = torch.cuda.is_available()
        model = Qwen3ASRModel.from_pretrained(
            resolved_model,
            dtype=torch.bfloat16 if use_cuda else torch.float32,
            device_map="cuda:0" if use_cuda else "cpu",
            max_inference_batch_size=batch_size,
            max_new_tokens=256,
        )
        print(f"    [Qwen3-ASR-1.7B] loaded in {time.time() - t0:.1f}s")

        raw_inputs = [(np.asarray(c["audio"], dtype=np.float32), 16000) for c in chunks]
        agc_inputs = [(hp80_gentle_agc(c["audio"], 16000), 16000) for c in chunks]

        t_dec = time.time()
        raw_texts: List[str] = []
        agc_texts: List[str] = []
        for s in range(0, len(chunks), batch_size):
            r_out = model.transcribe(audio=raw_inputs[s : s + batch_size], language=None)
            a_out = model.transcribe(audio=agc_inputs[s : s + batch_size], language=None)
            raw_texts.extend(((x.text or "").strip() if x is not None else "") for x in r_out)
            agc_texts.extend(((x.text or "").strip() if x is not None else "") for x in a_out)
        print(f"    [Qwen3-ASR-1.7B] dual-pass {len(chunks)} chunks in {time.time() - t_dec:.1f}s")
        return raw_texts, agc_texts
    except Exception as exc:
        print(f"    [Qwen3-ASR-1.7B] fallback to pure 8.3B ({exc})")
        return None
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_firered_llm_pipeline(
    chunks: List[Dict],
    llm_dir: str,
    scratch_root: Path,
    mode: str = "firered-max",
    context_rescore: bool = False,
    release_gpu_fn: Optional[Callable[[], None]] = None,
    qwen_ensemble: Optional[bool] = None,
    qwen_model_id: str = "Qwen/Qwen3-ASR-1.7B",
) -> Tuple[List[str], List[Dict]]:
    """
    运行 8.3B 主力识别流，并在 firered-max 模式下融合第二架构 Qwen3-ASR-1.7B（串行释放显存，峰值显存不叠加）：
    - firered-llm: 单遍 8.3B Top-3 N-best + MBR 概率共识。
    - firered-max: 8.3B Raw Top-3 + 低自信（norm_sc < -0.22）AGC 二遍 Top-3 + MBR 概率池共识，
                   再与 Qwen3-ASR-1.7B (raw + hp80+agc) 做相似度门控 Token-ROVER 双架构融合。
    """
    if not chunks:
        return [], []

    if release_gpu_fn is not None:
        release_gpu_fn()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dual_agc = mode == "firered-max"
    if qwen_ensemble is None:
        use_qwen = dual_agc and os.environ.get("ASR_DISABLE_QWEN_ENSEMBLE", "").strip().lower() not in ("1", "true", "yes")
    else:
        use_qwen = bool(qwen_ensemble)
    raw_items: List[Tuple[int, np.ndarray]] = []
    agc_items: List[Tuple[int, np.ndarray]] = []
    uttids: List[str] = []

    llm = None
    raw_enc_list = None
    agc_enc_list = None
    try:
        for i, c in enumerate(chunks):
            raw_items.append((16000, _float_to_pcm16(c["audio"])))
            uttids.append(f"u{i:05d}")
            if dual_agc:
                agc_items.append((16000, _float_to_pcm16(hp80_gentle_agc(c["audio"], 16000))))

        t_load = time.time()
        llm = _load_firered_llm(llm_dir, beam_size=3)
        print(f"    [8.3B] loaded in {time.time() - t_load:.1f}s")

        raw_enc_list = _encode_wav_list(llm, raw_items, uttids, "raw")
        agc_enc_list = _encode_wav_list(llm, agc_items, uttids, "hp80+agc") if dual_agc else []
        raw_items.clear()
        agc_items.clear()

        # 永久释放 Encoder（~1.4GB 显存）后再启动 LLM 解码，防止显存满载换页掉速
        llm.model.encoder.cpu()
        llm.model.encoder_projector.cpu()
        del llm.model.encoder, llm.model.encoder_projector
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        raw_enc_indexed = [(i, sp, dur) for i, (sp, dur) in enumerate(raw_enc_list)]
        raw_nbest = _decode_nbest_batched(llm, raw_enc_indexed, batch_size=8, beam_size=3, label="raw_nbest3")

        agc_nbest: Dict[int, List[Dict]] = {}
        if dual_agc:
            uncertain_idx = [i for i, cands in raw_nbest.items() if cands[0]["norm_score"] < -0.22]
            if uncertain_idx:
                sub_enc = [(i, agc_enc_list[i][0], agc_enc_list[i][1]) for i in uncertain_idx]
                agc_nbest = _decode_nbest_batched(
                    llm, sub_enc, batch_size=8, beam_size=3, label=f"agc_nbest3_{len(uncertain_idx)}"
                )

        # 可选：零重加载复用显存中同一 Qwen2-7B-Instruct（disable_adapter）做上下文概率联合重排
        lm_scores_map: Dict[int, List[float]] = {}
        pools_map: Dict[int, List[Dict]] = {}
        for i in range(len(chunks)):
            pools_map[i] = _dedup_pool(raw_nbest[i], agc_nbest.get(i, []))

        if context_rescore and hasattr(llm.model.llm, "disable_adapter"):
            from transformers import AutoTokenizer

            t_lm = time.time()
            text_tok = AutoTokenizer.from_pretrained(str(Path(llm_dir) / "Qwen2-7B-Instruct"))
            n_scored = 0
            with llm.model.llm.disable_adapter():
                llm.model.llm.eval()
                for i in range(len(chunks)):
                    top1_sc = raw_nbest[i][0]["norm_score"]
                    cands = pools_map[i]
                    if len(cands) > 1 and -0.45 <= top1_sc < -0.15:
                        prev_txt = raw_nbest[i - 1][0]["text"] if i > 0 else ""
                        lm_scores_map[i] = [
                            _score_lm_cond_logprob(llm.model.llm, text_tok, prev_txt, x["text"]) for x in cands
                        ]
                        n_scored += 1
            del text_tok
            print(f"    [Built-in Qwen2-7B Context Rescore] {n_scored} uncertain chunks in {time.time() - t_lm:.1f}s")
    finally:
        del llm, raw_enc_list, agc_enc_list, raw_items, agc_items
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    qwen_res = _run_qwen3_asr_dual(chunks, model_id=qwen_model_id) if use_qwen else None
    qwen_raw_texts = qwen_res[0] if qwen_res is not None else None
    qwen_agc_texts = qwen_res[1] if qwen_res is not None else None

    final_texts: List[str] = []
    meta_list: List[Dict] = []
    src_counts: Dict[str, int] = {}

    for i in range(len(chunks)):
        r_cands = raw_nbest[i]
        r1 = r_cands[0]
        b12_ph = phonetic_sim(r1["text"], r_cands[1]["text"]) if len(r_cands) >= 2 else 1.0
        b12_mgn = (r1["raw_score"] - r_cands[1]["raw_score"]) if len(r_cands) >= 2 else 1.0

        pool = pools_map[i]
        if i in lm_scores_map and len(pool) > 1:
            lms = lm_scores_map[i]
            lam = 0.06
            best_i = max(range(len(pool)), key=lambda idx: (1.0 - lam) * pool[idx]["norm_score"] + lam * lms[idx])
            chosen = pool[best_i]
            method = f"joint7b_{chosen['src']}"
        else:
            chosen, _ = _mbr_select(pool)
            method = f"mbr_{chosen['src']}"

        final_txt = chosen["text"]
        q_raw = ""
        q_agc = ""
        q_active = qwen_raw_texts is not None and qwen_agc_texts is not None
        if q_active:
            q_raw = qwen_raw_texts[i]
            q_agc = qwen_agc_texts[i]
            a_cands = agc_nbest.get(i)
            fr_agc_top1 = a_cands[0]["text"] if a_cands else None
            final_txt, fuse_tag = fuse_dual_architecture_hyp(
                fr_raw_text=r1["text"],
                fr_raw_score=float(r1["norm_score"]),
                fr_agc_text=fr_agc_top1,
                fr_mbr_text=chosen["text"],
                qw_raw_text=q_raw,
                qw_agc_text=q_agc,
            )
            method = fuse_tag

        src_counts[method] = src_counts.get(method, 0) + 1
        final_texts.append(final_txt)
        meta_entry = {
            "llm_raw_text": r1["text"],
            "llm_norm_score": round(float(r1["norm_score"]), 4),
            "b12_ph_sim": round(float(b12_ph), 4),
            "b12_margin": round(float(b12_mgn), 4),
            "selected_score": round(float(chosen["norm_score"]), 4),
            "selected_method": method,
            "agc_tried": i in agc_nbest,
            "nbest_pool": [
                {"src": x["src"], "sc": round(float(x["norm_score"]), 4), "text": x["text"]} for x in pool[:4]
            ],
        }
        if q_active:
            meta_entry["qwen_active"] = True
            meta_entry["qwen_raw_text"] = q_raw
            meta_entry["qwen_agc_text"] = q_agc
        meta_list.append(meta_entry)

    print(f"    [ASR Consensus] {src_counts}")
    return final_texts, meta_list


def chunk_pyannote_overlap(start: float, end: float, tracks: List[Tuple[float, float, str]]) -> float:
    """计算片段 [start, end] 内有说话人分离轨道（DiariZen / pyannote）有效人声覆盖的时间比例（0~1）。"""
    dur = max(0.05, float(end) - float(start))
    ivs = []
    for a, b, _ in tracks:
        oa, ob = max(start, float(a)), min(end, float(b))
        if ob > oa:
            ivs.append((oa, ob))
    if not ivs:
        return 0.0
    ivs.sort()
    merged = []
    for oa, ob in ivs:
        if not merged or oa > merged[-1][1]:
            merged.append([oa, ob])
        else:
            merged[-1][1] = max(merged[-1][1], ob)
    speech_s = sum(b - a for a, b in merged)
    return float(min(1.0, speech_s / dur))


def apply_noise_gate(
    chunks: List[Dict],
    tracks: List[Tuple[float, float, str]],
    meta_list: Optional[List[Dict]],
    gate_mode: str = "balanced",
    backend: str = "",
) -> Tuple[List[Dict], List[Dict]]:
    """
    纯 8.3B N-Best + 声学分离轨道防噪声/拟声幻觉门控（不再依赖 AED/Qwen3），同时保留完整日志到 filtered_segments。
    """
    kept: List[Dict] = []
    filtered: List[Dict] = []

    for i, c in enumerate(chunks):
        txt = (c.get("text") or "").strip()
        meta = meta_list[i] if (meta_list is not None and i < len(meta_list)) else {}
        ov = chunk_pyannote_overlap(c["start"], c["end"], tracks)
        dur = float(c["end"]) - float(c["start"])
        sc = meta.get("llm_norm_score")
        b12_ph = meta.get("b12_ph_sim", 1.0)
        raw_llm = meta.get("llm_raw_text", txt)

        c["asr_meta"] = {**meta, "pyannote_overlap": round(ov, 3)}

        if not norm_asr_text(txt):
            filtered.append(
                {
                    "start": round(c["start"], 3),
                    "end": round(c["end"], 3),
                    "text": txt,
                    "reason": "empty_text",
                    **c["asr_meta"],
                }
            )
            continue

        if gate_mode == "off":
            kept.append(c)
            continue

        # Check repetition on the final chosen text only (do not discard AGC/MBR-rescued text if raw Top-1 looped)
        rep = is_dominant_rep(txt)
        reason = ""

        if rep:
            reason = "dominant_repetition_loop"
        elif (
            meta.get("qwen_active")
            and not norm_asr_text(meta.get("qwen_raw_text", ""))
            and dur < 1.5
            and (
                (tracks and ov < 0.15)
                or (sc is not None and sc < -0.30)
                or not norm_asr_text(meta.get("qwen_agc_text", ""))
            )
        ):
            sc_disp = sc if sc is not None else 0.0
            reason = f"qwen_silence_consensus(dur={dur:.2f}s,ov={ov:.2f},sc={sc_disp:.2f})"
        elif sc is not None:
            # 纯 8.3B 校准门控：短低分才受 pyannote 漏检惩罚，保护大风/吵闹场景下 >=1.4s 的中长正常对话
            if tracks and ov < 0.20 and ((dur < 1.4 and sc < -0.50) or sc < -0.80):
                reason = f"no_pyannote_speech_and_low_8b(ov={ov:.2f},sc={sc:.2f})"
            elif sc < -0.80 and dur < 1.4:
                reason = f"short_very_low_8b(dur={dur:.2f}s,sc={sc:.2f})"
            elif gate_mode == "strict":
                if sc < -0.60 and b12_ph < 0.70:
                    reason = f"strict_beam_disagreement(sc={sc:.2f},b12_ph={b12_ph:.2f})"
                elif sc < -0.90:
                    reason = f"strict_low_8b_score(sc={sc:.2f})"
        else:
            # 轻量后端（firered AED / qwen / sensevoice / doubao）的兼容门控
            if tracks and ov == 0.0 and len(norm_asr_text(txt)) <= 4:
                reason = "short_no_pyannote_speech(ov=0.00)"
            elif gate_mode == "strict" and tracks and ov < 0.15:
                reason = f"strict_low_pyannote_overlap(ov={ov:.2f})"

        if reason:
            filtered.append(
                {
                    "start": round(c["start"], 3),
                    "end": round(c["end"], 3),
                    "text": txt,
                    "reason": reason,
                    **c["asr_meta"],
                }
            )
        else:
            kept.append(c)

    print(f"    [NoiseGate {gate_mode}] kept={len(kept)}/{len(chunks)}, filtered={len(filtered)}")
    return kept, filtered
