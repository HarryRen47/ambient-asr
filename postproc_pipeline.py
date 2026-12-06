# -*- coding: utf-8 -*-
"""
ASR 文本后处理流水线（经过 clean_gold_v2 25窗/183段 实证验证的最优组合）：
1. CT-Transformer 标点恢复（iic/punc_ct-transformer_cn-en-common-vocab471067-large）：零字错损，带标点综合 CER 下降 2.3%~4.4%。
2. 8.3B N-Best + 全文上下文大模型同音补丁（Qwen3-8B-FP8）：
   仅输出核心片段同音相似度 >= 0.65 且 >= 2 字的最小 JSON 补丁，绝不重写或删减口语语气词。
3. 安全中文逆文本规范化（Safe ITN）：将 十五号线/二十分钟/六十六次/二零二六年/三位数以上幺零编号 转为阿拉伯数字，
   避开“一二三四五六”“七八桌”“十分”等歧义口语表达。
"""
import gc
import importlib.machinery
import json
import re
import sys
import time
import types
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from pypinyin import Style, pinyin
from rapidfuzz.distance import Levenshtein


DEFAULT_CT_PUNC_LOCAL = str(
    Path.home()
    / ".cache"
    / "modelscope"
    / "models"
    / "iic--punc_ct-transformer_cn-en-common-vocab471067-large"
    / "snapshots"
    / "master"
)
DEFAULT_CT_PUNC_ID = "iic/punc_ct-transformer_cn-en-common-vocab471067-large"

POST_LLM_MODELS = {
    "qwen3-8b-fp8": "Qwen/Qwen3-8B-FP8",
}

DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")
PRONOUN_MAP = str.maketrans("她它", "他他")
CN_DIGITS = {
    "零": 0, "〇": 0, "幺": 1, "一": 1, "二": 2, "两": 2,
    "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _norm_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "").translate(DIGIT_MAP).translate(PRONOUN_MAP)
    return "".join(ch.lower() for ch in t if not unicodedata.category(ch).startswith(("P", "S", "Z", "C")))


def _to_ph_loose(t: str) -> str:
    """支持前后鼻音、平翘舌、h/f、n/l 模糊的拼音序列，用于同音补丁安全护栏。"""
    t = unicodedata.normalize("NFKC", t or "").lower()
    out = []
    for tok in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", t):
        if re.match(r"[\u4e00-\u9fff]+", tok):
            pys = []
            for p in pinyin(tok, style=Style.NORMAL, heteronym=False):
                s = p[0]
                if s.startswith("n") and not s.startswith("ng"):
                    s = "l" + s[1:]
                s = (
                    s.replace("zh", "z")
                    .replace("ch", "c")
                    .replace("sh", "s")
                    .replace("ing", "in")
                    .replace("ang", "an")
                    .replace("eng", "en")
                    .replace("hu", "fu")
                )
                pys.append(s)
            out.append(" ".join(pys))
        else:
            out.append(tok)
    return " ".join(out)


def core_diff_ph_sim(old: str, new: str) -> float:
    """剥除前后相同前缀后缀后，仅计算真实改写核心片段的宽松拼音相似度。"""
    a, b = _norm_text(old), _norm_text(new)
    if not a or not b:
        return 0.0
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    j = 0
    while j < (len(a) - i) and j < (len(b) - i) and a[len(a) - 1 - j] == b[len(b) - 1 - j]:
        j += 1
    ca = a[i : len(a) - j if j else len(a)]
    cb = b[i : len(b) - j if j else len(b)]
    if not ca or not cb:
        return 0.0
    pa, pb = _to_ph_loose(ca), _to_ph_loose(cb)
    return 0.0 if not pa or not pb else float(Levenshtein.normalized_similarity(pa, pb))


def _enable_fp8_fallback_if_needed() -> None:
    """当系统未安装 triton 时提供 PyTorch FP8 线性层兼容回退。"""
    if "triton" in sys.modules:
        return
    try:
        import triton  # noqa: F401
        return
    except ImportError:
        pass
    orig_compile = torch.compile
    torch.compile = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
    t_mod = types.ModuleType("triton")
    t_mod.__spec__ = importlib.machinery.ModuleSpec("triton", None)
    t_mod.__version__ = "3.0.0"
    t_mod.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
    t_mod.cdiv = lambda a, b: (a + b - 1) // b
    tl_mod = types.ModuleType("triton.language")
    tl_mod.__spec__ = importlib.machinery.ModuleSpec("triton.language", None)
    tl_mod.constexpr = int
    t_mod.language = tl_mod
    sys.modules["triton"] = t_mod
    sys.modules["triton.language"] = tl_mod
    from transformers.integrations import finegrained_fp8 as _ffp8
    torch.compile = orig_compile

    def _pt_fp8_forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.weight.element_size() > 1:
            return F.linear(input, self.weight, self.bias)
        bs0, bs1 = self.block_size
        oc, ic = self.out_features, self.in_features
        s0, s1 = self.weight_scale_inv.shape
        if oc == s0 * bs0 and ic == s1 * bs1:
            w = (
                self.weight.to(input.dtype).view(s0, bs0, s1, bs1)
                * self.weight_scale_inv.to(input.dtype)[:, None, :, None]
            ).reshape(oc, ic)
        else:
            scale = (
                self.weight_scale_inv.to(input.dtype)
                .repeat_interleave(bs0, dim=0)
                .repeat_interleave(bs1, dim=1)[:oc, :ic]
            )
            w = self.weight.to(input.dtype) * scale
        return F.linear(input, w, self.bias)

    _ffp8.FP8Linear.forward = _pt_fp8_forward


def _resolve_ct_punc_spec() -> str:
    cand = Path(DEFAULT_CT_PUNC_LOCAL)
    if cand.exists() and (cand / "config.yaml").exists():
        return str(cand)
    return DEFAULT_CT_PUNC_ID


def restore_punctuation_ct(chunks: List[Dict], device: str = "cuda:0") -> int:
    """使用 CT-Transformer 为保留切片恢复中文/英文标点（不修改文字内容）。"""
    if not chunks:
        return 0
    from funasr import AutoModel

    model_spec = _resolve_ct_punc_spec()
    t0 = time.time()
    try:
        punc_model = AutoModel(model=model_spec, device=device, disable_update=True, disable_pbar=True)
    except Exception:
        punc_model = AutoModel(model=model_spec, device="cpu", disable_update=True, disable_pbar=True)
    changed = 0
    try:
        for c in chunks:
            txt = (c.get("text") or "").strip()
            if not txt:
                continue
            out = punc_model.generate(input=txt)
            p_txt = (out[0].get("text") if out else txt) or txt
            p_txt = p_txt.strip()
            if p_txt != txt:
                c.setdefault("asr_meta", {})["raw_mbr_text"] = txt
                c["text"] = p_txt
                changed += 1
    finally:
        del punc_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"    [Postproc CT-Transformer] {changed}/{len(chunks)} chunks punctuated in {time.time() - t0:.1f}s")
    return changed


_UNIT_VALS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def _parse_cn_structured(s: str) -> Optional[str]:
    """Parse structured Chinese numerals (>=10) safely.

    Rejects approximate ranges with consecutive non-zero digits (e.g. '二三十', '十五六',
    '七八十', '三四百'), supports '零' and '万', and handles colloquial trailing-digit
    shorthand ('一百五' -> 150, '两千五' -> 2500, '一万二' -> 12000) while preserving
    explicit-zero forms ('一百零五' -> 105, '两千零五' -> 2005).
    """
    if not s or s in ("十分", "十二分", "十万", "百万", "千万"):
        return None
    if not any(u in s for u in _UNIT_VALS):
        return None
    if s[0] in ("零", "〇") or s[-1] in ("零", "〇"):
        return None

    # Reject consecutive non-zero digits (approximate ranges like 二三十, 十五六, 七八十, 三四)
    prev_is_nz_digit = False
    prev_is_zero = False
    for ch in s:
        if ch in ("零", "〇"):
            if prev_is_zero:
                return None
            prev_is_zero = True
            prev_is_nz_digit = False
        elif ch in CN_DIGITS and ch != "幺":
            if prev_is_nz_digit:
                return None
            prev_is_nz_digit = True
            prev_is_zero = False
        elif ch in _UNIT_VALS:
            prev_is_nz_digit = False
            prev_is_zero = False
        else:
            return None

    # Parse sections split by 万 (at most one 万)
    if s.count("万") > 1:
        return None

    def _parse_under_wan(part: str, prev_unit_hint: int = 0) -> Optional[int]:
        if not part:
            return 0
        total = 0
        cur: Optional[int] = None
        last_unit = prev_unit_hint
        had_zero = False
        min_unit_seen = 100000
        for ch in part:
            if ch in ("零", "〇"):
                had_zero = True
                cur = None
                continue
            if ch in CN_DIGITS and ch != "幺":
                cur = CN_DIGITS[ch]
                continue
            uval = _UNIT_VALS.get(ch)
            if uval is None or uval >= 10000:
                return None
            # Reject non-descending units (e.g. '十百')
            if uval >= min_unit_seen:
                return None
            min_unit_seen = uval
            if cur is None:
                if uval == 10 and total == 0 and not had_zero:
                    digit = 1
                else:
                    return None
            else:
                digit = cur
            total += digit * uval
            cur = None
            last_unit = uval
            had_zero = False

        if cur is not None:
            # Colloquial shorthand: 一百五 -> 150, 两千五 -> 2500, 一万二 -> 12000
            if not had_zero and last_unit >= 100:
                total += cur * (last_unit // 10)
            else:
                total += cur
        return total

    if "万" in s:
        hi_s, lo_s = s.split("万", 1)
        if not hi_s:
            return None
        if hi_s in CN_DIGITS and hi_s not in ("零", "〇", "幺"):
            hi_val = CN_DIGITS[hi_s]
        else:
            hi_val = _parse_under_wan(hi_s)
        if hi_val is None or hi_val == 0:
            return None
        if lo_s:
            # e.g. 一万零五百 or 一万二
            lo_val = _parse_under_wan(lo_s, prev_unit_hint=10000)
            if lo_val is None:
                return None
            total = hi_val * 10000 + lo_val
        else:
            total = hi_val * 10000
    else:
        val = _parse_under_wan(s)
        if val is None:
            return None
        total = val

    return str(total) if total >= 10 else None


def _parse_cn_number_any(s: str) -> Optional[str]:
    """Parse either a single Chinese digit or structured number (used after 百分之)."""
    if s in CN_DIGITS and s != "幺":
        return str(CN_DIGITS[s])
    return _parse_cn_structured(s)


def apply_safe_itn(text: str) -> str:
    """确定性安全中文逆文本规范化（Safe ITN），转换无歧义口语数字同时保护“二三十/十五六/七八桌/十分/一二三四五六”。"""
    if not text:
        return text

    def _rep_pct(m):
        int_s, dec_s = m.group(1), m.group(2)
        iv = _parse_cn_number_any(int_s)
        if iv is None:
            return m.group(0)
        if dec_s:
            dv = "".join(str(CN_DIGITS[c]) for c in dec_s)
            return f"{iv}.{dv}%"
        return f"{iv}%"

    t = re.sub(
        r"百分之([零一二两三四五六七八九十百]{1,6})(?:点([零一二三四五六七八九]{1,4}))?",
        _rep_pct,
        text,
    )
    t = re.sub(
        r"([一二][零〇][零〇一二三四五六七八九]{2}|一九[零〇一二三四五六七八九]{2})年",
        lambda m: "".join(str(CN_DIGITS[c]) for c in m.group(1)) + "年",
        t,
    )
    t = re.sub(
        r"[零〇幺一二三四五六七八九]{3,12}",
        lambda m: (
            "".join(str(CN_DIGITS[c]) for c in m.group(0))
            if any(x in m.group(0) for x in ("幺", "零", "〇"))
            else m.group(0)
        ),
        t,
    )

    def _rep_struct(m):
        full, num_s, suffix = m.group(0), m.group(1), m.group(2)
        if full in ("十分", "十二分"):
            return full
        parsed = _parse_cn_structured(num_s)
        return (parsed + suffix) if parsed else full

    # Single '十' only before explicit structured units (e.g. 十号线 -> 10号线)
    t = re.sub(
        r"(?<![零〇一二两三四五六七八九十百千万])(十)(号线|号楼|层|分钟|小时|秒|公里|米|块|元|岁|度|斤|克|次|桌|%)",
        lambda m: "10" + m.group(2),
        t,
    )
    # Multi-character structured numerals (with 零/万 support; guard against leading digit of a range)
    t = re.sub(
        r"(?<![零〇一二两三四五六七八九])([零〇一二三四五六七八九十两百千万]{2,8})"
        r"(号线|号楼|号|楼|层|块|元|岁|分钟|小时|秒|公里|米|度|斤|克|次|桌|个人|天|周|月|年|%|$|(?=[，。？！、呢啊吗吧啦的]))",
        _rep_struct,
        t,
    )
    return t


def _resolve_ms_local(spec: str) -> Optional[str]:
    if Path(spec).exists():
        return spec
    try:
        from modelscope.hub.snapshot_download import snapshot_download
        return snapshot_download(spec, local_files_only=True)
    except Exception:
        return None


def _parse_json_patches(raw: str) -> List[Dict]:
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def apply_llm_nbest_context_patches(
    chunks: List[Dict],
    llm_choice: str = "qwen3-8b-fp8",
    device: str = "cuda:0",
    window_size: int = 14,
    min_core_ph: float = 0.65,
) -> List[Dict]:
    """
    利用开源非 Qwen2 大模型 + 8.3B 置信度与 N-Best 备选词，按对话窗口输出极小 JSON 同音补丁。
    受核心差异拼音护栏（>=0.65）、短语长度（2~10字）与无标点跨句约束保护，绝不破坏原口语措辞。
    """
    if not chunks or llm_choice == "off":
        return []
    spec = POST_LLM_MODELS.get(llm_choice, llm_choice)
    model_path = _resolve_ms_local(spec)
    if not model_path:
        print(f"    [Postproc LLM] local model not found for {spec}, skipped")
        return []

    if "fp8" in llm_choice.lower() or "fp8" in spec.lower():
        _enable_fp8_fallback_if_needed()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto", device_map=device, trust_remote_code=True)
    model.eval()

    applied_all: List[Dict] = []
    try:
        for start_i in range(0, len(chunks), window_size):
            win = chunks[start_i : start_i + window_size]
            lines = []
            idx_map = {}
            for local_i, c in enumerate(win):
                idx_map[local_i] = c
                txt = (c.get("text") or "").strip()
                meta = c.get("asr_meta") or {}
                sc = meta.get("llm_norm_score")
                flag = "低把握" if (sc is not None and float(sc) < -0.25) else "高把握"
                alts = []
                txt_n = _norm_text(txt)
                for item in meta.get("nbest_pool") or []:
                    cand = (item.get("text") or "").strip()
                    if _norm_text(cand) and _norm_text(cand) != txt_n and cand not in alts:
                        alts.append(cand)
                spk_tag = c.get("speaker") or c.get("raw_speaker") or ""
                spk_prefix = f"[{spk_tag}]" if spk_tag else ""
                if flag == "低把握" and alts:
                    lines.append(f"[{local_i}]{spk_prefix}({flag}, 备选:{' / '.join(alts[:3])}) {txt}")
                else:
                    lines.append(f"[{local_i}]{spk_prefix}({flag}) {txt}")

            prompt = (
                "下面是一段连续对话的语音识别草稿（带段落编号、说话人、高低把握标签，以及低把握句的声音备选识别结果）。\n"
                "请你结合整场对话上下文与备选读音线索，只找出**确定听错的同音/近音错字或明显固定搭配错误**（含公共广播用语；拿不准或缺乏上下文支撑时，绝不杜撰地名、人名或数字编号），"
                "输出严格JSON数组 `[{\"id\": 编号整数, \"old\": \"原文里的错词\", \"new\": \"更正后的词\"}]`。\n"
                "铁律：1.保留真实口语语气词，绝不删减或改写句式；2.old必须是该行原文中确切存在的字符串；"
                "3.拿不准宁可不改，全部没错输出 `[]`；4.只输出JSON。\n\n"
                + "\n".join(lines)
            )
            msgs = [{"role": "user", "content": prompt}]
            kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
            try:
                chat_txt = tok.apply_chat_template(msgs, **kw)
            except TypeError:
                kw.pop("enable_thinking", None)
                chat_txt = tok.apply_chat_template(msgs, **kw)

            inp = tok([chat_txt], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=384, do_sample=False, temperature=None, top_p=None, top_k=None
                )
            ans = tok.decode(out[0][inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
            ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.S).strip()

            for p in _parse_json_patches(ans):
                if not isinstance(p, dict):
                    continue
                lid = p.get("id")
                old = str(p.get("old") or "").strip()
                new = str(p.get("new") or "").strip()
                if lid not in idx_map or not old or not new or old == new:
                    continue
                cur = idx_map[lid].get("text") or ""
                old_n, new_n = _norm_text(old), _norm_text(new)
                if (
                    old not in cur
                    or len(old_n) < 2
                    or len(old_n) > 10
                    or re.search(r"[，。？！,\.\?!]", old)
                    or abs(len(old_n) - len(new_n)) > 2
                ):
                    continue
                cph = core_diff_ph_sim(old, new)
                if cph < min_core_ph:
                    continue
                c = idx_map[lid]
                c.setdefault("asr_meta", {}).setdefault("pre_llm_patch_text", cur)
                c["text"] = cur.replace(old, new)
                applied_all.append(
                    {
                        "start": round(float(c["start"]), 2),
                        "end": round(float(c["end"]), 2),
                        "old": old,
                        "new": new,
                        "core_ph": round(cph, 2),
                    }
                )
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"    [Postproc {llm_choice}] {len(applied_all)} context homophone patches in {time.time() - t0:.1f}s")
    return applied_all


def run_postprocess(
    chunks: List[Dict],
    punc: bool = True,
    itn: bool = True,
    post_llm: str = "qwen3-8b-fp8",
    device: str = "cuda:0",
    release_gpu_fn=None,
) -> Dict:
    """运行经过实验验证的三段式后处理：CT-Transformer 标点 -> N-Best 上下文最小补丁 -> Safe ITN。"""
    t0 = time.time()
    punc_count = 0
    if punc and chunks:
        punc_count = restore_punctuation_ct(chunks, device=device)

    patches: List[Dict] = []
    if post_llm and post_llm != "off" and chunks:
        if callable(release_gpu_fn):
            release_gpu_fn()
        patches = apply_llm_nbest_context_patches(chunks, llm_choice=post_llm, device=device)

    itn_count = 0
    if itn and chunks:
        for c in chunks:
            before = c.get("text") or ""
            after = apply_safe_itn(before)
            if after != before:
                c["text"] = after
                itn_count += 1
        print(f"    [Postproc Safe-ITN] normalized numbers in {itn_count}/{len(chunks)} chunks")

    return {
        "punc": bool(punc),
        "punc_chunks": punc_count,
        "post_llm": post_llm,
        "llm_patches": patches,
        "itn": bool(itn),
        "itn_chunks": itn_count,
        "elapsed_s": round(time.time() - t0, 2),
    }
