#!/usr/bin/env python3
"""Core unit tests for ASR pipeline, DiariZen reconstruction, Token-ROVER, and ShortEmb."""
from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))


class TestCoreContracts(unittest.TestCase):
    def test_core_modules_compile(self):
        for rel in (
            "run_transcription_v2.py",
            "diarizen_pipeline.py",
            "firered_llm_pipeline.py",
            "postproc_pipeline.py",
            "stage_batch_runner.py",
            "tools/speaker_memory.py",
            "tools/speaker_turn_matcher.py",
            "tools/speaker_review.py",
            "tools/speaker_cli.py",
            "tools/summarize_v2_output.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

    def test_build_turns_does_not_merge_distinct_passersby_or_broadcasts(self):
        import run_transcription_v2 as rtv2

        chunks = [
            {"start": 0.0, "end": 2.0, "raw_speaker": "SPEAKER_00", "text": "hello"},
            {"start": 2.1, "end": 4.0, "raw_speaker": "SPEAKER_00", "text": "world"},
            {"start": 4.2, "end": 6.0, "raw_speaker": "SPEAKER_01", "text": "你好"},
            {"start": 6.1, "end": 8.0, "raw_speaker": "SPEAKER_02", "text": "下一站"},
            {"start": 8.1, "end": 9.5, "raw_speaker": "SPEAKER_03", "text": "准备就餐"},
        ]
        mapping = {
            "SPEAKER_00": "路人",
            "SPEAKER_01": "路人",
            "SPEAKER_02": "广播-地铁",
            "SPEAKER_03": "广播-地铁",
        }
        turns = rtv2.build_turns(chunks, [], mapping, clean=False)
        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[0]["text"], "hello world")
        self.assertEqual(turns[0]["raw_speaker"], "SPEAKER_00")
        self.assertEqual(turns[1]["raw_speaker"], "SPEAKER_01")
        self.assertEqual(turns[2]["raw_speaker"], "SPEAKER_02")
        self.assertEqual(turns[3]["raw_speaker"], "SPEAKER_03")
        self.assertFalse(rtv2.is_person_name("广播-地铁"))
        self.assertFalse(rtv2.is_person_name("广播-餐厅叫号"))
        self.assertTrue(rtv2.is_person_name("张三"))

    def test_numpy_reconstruct_0d_cnt_and_no_double_count(self):
        from diarizen_pipeline import pure_numpy_reconstruct_and_to_tracks

        seg_ml = np.zeros((1, 20, 2), dtype=np.float32)
        seg_ml[0, 5:15, 0] = 0.9
        seg_ml[0, 5:15, 1] = 0.8
        g_map = np.array([[0, 0]], dtype=np.int32)
        tracks = pure_numpy_reconstruct_and_to_tracks(
            seg_ml,
            np.array(1, dtype=np.int8),
            g_map,
            sw_seg=(0.0, 2.0, 3.2),
            sw_cnt=(0.0, 0.1, 0.1),
        )
        self.assertTrue(len(tracks) >= 1)
        for s, e, spk in tracks:
            self.assertGreater(e, s)
            self.assertEqual(spk, "SPEAKER_00")

    def test_safe_under_root_blocks_path_traversal(self):
        from speaker_turn_matcher import _safe_under_root

        root = REPO_ROOT / "tests"
        self.assertIsNotNone(_safe_under_root(root, "test_pipeline_core.py"))
        self.assertIsNone(_safe_under_root(root, "../../etc/passwd"))
        self.assertIsNone(_safe_under_root(root, "../run_transcription_v2.py"))


class TestDualArchRoverAndShortEmb(unittest.TestCase):
    def test_rover_fuse_tokens_mixed_zh_en_and_voting(self):
        from firered_llm_pipeline import fuse_dual_architecture_hyp, rover_fuse_tokens

        fused = rover_fuse_tokens([
            ("我买了iPhone 16错字", 1.0),
            ("我买了iPhone 16不错", 0.8),
            ("我买了iPhone 16不错", 0.9),
            ("我买了iPhone 16不错", 0.7),
        ])
        self.assertEqual(fused, "我买了iPhone 16不错")

        txt_sg, tag_sg = fuse_dual_architecture_hyp(
            fr_raw_text="别乱动啊",
            fr_raw_score=-0.20,
            fr_agc_text=None,
            fr_mbr_text="别乱动啊",
            qw_raw_text="扫一扫付款",
            qw_agc_text="扫一扫付款",
        )
        self.assertEqual(txt_sg, "别乱动啊")
        self.assertEqual(tag_sg, "fr_mbr_simgate")

        txt_fb, tag_fb = fuse_dual_architecture_hyp(
            fr_raw_text="乱七八糟",
            fr_raw_score=-0.50,
            fr_agc_text="乱七八糟",
            fr_mbr_text="乱七八糟",
            qw_raw_text="你好，请问洗手间在哪？",
            qw_agc_text="你好，请问洗手间在哪",
        )
        self.assertEqual(txt_fb, "你好请问洗手间在哪")
        self.assertEqual(tag_fb, "qwen_fallback_low_fr")

    def test_cross_model_silence_gate(self):
        from firered_llm_pipeline import apply_noise_gate

        chunks = [
            {"start": 0.0, "end": 1.0, "text": "嗯嗯"},
            {"start": 2.0, "end": 4.2, "text": "这个挺好的"},
            {"start": 5.0, "end": 6.0, "text": "啊"},
        ]
        tracks = [(2.0, 4.2, "SPEAKER_00")]
        metas = [
            {"llm_norm_score": -0.25, "qwen_active": True, "qwen_raw_text": "", "qwen_agc_text": ""},
            {"llm_norm_score": -0.25, "qwen_active": True, "qwen_raw_text": "", "qwen_agc_text": ""},
            {"llm_norm_score": -0.25, "qwen_active": False},
        ]
        kept, filtered = apply_noise_gate(chunks, tracks, metas, gate_mode="balanced")
        self.assertEqual(len(filtered), 1)
        self.assertTrue(filtered[0]["reason"].startswith("qwen_silence_consensus"))
        self.assertEqual(len(kept), 2)

    def test_short_emb_pass2_dominant_track_rescue_and_zero_fa_guard(self):
        from speaker_turn_matcher import match_dialogue_turns

        def _unit(seed_idx: int, noise: float = 0.0) -> np.ndarray:
            v = np.zeros(192, dtype=np.float32)
            v[seed_idx] = 1.0
            if noise:
                v[(seed_idx + 1) % 192] = noise
            return v / np.linalg.norm(v)

        v_me = _unit(0)
        v_other = _unit(10)
        v_clerk = _unit(20)

        class _FakeMem:
            people = {"我": {}}

            def identify_strict(self, v1, cam_vector=None):
                s = float(v1 @ v_me)
                return ("我", s, 5.0) if s >= 0.70 else (None, s, 0.0)

            def score_with_mode(self, v1, cam_vector=None, use_asnorm=False):
                s = float(v1 @ v_me)
                return {"我": (s * 6.0 if use_asnorm else s)}, {}

        mem = _FakeMem()
        turns = [
            {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00", "raw_speaker": "SPEAKER_00", "text": "今天天气不错"},
            {"start": 8.0, "end": 8.6, "speaker": "SPEAKER_00", "raw_speaker": "SPEAKER_00", "text": "对呀"},
            {"start": 12.0, "end": 12.6, "speaker": "SPEAKER_00", "raw_speaker": "SPEAKER_00", "text": "您好"},
            {"start": 16.0, "end": 16.6, "speaker": "SPEAKER_01", "raw_speaker": "SPEAKER_01", "text": "嗯"},
            {"start": 20.0, "end": 20.6, "speaker": "SPEAKER_00", "raw_speaker": "SPEAKER_00", "text": "请稍等"},
        ]
        v_mixed_clerk = (0.55 * v_me + 0.85 * v_clerk).astype(np.float32)
        v_mixed_clerk /= np.linalg.norm(v_mixed_clerk)
        e1 = {0: v_me, 1: v_me, 2: v_other, 3: v_me, 4: v_mixed_clerk}
        e2 = {i: None for i in range(5)}
        durs = {0: 4.0, 1: 0.6, 2: 0.6, 3: 0.6, 4: 0.6}
        clerk_mat = np.stack([v_clerk])

        new_turns, meta_by_new_idx, stats = match_dialogue_turns(
            turns, mem, e1, e2, dur_by_idx=durs, clerk_mat=clerk_mat
        )
        self.assertEqual([t["speaker"] for t in new_turns], ["我", "我", "路人", "路人", "路人"])
        self.assertEqual(stats["short_emb_rescued"], 1)
        self.assertIn(0, meta_by_new_idx)
        for short_i in (1, 2, 3, 4):
            self.assertNotIn(short_i, meta_by_new_idx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
