#!/usr/bin/env python3
"""Unit tests for SpeakerMemory v3 (dual embedding, Clean-Cohort AS-Norm, Must-Not-Link global clustering)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))
from speaker_memory import SpeakerMemory, cluster_global_unknowns
from speaker_turn_matcher import (
    classify_broadcast,
    discover_candidates_on_disk,
    enroll_or_relabel_discrete,
    ingest_phone_overrides,
    match_dialogue_turns,
    rebuild_speaker_mapping_from_turns,
    search_discrete_pool,
    upsert_session_review_queues,
)


def _unit_vec(seed: int, dim: int = 192) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class SpeakerMemoryV3Tests(unittest.TestCase):
    def test_dual_embedding_save_load_and_identify(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = SpeakerMemory(tmp)
            e1_a, e2_a = _unit_vec(1), _unit_vec(2)
            e1_b, e2_b = _unit_vec(3), _unit_vec(4)
            self.assertTrue(mem.add("我", e1_a, session="s1", duration=10.0, cam_vector=e2_a))
            self.assertTrue(mem.add("同伴", e1_b, session="s1", duration=10.0, cam_vector=e2_b))
            mem.save()

            mem2 = SpeakerMemory(tmp)
            self.assertIn("我__000", mem2.cam_vectors)
            name, score, margin = mem2.identify(e1_a, cam_vector=e2_a)
            self.assertEqual(name, "我")
            self.assertGreater(score, 0.9)
            self.assertGreater(margin, 0.5)

    def test_cohort_asnorm_and_broadcast_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = SpeakerMemory(tmp)
            for s in range(100, 130):
                mem.add("路人", _unit_vec(s), session="s", duration=5.0, cam_vector=_unit_vec(s + 1000))
            self.assertIsNotNone(mem.cohort_e1)
            self.assertGreaterEqual(len(mem.cohort_e1), 25)
            e1_me, e2_me = _unit_vec(1), _unit_vec(2)
            mem.add("我", e1_me, session="s1", duration=12.0, cam_vector=e2_me)
            name, score, _ = mem.identify(e1_me, cam_vector=e2_me)
            self.assertEqual(name, "我")
            # Random stranger must be rejected under AS-Norm
            unk_name, _, _ = mem.identify(_unit_vec(999), cam_vector=_unit_vec(1999))
            self.assertIsNone(unk_name)

    def test_must_not_link_prevents_same_file_merge(self):
        base = _unit_vec(42)
        nodes = [
            {"file_key": "f1", "speaker": "SPEAKER_00", "e1": base, "duration": 20.0, "samples": ["A"]},
            {"file_key": "f1", "speaker": "SPEAKER_01", "e1": base, "duration": 15.0, "samples": ["B"]},
            {"file_key": "f2", "speaker": "SPEAKER_00", "e1": base, "duration": 10.0, "samples": ["C"]},
        ]
        gcs = cluster_global_unknowns(nodes, sim_threshold=0.5)
        self.assertEqual(len(gcs), 2)
        # f1's two speakers must remain in different global clusters despite identical vector!
        f1_cids = [gc["global_id"] for gc in gcs for m in gc["members"] if m["file_key"] == "f1"]
        self.assertEqual(len(set(f1_cids)), 2)

    def test_turn_matcher_broadcast_and_anchor_rescue(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = SpeakerMemory(tmp)
            for s in range(100, 130):
                mem.add("路人", _unit_vec(s), session="c", duration=5.0, cam_vector=_unit_vec(s + 1000))
            v_me1, v_me2 = _unit_vec(1), _unit_vec(2)
            v_unk1, v_unk2 = _unit_vec(777), _unit_vec(1777)
            mem.add("我", v_me1, session="s1", duration=10.0, cam_vector=v_me2)
            # Build slightly shifted anchor turn sharing same raw_speaker track
            v_me1_noisy = _unit_vec(1) * 0.85 + _unit_vec(50) * 0.15
            v_me1_noisy /= np.linalg.norm(v_me1_noisy)
            v_me2_noisy = _unit_vec(2) * 0.85 + _unit_vec(51) * 0.15
            v_me2_noisy /= np.linalg.norm(v_me2_noisy)

            turns = [
                {"speaker": "说话人1", "raw_speaker": "SPEAKER_00", "start": 0.0, "end": 4.0, "text": "列车即将到达中心站。"},
                {"speaker": "说话人1", "raw_speaker": "SPEAKER_01", "start": 5.0, "end": 12.0, "text": "我们待会去吃午饭。"},
                {"speaker": "说话人1", "raw_speaker": "SPEAKER_01", "start": 12.5, "end": 13.0, "text": "嗯"},
                {"speaker": "说话人2", "raw_speaker": "SPEAKER_02", "start": 15.0, "end": 19.0, "text": "请问有需要帮忙的吗？"},
            ]
            e1_by = {0: v_unk1, 1: v_me1_noisy, 3: v_unk1}
            e2_by = {0: v_unk2, 1: v_me2_noisy, 3: v_unk2}
            new_turns, meta, stats = match_dialogue_turns(turns, mem, e1_by, e2_by)
            self.assertEqual(classify_broadcast("前方200米右转"), "广播-导航/车机")
            self.assertEqual(new_turns[0]["speaker"], "广播-地铁")
            self.assertEqual(new_turns[1]["speaker"], "我")
            self.assertEqual(new_turns[2]["speaker"], "我")  # short fragment inherits same-track neighbor
            self.assertEqual(new_turns[3]["speaker"], "路人")  # never falls back to 说话人X
            mapping = rebuild_speaker_mapping_from_turns(new_turns, {"SPEAKER_02": "说话人2"})
            self.assertEqual(mapping["SPEAKER_02"], "路人")
            self.assertEqual(mapping["SPEAKER_01"], "我")

            q_res = upsert_session_review_queues(
                Path(tmp), "s1/a_dialogue.json", "s1", "a", True, new_turns, meta
            )
            self.assertEqual(q_res["added_scores"], 1)
            self.assertEqual(q_res["added_discrete"], 1)

    def test_skill_discrete_discovery_enroll_and_phone_override_ingestion(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_dir = root / "mem"
            final_out = root / "out"
            mem = SpeakerMemory(mem_dir)
            for s in range(100, 125):
                mem.add("路人", _unit_vec(s), session="c", duration=5.0, cam_vector=_unit_vec(s + 1000))
            mem.save()

            # Build 4 sessions sharing one recurring stranger voice + another turn
            v_stranger1, v_stranger2 = _unit_vec(555), _unit_vec(1555)
            v_other1, v_other2 = _unit_vec(666), _unit_vec(1666)
            for si in range(1, 5):
                sdir = final_out / f"S{si}"
                sdir.mkdir(parents=True)
                dlg_path = sdir / f"S{si}_dialogue.json"
                turns = [
                    {"speaker": "路人", "raw_speaker": "SPEAKER_00", "start": 0.0, "end": 10.0, "text": f"讨论项目第{si}次"},
                    {"speaker": "路人", "raw_speaker": "SPEAKER_00", "start": 11.0, "end": 21.0, "text": f"确认细节第{si}段"},
                ]
                dlg_path.write_text(json.dumps({"dialogue": turns}, ensure_ascii=False), encoding="utf-8")
                e1_by = {0: v_stranger1, 1: v_stranger1 if si <= 4 else v_other1}
                e2_by = {0: v_stranger2, 1: v_stranger2 if si <= 4 else v_other2}
                nt, meta, _ = match_dialogue_turns(turns, mem, e1_by, e2_by, dur_by_idx={0: 10.0, 1: 10.0})
                upsert_session_review_queues(mem_dir, f"S{si}/S{si}_dialogue.json", f"S{si}", f"S{si}", True, nt, meta)

            disc = discover_candidates_on_disk(mem_dir, final_out=final_out, update_plan=True)
            self.assertEqual(disc["candidate_count"], 1)
            srch = search_discrete_pool(mem_dir, query_text="项目第1次")
            self.assertTrue(srch["ok"])
            self.assertGreaterEqual(len(srch["matches"]), 8)

            enr = enroll_or_relabel_discrete(mem_dir, final_out, [], "张三", candidate_id="候选声音1")
            self.assertTrue(enr["ok"])
            self.assertEqual(enr["updated_files"], 4)
            self.assertGreater(enr["enrolled_protos"], 0)
            mem_after = SpeakerMemory(mem_dir)
            self.assertIn("张三", mem_after.people)

            # Phone override on S1 reassigns a turn to 路人 cleanly
            ov_res = ingest_phone_overrides(mem_dir, final_out, [
                {"sessionID": "S1", "rawSpeaker": "SPEAKER_00", "start": 0.0, "end": 9.8, "name": "李四"},
            ])
            self.assertEqual(ov_res["applied_turns"], 1)
            s1_turns = json.loads((final_out / "S1" / "S1_dialogue.json").read_text(encoding="utf-8"))["dialogue"]
            self.assertEqual(s1_turns[0]["speaker"], "李四")
            self.assertTrue(s1_turns[0]["manual_override"])


if __name__ == "__main__":
    unittest.main()
