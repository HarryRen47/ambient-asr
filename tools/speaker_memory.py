# -*- coding: utf-8 -*-
"""
Long-term speaker memory v3 (dual ERes2NetV2 + CAM++ prototypes, Clean-Cohort AS-Norm,
Max-Min diversity retention, and Must-Not-Link cross-session global clustering).

Validated ablation conclusions (28-window daily wearable benchmark):
  - Score-level fusion (0.7 * ERes2NetV2 + 0.3 * CAM++) + Clean-Cohort AS-Norm raises
    open-set AUC from 0.6622 -> 0.8344, cuts EER from 36.6% -> 22.4%, and cuts unknown
    false acceptance (UnkFAR) from 38.9% -> 8.0%.
  - Never overwrite DiariZen local tracks with short-segment track-level guesses (which
    worsens confusion from 10.95% -> 11.58%+); instead trust DiariZen local clusters and
    unify/identify at cluster level.
  - Unmatched clusters across files undergo Must-Not-Link constrained average-linkage
    clustering so anonymous speaker labels stay consistent across the day even if skipped.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

DEFAULT_MAX_PROTOTYPES = 54
DEFAULT_MAX_COHORT = 400
DEFAULT_MIN_DURATION = 1.7
DEFAULT_ERES_WEIGHT = 0.7
BROADCAST_NAMES = {"广播", "其他", "路人", "服务员", "UNKNOWN", "unknown", "环境"}


def is_broadcast_or_non_person(name: str) -> bool:
    return (not name) or (name in BROADCAST_NAMES) or name.startswith("广播")


def _norm(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-9 else arr


class SpeakerMemory:
    """Persistent multi-prototype speaker memory with Clean-Cohort AS-Norm."""

    def __init__(self, root: str | Path, max_prototypes: int = DEFAULT_MAX_PROTOTYPES):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "profiles.json"
        self.vec_path = self.root / "vectors.npz"
        self.cohort_path = self.root / "cohort.npz"
        self.max_prototypes = max_prototypes
        self.people: Dict[str, dict] = {}
        self.vectors: Dict[str, np.ndarray] = {}      # key -> ERes2NetV2 (192d)
        self.cam_vectors: Dict[str, np.ndarray] = {}  # key -> CAM++ (192d)
        self.cohort_e1: Optional[np.ndarray] = None
        self.cohort_e2: Optional[np.ndarray] = None
        self._score_cache: Optional[dict] = None
        self.load()

    def _invalidate_cache(self) -> None:
        self._score_cache = None

    # ---------------------------------------------------------------- storage
    def load(self):
        self.people = {}
        self.vectors = {}
        self.cam_vectors = {}
        self.cohort_e1 = None
        self.cohort_e2 = None
        if self.meta_path.exists():
            self.people = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if self.vec_path.exists():
            z = np.load(self.vec_path, allow_pickle=False)
            for k in z.files:
                if k.endswith("__cam"):
                    self.cam_vectors[k[:-5]] = _norm(z[k])
                else:
                    self.vectors[k] = _norm(z[k])
        if self.cohort_path.exists():
            cz = np.load(self.cohort_path, allow_pickle=False)
            if "e1" in cz.files and len(cz["e1"]) > 0:
                self.cohort_e1 = cz["e1"].astype(np.float32)
            if "e2" in cz.files and len(cz["e2"]) > 0:
                self.cohort_e2 = cz["e2"].astype(np.float32)
            if (
                self.cohort_e1 is not None
                and self.cohort_e2 is not None
                and len(self.cohort_e1) != len(self.cohort_e2)
            ):
                n_min = min(len(self.cohort_e1), len(self.cohort_e2))
                self.cohort_e1 = self.cohort_e1[:n_min]
                self.cohort_e2 = self.cohort_e2[:n_min]
        self._invalidate_cache()

    def save(self):
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.people, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.meta_path)

        payload = dict(self.vectors)
        for k, v in self.cam_vectors.items():
            payload[f"{k}__cam"] = v
        tmp_vec = self.root / "vectors.tmp.npz"
        np.savez_compressed(tmp_vec, **payload)
        tmp_vec.replace(self.vec_path)

        if self.cohort_e1 is not None and len(self.cohort_e1) > 0:
            tmp_coh = self.root / "cohort.tmp.npz"
            c_payload = {"e1": self.cohort_e1}
            if self.cohort_e2 is not None and len(self.cohort_e2) == len(self.cohort_e1):
                c_payload["e2"] = self.cohort_e2
            np.savez_compressed(tmp_coh, **c_payload)
            tmp_coh.replace(self.cohort_path)

    # ---------------------------------------------------------------- cohort (impostor background)
    def add_cohort(self, e1: np.ndarray, e2: Optional[np.ndarray] = None) -> bool:
        """Add confirmed unknown/broadcast/passerby embedding into read-only AS-Norm cohort.

        Preserves strict row alignment between cohort_e1 and cohort_e2 so CAM++ AS-Norm
        is never silently disabled by a single e2=None call.
        """
        v1 = _norm(e1)
        has_e2_cohort = self.cohort_e2 is not None and len(self.cohort_e2) > 0
        if has_e2_cohort and e2 is None:
            return False
        if self.cohort_e1 is not None and len(self.cohort_e1) > 0:
            if float(np.max(self.cohort_e1 @ v1)) >= 0.98:
                return False
            self.cohort_e1 = np.vstack([self.cohort_e1, v1[None, :]])[-DEFAULT_MAX_COHORT:]
        else:
            self.cohort_e1 = v1[None, :]
        if e2 is not None:
            v2 = _norm(e2)
            if has_e2_cohort:
                self.cohort_e2 = np.vstack([self.cohort_e2, v2[None, :]])[-DEFAULT_MAX_COHORT:]
            elif len(self.cohort_e1) == 1:
                self.cohort_e2 = v2[None, :]
        self._invalidate_cache()
        return True

    # ---------------------------------------------------------------- enroll
    def add(
        self,
        name: str,
        vector: np.ndarray,
        session: str = "",
        duration: float = 0.0,
        force: bool = False,
        cam_vector: Optional[np.ndarray] = None,
    ) -> bool:
        """Add one session prototype using quality gate + Max-Min diversity retention."""
        v1 = _norm(vector)
        v2 = _norm(cam_vector) if cam_vector is not None else None
        if is_broadcast_or_non_person(name):
            if duration >= DEFAULT_MIN_DURATION:
                self.add_cohort(v1, v2)
            return False
        if not force and duration < DEFAULT_MIN_DURATION:
            return False

        p = self.people.setdefault(name, {
            "name": name, "sessions": [], "total_seconds": 0.0,
            "count": 0, "next_idx": 0,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        # Skip near-identical duplicate prototypes (>= 0.985)
        existing_vecs = [self.vectors[s["key"]] for s in p["sessions"] if s["key"] in self.vectors]
        if any(float(v1 @ pv) >= 0.985 for pv in existing_vecs):
            return False

        idx = p.get("next_idx", p.get("count", 0))
        key = f"{name}__{idx:03d}"
        p["next_idx"] = idx + 1
        self.vectors[key] = v1
        if v2 is not None:
            self.cam_vectors[key] = v2
        p["sessions"].append({
            "key": key,
            "session": session,
            "duration": round(float(duration), 1),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        p["total_seconds"] = round(p["total_seconds"] + float(duration), 1)
        p["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        # Max-Min diversity retention: prune the most acoustically redundant prototype
        if len(p["sessions"]) > self.max_prototypes:
            keys = [s["key"] for s in p["sessions"] if s["key"] in self.vectors]
            mat = np.stack([self.vectors[k] for k in keys], axis=0)
            sim = mat @ mat.T
            np.fill_diagonal(sim, -1.0)
            drop_pos = int(np.argmax(sim.max(axis=1)))
            drop_key = keys[drop_pos]
            p["sessions"] = [s for s in p["sessions"] if s["key"] != drop_key]
            self.vectors.pop(drop_key, None)
            self.cam_vectors.pop(drop_key, None)

        p["count"] = len(p["sessions"])
        self._invalidate_cache()
        return True

    def _get_score_cache(self, cohort_topk: int = 30) -> dict:
        """Precompute stacked prototype matrices and cohort projection stats per person."""
        if self._score_cache is not None and self._score_cache.get("topk") == cohort_topk:
            return self._score_cache
        has_c1 = self.cohort_e1 is not None and len(self.cohort_e1) >= 20
        has_c2 = (
            has_c1
            and self.cohort_e2 is not None
            and len(self.cohort_e2) == len(self.cohort_e1)
        )
        entries = []
        for name, p in self.people.items():
            v1_list, v2_list = [], []
            for s in p["sessions"]:
                k = s["key"]
                if k in self.vectors:
                    v1_list.append(self.vectors[k])
                    if k in self.cam_vectors:
                        v2_list.append(self.cam_vectors[k])
            if not v1_list:
                continue
            m1 = np.stack(v1_list, axis=0)
            m2 = np.stack(v2_list, axis=0) if v2_list else None
            mu1p = sig1p = mu2p = sig2p = None
            if has_c1:
                p_mean1 = _norm(np.mean(m1, axis=0))
                k1 = min(cohort_topk, len(self.cohort_e1))
                c1p = np.sort(self.cohort_e1 @ p_mean1)[-k1:]
                mu1p, sig1p = float(np.mean(c1p)), max(1e-4, float(np.std(c1p)))
                if has_c2 and m2 is not None:
                    p_mean2 = _norm(np.mean(m2, axis=0))
                    k2 = min(cohort_topk, len(self.cohort_e2))
                    c2p = np.sort(self.cohort_e2 @ p_mean2)[-k2:]
                    mu2p, sig2p = float(np.mean(c2p)), max(1e-4, float(np.std(c2p)))
            entries.append((name, m1, m2, mu1p, sig1p, mu2p, sig2p))
        self._score_cache = {
            "topk": cohort_topk,
            "has_c1": has_c1,
            "has_c2": has_c2,
            "entries": entries,
        }
        return self._score_cache

    def _score_both(
        self,
        vector: np.ndarray,
        top2: bool = True,
        cam_vector: Optional[np.ndarray] = None,
        eres_weight: float = DEFAULT_ERES_WEIGHT,
        cohort_topk: int = 30,
    ) -> Tuple[Dict[str, float], Dict[str, float], bool]:
        """Compute both raw cosine and Clean-Cohort AS-Norm scores in a single pass."""
        v1 = _norm(vector)
        v2 = _norm(cam_vector) if cam_vector is not None else None
        cache = self._get_score_cache(cohort_topk)
        has_c1 = cache["has_c1"]
        has_c2 = cache["has_c2"]

        mu1 = sig1 = mu2 = sig2 = 0.0
        if has_c1:
            k1 = min(cohort_topk, len(self.cohort_e1))
            c1x = np.sort(self.cohort_e1 @ v1)[-k1:]
            mu1, sig1 = float(np.mean(c1x)), max(1e-4, float(np.std(c1x)))
            if has_c2 and v2 is not None:
                k2 = min(cohort_topk, len(self.cohort_e2))
                c2x = np.sort(self.cohort_e2 @ v2)[-k2:]
                mu2, sig2 = float(np.mean(c2x)), max(1e-4, float(np.std(c2x)))

        raw_out: Dict[str, float] = {}
        asn_out: Dict[str, float] = {}
        for name, m1, m2, mu1p, sig1p, mu2p, sig2p in cache["entries"]:
            sims1 = m1 @ v1
            if top2 and len(sims1) >= 2:
                idx2 = np.argpartition(sims1, -2)[-2:]
                s1 = float(0.5 * (sims1[idx2[0]] + sims1[idx2[1]]))
            else:
                s1 = float(np.max(sims1))

            has_cam = (v2 is not None) and (m2 is not None)
            if has_cam:
                sims2 = m2 @ v2
                if top2 and len(sims2) >= 2:
                    idx2 = np.argpartition(sims2, -2)[-2:]
                    s2 = float(0.5 * (sims2[idx2[0]] + sims2[idx2[1]]))
                else:
                    s2 = float(np.max(sims2))
                raw_out[name] = eres_weight * s1 + (1.0 - eres_weight) * s2
            else:
                s2 = 0.0
                raw_out[name] = s1

            if has_c1:
                z1 = 0.5 * (((s1 - mu1) / sig1) + ((s1 - mu1p) / sig1p))
                if has_cam and has_c2 and mu2p is not None:
                    z2 = 0.5 * (((s2 - mu2) / sig2) + ((s2 - mu2p) / sig2p))
                    asn_out[name] = eres_weight * z1 + (1.0 - eres_weight) * z2
                else:
                    asn_out[name] = z1

        return raw_out, asn_out, has_c1

    # ---------------------------------------------------------------- score
    def score_with_mode(
        self,
        vector: np.ndarray,
        top2: bool = True,
        cam_vector: Optional[np.ndarray] = None,
        eres_weight: float = DEFAULT_ERES_WEIGHT,
        use_asnorm: bool = True,
        cohort_topk: int = 30,
    ) -> Tuple[Dict[str, float], str]:
        """Compute per-person similarity scores (with optional CAM++ fusion & Clean-Cohort AS-Norm)."""
        raw_out, asn_out, has_c1 = self._score_both(
            vector, top2=top2, cam_vector=cam_vector,
            eres_weight=eres_weight, cohort_topk=cohort_topk,
        )
        if use_asnorm and has_c1:
            return asn_out, "asnorm_dual"
        return raw_out, "cosine_dual"

    def scores(
        self,
        vector: np.ndarray,
        top2: bool = True,
        cam_vector: Optional[np.ndarray] = None,
        use_asnorm: bool = False,
    ) -> Dict[str, float]:
        sc, _ = self.score_with_mode(vector, top2=top2, cam_vector=cam_vector, use_asnorm=use_asnorm)
        return sc

    def identify(
        self,
        vector: np.ndarray,
        threshold: float = 0.55,
        margin: float = 0.05,
        top2: bool = True,
        cam_vector: Optional[np.ndarray] = None,
        asnorm_threshold: float = 2.8,
        asnorm_margin: float = 0.25,
        raw_floor: float = 0.57,
        raw_margin: float = 0.03,
    ) -> Tuple[Optional[str], float, float]:
        raw_sc, asn_sc, has_c1 = self._score_both(vector, top2=top2, cam_vector=cam_vector)
        sc = asn_sc if has_c1 else raw_sc
        mode = "asnorm_dual" if has_c1 else "cosine_dual"
        if not sc:
            return None, 0.0, 0.0
        ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
        best, best_s = ranked[0]
        second_s = ranked[1][1] if len(ranked) > 1 else (-5.0 if mode == "asnorm_dual" else -1.0)
        m = best_s - second_s
        eff_thr = asnorm_threshold if mode == "asnorm_dual" else threshold
        eff_margin = asnorm_margin if mode == "asnorm_dual" else margin
        if best_s < eff_thr or m < eff_margin:
            return None, best_s, m
        if mode == "asnorm_dual":
            raw_ranked = sorted(raw_sc.items(), key=lambda x: x[1], reverse=True)
            raw_best, raw_b = raw_ranked[0]
            raw_sec = raw_ranked[1][1] if len(raw_ranked) > 1 else 0.0
            if raw_best != best or raw_b < raw_floor or (raw_b - raw_sec) < raw_margin:
                return None, best_s, m
        return best, best_s, m

    def identify_strict(
        self,
        vector: np.ndarray,
        cam_vector: Optional[np.ndarray] = None,
        top2: bool = True,
    ) -> Tuple[Optional[str], float, float]:
        """Precision-first two-tier gate requiring agreement between raw cosine and balanced AS-Norm."""
        raw_sc, asn_sc, has_c1 = self._score_both(vector, top2=top2, cam_vector=cam_vector)
        if not raw_sc:
            return None, 0.0, 0.0
        raw_ranked = sorted(raw_sc.items(), key=lambda x: x[1], reverse=True)
        rb, r1 = raw_ranked[0]
        r2 = raw_ranked[1][1] if len(raw_ranked) > 1 else 0.0
        rm = r1 - r2

        if not has_c1 or not asn_sc:
            if r1 >= 0.610 and rm >= 0.050:
                return rb, r1, rm
            return None, r1, rm

        asn_ranked = sorted(asn_sc.items(), key=lambda x: x[1], reverse=True)
        ab, a1 = asn_ranked[0]
        a2 = asn_ranked[1][1] if len(asn_ranked) > 1 else -5.0
        am = a1 - a2
        if rb != ab:
            return None, r1, rm
        # Tier A: strong raw cosine + balanced AS-Norm
        # Tier B: noisy-channel strong margin + high AS-Norm
        # Tier C: outdoor/casual clean margin + strong balanced AS-Norm
        if (
            (r1 >= 0.610 and rm >= 0.050 and a1 >= 3.50 and am >= 0.80)
            or (r1 >= 0.590 and rm >= 0.140 and a1 >= 5.20 and am >= 2.50)
            or (r1 >= 0.565 and rm >= 0.150 and a1 >= 5.50 and am >= 2.80)
        ):
            return rb, r1, rm
        return None, r1, rm

    def set_cohort(self, e1: np.ndarray, e2: Optional[np.ndarray] = None) -> None:
        """Replace cohort matrices atomically in memory (remember to call save() to persist)."""
        e1 = np.asarray(e1, dtype=np.float32)
        norms1 = np.linalg.norm(e1, axis=-1, keepdims=True)
        self.cohort_e1 = e1 / np.maximum(norms1, 1e-9)
        if e2 is not None and len(e2) == len(e1):
            e2 = np.asarray(e2, dtype=np.float32)
            norms2 = np.linalg.norm(e2, axis=-1, keepdims=True)
            self.cohort_e2 = e2 / np.maximum(norms2, 1e-9)
        else:
            self.cohort_e2 = None
        self._invalidate_cache()

    # ---------------------------------------------------------------- inspect
    def summary(self) -> List[dict]:
        rows = []
        for name, p in self.people.items():
            rows.append({
                "name": name,
                "prototypes": p.get("count", 0),
                "sessions": len(p.get("sessions", [])),
                "total_seconds": p.get("total_seconds", 0.0),
                "updated_at": p.get("updated_at", ""),
            })
        return sorted(rows, key=lambda x: x["total_seconds"], reverse=True)


def cluster_global_unknowns(
    nodes: List[dict],
    sim_threshold: float = 0.64,
    min_pair_sim: float = 0.44,
    eres_weight: float = DEFAULT_ERES_WEIGHT,
    same_session_bonus: float = 0.03,
) -> List[dict]:
    """
    Cluster unmatched local speaker clusters across files using Must-Not-Link constrained
    average-linkage with a complete-linkage anti-chaining floor (min_pair_sim).

    Each node dict requires: file_key, speaker, e1 (192d), optional e2 (192d), duration,
    optional session_id, optional samples (list[str]).
    Returns global cluster summaries sorted by total_duration descending.
    """
    n = len(nodes)
    if n == 0:
        return []

    e1_mat = np.stack([_norm(x["e1"]) for x in nodes], axis=0)
    sim_mat = e1_mat @ e1_mat.T
    has_e2 = all(x.get("e2") is not None for x in nodes)
    if has_e2:
        e2_mat = np.stack([_norm(x["e2"]) for x in nodes], axis=0)
        sim_mat = eres_weight * sim_mat + (1.0 - eres_weight) * (e2_mat @ e2_mat.T)

    # Bonus for adjacent segments belonging to the same multi-asset session
    for i in range(n):
        for j in range(i + 1, n):
            if nodes[i]["file_key"] == nodes[j]["file_key"]:
                sim_mat[i, j] = sim_mat[j, i] = -999.0
            elif nodes[i].get("session_id") and nodes[i].get("session_id") == nodes[j].get("session_id"):
                sim_mat[i, j] += same_session_bonus
                sim_mat[j, i] += same_session_bonus

    clusters = [[i] for i in range(n)]
    file_sets = [{nodes[i]["file_key"]} for i in range(n)]
    while True:
        best_s = sim_threshold
        best_pair = None
        m = len(clusters)
        for ci in range(m):
            for cj in range(ci + 1, m):
                if file_sets[ci] & file_sets[cj]:
                    continue  # Hard Must-Not-Link: same audio file cannot have 2 clusters of same person
                pair_vals = sim_mat[np.ix_(clusters[ci], clusters[cj])]
                if float(np.min(pair_vals)) < min_pair_sim:
                    continue  # Anti-chaining guard: prevent snowball drift across dissimilar clusters
                avg_s = float(np.mean(pair_vals))
                if avg_s >= best_s:
                    best_s = avg_s
                    best_pair = (ci, cj)
        if best_pair is None:
            break
        ci, cj = best_pair
        clusters[ci].extend(clusters[cj])
        file_sets[ci] |= file_sets[cj]
        clusters.pop(cj)
        file_sets.pop(cj)

    global_clusters = []
    for members in clusters:
        tot_dur = sum(float(nodes[idx].get("duration", 0.0)) for idx in members)
        files = sorted({nodes[idx]["file_key"] for idx in members})
        sessions = sorted({nodes[idx].get("session_id") or nodes[idx]["file_key"] for idx in members})
        samples = []
        for idx in sorted(members, key=lambda k: nodes[k].get("duration", 0.0), reverse=True):
            for s in nodes[idx].get("samples") or []:
                if s and s not in samples:
                    samples.append(s)
                if len(samples) >= 5:
                    break
            if len(samples) >= 5:
                break
        # Weighted centroid for future enrollment
        weights = np.array([max(0.5, float(nodes[idx].get("duration", 1.0))) for idx in members], dtype=np.float32)
        weights /= weights.sum()
        mean_e1 = _norm((e1_mat[members] * weights[:, None]).sum(axis=0))
        mean_e2 = _norm((e2_mat[members] * weights[:, None]).sum(axis=0)) if has_e2 else None
        global_clusters.append({
            "members": [
                {
                    "file_key": nodes[idx]["file_key"],
                    "session_id": nodes[idx].get("session_id"),
                    "speaker": nodes[idx]["speaker"],
                    "duration": float(nodes[idx].get("duration", 0.0)),
                }
                for idx in members
            ],
            "file_count": len(files),
            "session_count": len(sessions),
            "total_duration": round(tot_dur, 1),
            "samples": samples,
            "e1": mean_e1,
            "e2": mean_e2,
        })

    global_clusters.sort(key=lambda c: (c["total_duration"], c["file_count"]), reverse=True)
    for rank, gc in enumerate(global_clusters, 1):
        gc["global_id"] = f"说话人{rank}"
    return global_clusters


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent / "speaker_memory_v2"))
    args = ap.parse_args()
    m = SpeakerMemory(args.root)
    for r in m.summary():
        print(r)
