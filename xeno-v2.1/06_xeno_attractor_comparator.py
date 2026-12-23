#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XENO Attractor Pattern Discovery & Dataset Comparator (06_xeno_attractor_comparator.py)
Pure Python Standard Library + SQLite3 | Zero External Dependencies
"""
import cmath
import csv
import json
import math
import random
import sqlite3
import sys
import unittest
from typing import Any, Dict, List
I0, I1, I2, I3, I4, I5, I6, I7 = range(8)
ATTRACTOR_SQL_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS stored_attractor_memories (
    memory_id TEXT PRIMARY KEY,
    domain_tag TEXT NOT NULL,
    description TEXT NOT NULL,
    signature_8d_json TEXT NOT NULL,
    binary_code_json TEXT NOT NULL,
    verified_action TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_comparison_logs (
    comp_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_dataset_id TEXT NOT NULL,
    matched_memory_id TEXT NOT NULL,
    cosine_similarity REAL NOT NULL,
    attention_peak_weight REAL NOT NULL,
    modern_energy REAL NOT NULL,
    snapback_error REAL NOT NULL,
    attractor_regime TEXT NOT NULL,
    reusable_flag INTEGER NOT NULL,
    recommendation TEXT NOT NULL
);
"""
def mean_val(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
def std_val(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean_val(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
def zscore_norm(xs: List[float]) -> List[float]:
    m, s = mean_val(xs), std_val(xs) + 1e-12
    return [(x - m) / s for x in xs]
def l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v in zip(vec, vec))) if False else math.sqrt(sum(v * v for v in vec)) + 1e-12
    return [v / norm for v in vec]
def dot_prod(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
def l2_dist(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
def softmax_stable(scores: List[float]) -> List[float]:
    mx = max(scores)
    exps = [math.exp(s - mx) for s in scores]
    tot = sum(exps) + 1e-15
    return [e / tot for e in exps]
def logsumexp_stable(scores: List[float]) -> float:
    mx = max(scores)
    return mx + math.log(sum(math.exp(s - mx) for s in scores) + 1e-15)
class PatternSignatureExtractor:
    """สกัดเวกเตอร์ลายเซ็นแพตเทิร์น 8 มิติ พร้อมทดสอบเทียบสัญญาณสุ่ม"""
    @staticmethod
    def _sample_entropy(z: List[float], r_tol: float = 0.25) -> float:
        n = min(len(z), 100)
        if n < 12:
            return 2.0
        s = z[:n]
        b_cnt, a_cnt = 0, 0
        for i in range(n - 2):
            for j in range(i + 1, n - 2):
                if abs(s[i] - s[j]) <= r_tol and abs(s[i + 1] - s[j + 1]) <= r_tol:
                    b_cnt += 1
                    if abs(s[i + 2] - s[j + 2]) <= r_tol:
                        a_cnt += 1
        if b_cnt == 0 or a_cnt == 0:
            return 2.2
        return -math.log(a_cnt / b_cnt)
    @staticmethod
    def _hurst_rs(z: List[float]) -> float:
        n = len(z)
        if n < 24:
            return 0.5
        log_n, log_rs = [], []
        for w in (8, 12, min(24, n // 2), n):
            chunks = max(1, n // w)
            rs_list = []
            for c in range(chunks):
                seg = z[c * w: (c + 1) * w]
                m = mean_val(seg)
                acc, cum = 0.0, []
                for v in seg:
                    acc += v - m
                    cum.append(acc)
                rs_list.append((max(cum) - min(cum)) / (std_val(seg) + 1e-12))
            log_n.append(math.log(w))
            log_rs.append(math.log(mean_val(rs_list) + 1e-12))
        mx, my = mean_val(log_n), mean_val(log_rs)
        num = sum((x - mx) * (y - my) for x, y in zip(log_n, log_rs))
        den = sum((x - mx) ** 2 for x in log_n) + 1e-12
        return max(0.05, min(0.99, num / den))
    def extract_from_series(self, xs: List[float], seed: int = 2026) -> Dict[str, Any]:
        if len(xs) < 16:
            raise ValueError("ต้องมีข้อมูลอย่างน้อย 16 จุดเวลา")
        z = zscore_norm(xs)
        n = len(z)
        f1_persist = sum(z[t] * z[t + 1] for t in range(n - 1)) / (n - 1)
        dz = [z[t + 1] - z[t] for t in range(n - 1)]
        z2 = [v * v - 1.0 for v in z[:-1]]
        f2_nonlin = abs(sum(dz[t] * z2[t] for t in range(n - 1))) / (
            (std_val(dz) * std_val(z2) * (n - 1)) + 1e-12
        )
        pws = [
            abs(sum(z[t] * cmath.exp(-2j * math.pi * k * t / n) for t in range(n))) ** 2
            for k in range(1, (n // 2) + 1)
        ]
        f3_spec = max(pws) / (sum(pws) + 1e-12) if pws else 0.0
        pts = [(z[t], z[t - 2], z[t - 4]) for t in range(4, n)]
        rads = [math.sqrt(p[I0] ** 2 + p[I1] ** 2 + p[I2] ** 2) for p in pts]
        f4_shell = max(0.0, 1.0 - min(1.0, std_val(rads) / (mean_val(rads) + 1e-12)))
        f5_hurst = self._hurst_rs(z)
        rng = random.Random(seed)
        shuf = z[:]
        rng.shuffle(shuf)
        f6_order = max(-0.5, min(1.0, self._sample_entropy(shuf) - self._sample_entropy(z)))
        q_len = max(4, n // 3)
        f7_quench = max(-1.0, min(1.0, 1.0 - (std_val(xs[-q_len:]) / (std_val(xs[:q_len]) + 1e-12))))
        revs = [
            (abs(z[t]) - abs(z[t + 1])) / (abs(z[t]) + 1e-9)
            for t in range(1, n - 1) if abs(z[t]) > 1.0
        ]
        f8_snap = max(-1.0, min(1.0, mean_val(revs))) if revs else 0.0
        raw_8d = [
            round(f1_persist, 4),
            round(min(1.0, f2_nonlin), 4),
            round(f3_spec, 4),
            round(f4_shell, 4),
            round(2.0 * f5_hurst - 1.0, 4),
            round(f6_order, 4),
            round(f7_quench, 4),
            round(f8_snap, 4),
        ]
        unit_8d = [round(v, 5) for v in l2_normalize(raw_8d)]
        bin_16 = []
        for v in raw_8d:
            bin_16.extend([1 if v >= 0.0 else -1, 1 if abs(v) >= 0.35 else -1])
        is_structured = (f6_order > 0.16) or (f3_spec > 0.28) or (f7_quench > 0.35)
        return {
            "raw_features_8d": raw_8d,
            "unit_signature_8d": unit_8d,
            "binary_16": bin_16,
            "is_structured": is_structured,
        }
    def extract_from_multivariate(self, columns: Dict[str, List[float]], seed: int = 2026) -> Dict[str, Any]:
        keys = sorted(columns.keys())
        sigs = [self.extract_from_series(columns[k], seed=seed + idx) for idx, k in enumerate(keys)]
        avg_raw = [round(mean_val([s["raw_features_8d"][d] for s in sigs]), 4) for d in range(8)]
        unit_8d = [round(v, 5) for v in l2_normalize(avg_raw)]
        bin_16 = []
        for v in avg_raw:
            bin_16.extend([1 if v >= 0.0 else -1, 1 if abs(v) >= 0.35 else -1])
        return {
            "raw_features_8d": avg_raw,
            "unit_signature_8d": unit_8d,
            "binary_16": bin_16,
            "is_structured": any(s["is_structured"] for s in sigs),
        }
class ClassicalHopfieldMemory:
    """เครือข่ายฮอปฟิลด์ไบนารี (1982) พร้อมด่านตรวจเพดานความจุ 0.14N"""
    def __init__(self, n_units: int = 16) -> None:
        self.n_units = n_units
        self.weights: List[List[float]] = [[0.0] * n_units for _ in range(n_units)]
        self.stored_patterns: Dict[str, List[int]] = {}
    def store_pattern(self, memory_id: str, bin_pat: List[int]) -> None:
        self.stored_patterns[memory_id] = bin_pat[:]
        n = self.n_units
        self.weights = [[0.0] * n for _ in range(n)]
        for pat in self.stored_patterns.values():
            for i in range(n):
                for j in range(n):
                    if i != j:
                        self.weights[i][j] += (pat[i] * pat[j]) / float(n)
    def retrieve_async(self, cue: List[int], max_sweeps: int = 12, seed: int = 42) -> Dict[str, Any]:
        s = cue[:]
        rng = random.Random(seed)
        n = self.n_units
        for _ in range(max_sweeps):
            changed = False
            order = list(range(n))
            rng.shuffle(order)
            for i in order:
                h_i = sum(self.weights[i][j] * s[j] for j in range(n) if j != i)
                ns = 1 if h_i >= 0.0 else -1
                if ns != s[i]:
                    s[i] = ns
                    changed = True
            if not changed:
                break
        load_ratio = len(self.stored_patterns) / float(n)
        matched = "SPURIOUS_STATE"
        for mid, pat in self.stored_patterns.items():
            if s == pat or s == [-b for b in pat]:
                matched = mid
                break
        return {
            "matched_binary_id": matched,
            "capacity_load_ratio": round(load_ratio, 4),
            "capacity_overload_warning": load_ratio > 0.14,
        }
class XenoAttractorComparator:
    """สมองเปรียบเทียบชุดข้อมูลด้วย Modern Continuous Hopfield และการทดสอบดีดกลับ"""
    def __init__(self, db_path: str = "xeno_attractor_patterns.sqlite", beta: float = 8.0) -> None:
        self.beta = beta
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(ATTRACTOR_SQL_SCHEMA)
        self.conn.commit()
        self.extractor = PatternSignatureExtractor()
        self.classic_hopfield = ClassicalHopfieldMemory(n_units=16)
        self.memories: Dict[str, Dict[str, Any]] = {}
        self._bootstrap_reference_archetypes()
    def _bootstrap_reference_archetypes(self) -> None:
        defaults = [
            (
                "MEM_OSCILLATORY_CONSERVED",
                "PHYSICS_WAVE",
                "ระบบแกว่งตัวอนุรักษ์พลังงานหรือวัฏจักรประสานเฟสเสถียร",
                [0.85, 0.05, 0.90, 0.65, 0.20, 0.90, 0.00, 0.15],
                "นำสมการคลื่นสีรุ้ง v1.2 และตัวกรองเฟสคงที่ไปใช้งานต่อได้ทันที",
            ),
            (
                "MEM_ATTRACTOR_HOMEOSTASIS",
                "BIO_CONTROL",
                "ระบบดึงกลับเข้าสู่แอ่งสมดุลเสถียร (Point Attractor / Homeostasis)",
                [-0.35, 0.15, 0.15, 0.45, -0.30, 0.45, 0.85, 0.60],
                "นำกลไกวาล์วปรับสมดุลอัตโนมัติ v2.0 (Port-Hamiltonian Damper) ไปใช้งานต่อได้ทันที",
            ),
            (
                "MEM_CRITICAL_DRIFT_LEAK",
                "TECH_BOTTLENECK",
                "ระบบสะสมแรงเฉื่อยและรั่วไหลต่อเนื่องก่อนถึงจุดวิกฤต",
                [0.92, 0.50, 0.25, 0.35, 0.80, 0.50, -0.55, -0.35],
                "ห้ามใช้สมการสมดุลนิ่ง ต้องเปิดระบบเตือนภัยล่วงหน้าและระบายภาระคอขวด",
            ),
        ]
        for mid, dom, desc, raw_vec, act in defaults:
            u_vec = [round(v, 5) for v in l2_normalize(raw_vec)]
            b_16 = []
            for v in raw_vec:
                b_16.extend([1 if v >= 0.0 else -1, 1 if abs(v) >= 0.35 else -1])
            self.register_pattern_memory(mid, dom, desc, u_vec, b_16, act)
    def register_pattern_memory(
        self,
        memory_id: str,
        domain_tag: str,
        description: str,
        unit_sig_8d: List[float],
        bin_16: List[int],
        verified_action: str,
    ) -> None:
        norm_sig = [round(v, 5) for v in l2_normalize(unit_sig_8d)]
        self.memories[memory_id] = {
            "domain_tag": domain_tag,
            "description": description,
            "sig": norm_sig,
            "bin_16": bin_16[:],
            "verified_action": verified_action,
        }
        self.classic_hopfield.store_pattern(memory_id, bin_16)
        self.conn.execute(
            "INSERT OR REPLACE INTO stored_attractor_memories VALUES (?,?,?,?,?,?)",
            (memory_id, domain_tag, description, json.dumps(norm_sig), json.dumps(bin_16), verified_action),
        )
        self.conn.commit()
    def modern_hopfield_energy(self, state: List[float], mem_ids: List[str]) -> float:
        scaled = [self.beta * dot_prod(self.memories[m]["sig"], state) for m in mem_ids]
        return -(1.0 / self.beta) * logsumexp_stable(scaled) + 0.5 * dot_prod(state, state)
    def modern_hopfield_relax(self, query_sig: List[float], max_steps: int = 20) -> Dict[str, Any]:
        mem_ids = sorted(self.memories.keys())
        s = query_sig[:]
        attn: List[float] = []
        for _ in range(max_steps):
            scores = [self.beta * dot_prod(self.memories[m]["sig"], s) for m in mem_ids]
            attn = softmax_stable(scores)
            s_next = [
                sum(attn[m_idx] * self.memories[mem_ids[m_idx]]["sig"][d] for m_idx in range(len(mem_ids)))
                for d in range(8)
            ]
            if l2_dist(s, s_next) < 1e-7:
                s = s_next
                break
            s = s_next
        best_idx = max(range(len(mem_ids)), key=lambda idx: attn[idx])
        return {
            "attractor_state": s,
            "matched_id": mem_ids[best_idx],
            "peak_attention": round(attn[best_idx], 4),
            "energy": round(self.modern_hopfield_energy(s, mem_ids), 4),
        }
    def verify_perturbation_snapback(self, attractor_state: List[float], eps: float = 0.18) -> float:
        rng = random.Random(99)
        noise = l2_normalize([rng.gauss(0.0, 1.0) for _ in range(8)])
        perturbed = l2_normalize([attractor_state[d] + eps * noise[d] for d in range(8)])
        recovered = self.modern_hopfield_relax(perturbed)["attractor_state"]
        return round(l2_dist(attractor_state, recovered), 5)
    def compare_and_evaluate_dataset(
        self, query_id: str, columns: Dict[str, List[float]], seed: int = 2026
    ) -> Dict[str, Any]:
        ext = self.extractor.extract_from_multivariate(columns, seed=seed)
        q_sig = ext["unit_signature_8d"]
        classic_res = self.classic_hopfield.retrieve_async(ext["binary_16"])
        modern_res = self.modern_hopfield_relax(q_sig)
        matched_id = modern_res["matched_id"]
        cos_sim = round(dot_prod(q_sig, self.memories[matched_id]["sig"]), 4)
        snap_err = self.verify_perturbation_snapback(modern_res["attractor_state"])
        if not ext["is_structured"]:
            regime = "STOCHASTIC_NOISE_REJECTED"
            reusable = False
            rec = "พบเพียงสัญญาณรบกวนสุ่ม ห้ามฝืนนำสมการไปใช้ต่อ ให้เก็บข้อมูลหรือกรองความถี่ใหม่"
        elif modern_res["peak_attention"] >= 0.70 and cos_sim >= 0.72 and snap_err <= 0.05:
            regime = "SINGLE_ATTRACTOR_LOCKED"
            reusable = True
            rec = self.memories[matched_id]["verified_action"]
        elif modern_res["peak_attention"] >= 0.45 and cos_sim >= 0.50:
            regime = "METASTABLE_HYBRID_PATTERN"
            reusable = False
            rec = "เป็นแพตเทิร์นลูกผสมกึ่งเสถียร ส่งต่อให้โปรเจกต์ที่ 4 (Pioneer) แยกองค์ประกอบเพิ่มก่อนใช้จริง"
        else:
            regime = "NOVEL_OUT_OF_BASIN_PATTERN"
            reusable = False
            rec = "อยู่นอกแอ่งความจำเดิมทั้งหมด ส่งเข้าห้องแล็บหลัก (โปรเจกต์ที่ 2) เพื่อสกัดสมการใหม่แล้วบันทึกเพิ่มเข้าคลัง"
        self.conn.execute(
            """INSERT INTO dataset_comparison_logs
               (query_dataset_id, matched_memory_id, cosine_similarity, attention_peak_weight,
                modern_energy, snapback_error, attractor_regime, reusable_flag, recommendation)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                query_id,
                matched_id,
                cos_sim,
                modern_res["peak_attention"],
                modern_res["energy"],
                snap_err,
                regime,
                1 if reusable else 0,
                rec,
            ),
        )
        self.conn.commit()
        return {
            "query_dataset_id": query_id,
            "matched_memory_id": matched_id,
            "cosine_similarity": cos_sim,
            "attention_peak_weight": modern_res["peak_attention"],
            "modern_energy": modern_res["energy"],
            "snapback_error": snap_err,
            "classical_capacity_overload": classic_res["capacity_overload_warning"],
            "attractor_regime": regime,
            "reusable_for_deployment": reusable,
            "recommendation": rec,
        }
def load_blind_csv(csv_path: str) -> Dict[str, List[float]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        cols: Dict[str, List[float]] = {f"V{i}": [] for i in range(len(headers))}
        for row in reader:
            try:
                vals = [float(x) for x in row]
                if any(math.isnan(v) or math.isinf(v) for v in vals):
                    continue
                for i, v in enumerate(vals):
                    cols[f"V{i}"].append(v)
            except (ValueError, IndexError):
                continue
    return {k: v for k, v in cols.items() if len(v) >= 16}
class TestAttractorComparator(unittest.TestCase):
    def setUp(self) -> None:
        self.comp = XenoAttractorComparator(":memory:", beta=8.0)
    def test_01_oscillatory_wave_reusable(self) -> None:
        cols = {
            "V0": [math.sin(2.0 * math.pi * t / 16.0) for t in range(96)],
            "V1": [math.cos(2.0 * math.pi * t / 16.0) for t in range(96)],
        }
        res = self.comp.compare_and_evaluate_dataset("TEST_WAVE", cols)
        self.assertEqual(res["matched_memory_id"], "MEM_OSCILLATORY_CONSERVED")
        self.assertTrue(res["reusable_for_deployment"])
        self.assertLessEqual(res["snapback_error"], 0.05)
    def test_02_damped_homeostasis_reusable(self) -> None:
        cols = {
            "V0": [((-0.45) ** (t % 5)) * math.exp(-t / 35.0) for t in range(96)],
        }
        res = self.comp.compare_and_evaluate_dataset("TEST_HOMEO", cols)
        self.assertEqual(res["matched_memory_id"], "MEM_ATTRACTOR_HOMEOSTASIS")
        self.assertTrue(res["reusable_for_deployment"])
    def test_03_pure_noise_rejected_and_capacity_guard(self) -> None:
        rng = random.Random(1234)
        cols = {"V0": [rng.gauss(0.0, 1.0) for _ in range(96)]}
        res = self.comp.compare_and_evaluate_dataset("TEST_NOISE", cols)
        self.assertEqual(res["attractor_regime"], "STOCHASTIC_NOISE_REJECTED")
        self.assertFalse(res["reusable_for_deployment"])
        self.assertTrue(res["classical_capacity_overload"])
if __name__ == "__main__":
    if "--csv" in sys.argv:
        idx = sys.argv.index("--csv")
        target_csv = sys.argv[idx + 1]
        data_cols = load_blind_csv(target_csv)
        engine = XenoAttractorComparator()
        report = engine.compare_and_evaluate_dataset(target_csv, data_cols)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        if "--test" in sys.argv:
            sys.argv.remove("--test")
        unittest.main(verbosity=2)
