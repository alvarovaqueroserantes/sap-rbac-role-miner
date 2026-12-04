from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.f1_data_loader.grc_catalog import GRCFunctionalRiskEvaluator
from utils.performance import measure_performance


class NSGAIIRoleOptimizer:
    """
    V4.0 - NSGA-II determinista para selección de roles atómicos.
    """

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    @staticmethod
    def _load_sod_pairs(path: str | None) -> Set[Tuple[str, str]]:
        if not path:
            return set()
        p = Path(path)
        if not p.exists():
            return set()
        try:
            df = pd.read_csv(p)
        except Exception:
            return set()
        if df.empty or len(df.columns) < 2:
            return set()
        a_col, b_col = df.columns[0], df.columns[1]
        out: Set[Tuple[str, str]] = set()
        for row in df.itertuples(index=False):
            a = str(getattr(row, a_col)).strip().upper()
            b = str(getattr(row, b_col)).strip().upper()
            if a and b and a != b:
                out.add(tuple(sorted((a, b))))
        return out

    @staticmethod
    def _load_license_map(path: str | None) -> Dict[str, str]:
        if not path:
            return {}
        p = Path(path)
        if not p.exists():
            return {}
        try:
            df = pd.read_csv(p)
        except Exception:
            return {}
        if df.empty:
            return {}
        tx_col = next((c for c in df.columns if "tx" in str(c).lower() or "tcode" in str(c).lower()), df.columns[0])
        tier_col = next((c for c in df.columns if "tier" in str(c).lower() or "class" in str(c).lower()), None)
        if tier_col is None and len(df.columns) > 1:
            tier_col = df.columns[1]
        if tier_col is None:
            return {}
        out: Dict[str, str] = {}
        for row in df.itertuples(index=False):
            tx = str(getattr(row, tx_col)).strip().upper()
            tier = str(getattr(row, tier_col)).strip().upper()
            if tx and tier:
                out[tx] = tier
        return out

    @staticmethod
    def _build_candidate_pool(
        m_tx: Dict[str, Set[str]],
        candidates: List[Set[str]],
        tcode_module_map: Dict[str, str],
        enforce_atomic_modules: bool,
        max_candidates: int = 1200,
    ) -> List[Dict[str, Any]]:
        users = sorted(m_tx.keys())
        pool: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, ...]] = set()
        for cand in candidates:
            txs = sorted({str(t).strip().upper() for t in cand if str(t).strip()})
            if not txs:
                continue
            key = tuple(txs)
            if key in seen:
                continue
            modules = {str(tcode_module_map.get(tx, "OTHER")).upper() for tx in txs}
            if enforce_atomic_modules and len(modules) > 1:
                continue
            support_users = sum(1 for u in users if set(txs).intersection(m_tx.get(u, set())))
            score = support_users * len(txs)
            pool.append(
                {
                    "txs": set(txs),
                    "module": next(iter(modules), "OTHER"),
                    "modules": sorted(modules),
                    "support_users": int(support_users),
                    "score": float(score),
                }
            )
            seen.add(key)

        pool.sort(key=lambda x: (x["score"], x["support_users"], len(x["txs"])), reverse=True)
        return pool[:max_candidates]

    @staticmethod
    def _dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
        return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

    def _non_dominated_sort(self, fitness: List[Tuple[float, ...]]) -> List[List[int]]:
        n = len(fitness)
        dominates: List[List[int]] = [[] for _ in range(n)]
        dominated_count = [0] * n
        fronts: List[List[int]] = [[]]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self._dominates(fitness[i], fitness[j]):
                    dominates[i].append(j)
                elif self._dominates(fitness[j], fitness[i]):
                    dominated_count[i] += 1
            if dominated_count[i] == 0:
                fronts[0].append(i)
        k = 0
        while k < len(fronts) and fronts[k]:
            next_front: List[int] = []
            for i in fronts[k]:
                for j in dominates[i]:
                    dominated_count[j] -= 1
                    if dominated_count[j] == 0:
                        next_front.append(j)
            if next_front:
                fronts.append(next_front)
            k += 1
        return fronts

    @staticmethod
    def _crowding_distance(front: List[int], fitness: List[Tuple[float, ...]]) -> Dict[int, float]:
        if not front:
            return {}
        m = len(fitness[0])
        dist = {i: 0.0 for i in front}
        for obj in range(m):
            ordered = sorted(front, key=lambda idx: fitness[idx][obj])
            dist[ordered[0]] = float("inf")
            dist[ordered[-1]] = float("inf")
            vmin = fitness[ordered[0]][obj]
            vmax = fitness[ordered[-1]][obj]
            if vmax <= vmin:
                continue
            for k in range(1, len(ordered) - 1):
                prev_v = fitness[ordered[k - 1]][obj]
                next_v = fitness[ordered[k + 1]][obj]
                dist[ordered[k]] += (next_v - prev_v) / (vmax - vmin)
        return dist

    def _tournament(self, ranks: Dict[int, int], crowd: Dict[int, float], i: int, j: int) -> int:
        if ranks[i] < ranks[j]:
            return i
        if ranks[j] < ranks[i]:
            return j
        ci = crowd.get(i, 0.0)
        cj = crowd.get(j, 0.0)
        if ci > cj:
            return i
        if cj > ci:
            return j
        return min(i, j)

    def _evaluate(
        self,
        genome: np.ndarray,
        pool: List[Dict[str, Any]],
        users: List[str],
        m_tx: Dict[str, Set[str]],
        semantic_links: Set[Tuple[str, str]],
        noise_set: Set[str],
        grc_evaluator: GRCFunctionalRiskEvaluator | None,
        license_map: Dict[str, str],
    ) -> Tuple[Tuple[float, float, float, float, float], Dict[str, Any]]:
        selected_idx = [i for i, bit in enumerate(genome.tolist()) if bit > 0]
        if not selected_idx:
            return (1e6, 1e6, 1e6, 1e6, 1e6), {"violations": 1}

        selected = [pool[i] for i in selected_idx]
        role_sets = [x["txs"] for x in selected]
        union_selected = set().union(*role_sets) if role_sets else set()

        grc_violations = 0.0
        grc_intrinsic_roles: Dict[int, List[str]] = {}
        for idx in selected_idx:
            intrinsic_risks = list(pool[idx].get("grc_intrinsic_risks", []))
            if intrinsic_risks:
                grc_violations += 1.0
                grc_intrinsic_roles[idx] = intrinsic_risks

        # FUE role-level penalty.
        fue_cost = 0.0
        for s in role_sets:
            tiers = {license_map.get(tx, "") for tx in s}
            tiers = {t for t in tiers if t}
            if "ADVANCED" in tiers and len(tiers) > 1:
                fue_cost += 1.0
            fue_cost += 0.15 * max(0, len(tiers) - 1)

        covered = 0
        total = 0
        over = 0
        predicted_total = 0
        user_assignments: Dict[str, List[int]] = {}
        for user in users:
            actual = m_tx.get(user, set())
            total += len(actual)
            if not actual:
                user_assignments[user] = []
                continue
            remaining = set(actual)
            chosen: List[int] = []
            # Greedy incremental (recalcula ganancia en cada iteración).
            pending = set(selected_idx)
            while pending and remaining:
                best_ix = None
                best_gain = 0
                for ix in pending:
                    gain = len(pool[ix]["txs"].intersection(remaining))
                    if gain > best_gain:
                        best_gain = gain
                        best_ix = ix
                if best_ix is None or best_gain <= 0:
                    break
                chosen.append(best_ix)
                remaining.difference_update(pool[best_ix]["txs"])
                pending.remove(best_ix)
            predicted = set().union(*[pool[ix]["txs"] for ix in chosen]) if chosen else set()
            covered += len(actual.intersection(predicted))
            predicted_total += len(predicted)
            over += len(predicted - actual)
            user_assignments[user] = chosen

        uncovered = max(0, total - covered)
        over_ratio = float(over / predicted_total) if predicted_total > 0 else 1.0

        markov_break = 0.0
        if semantic_links:
            for a, b in semantic_links:
                has_pair = any((a in s and b in s) for s in role_sets)
                if not has_pair and ((a in union_selected) or (b in union_selected)):
                    markov_break += 1.0

        noise_pen = float(sum(len(s.intersection(noise_set)) for s in role_sets))
        num_roles = float(len(role_sets))
        hard_penalty = 1e9 if grc_evaluator is not None else 1e3

        # Minimize tuple lexicographically after non-dominated selection.
        fitness = (
            num_roles + hard_penalty * grc_violations,
            over_ratio + 0.002 * noise_pen,
            float(uncovered),
            markov_break,
            fue_cost,
        )
        details = {
            "selected_idx": selected_idx,
            "violations": grc_violations,
            "grc_intrinsic_roles": grc_intrinsic_roles,
            "user_assignments_idx": user_assignments,
            "covered": covered,
            "total": total,
            "uncovered": uncovered,
            "over_ratio": over_ratio,
            "markov_break": markov_break,
            "fue_cost": fue_cost,
        }
        return fitness, details

    @measure_performance()
    def optimize(
        self,
        m_tx: Dict[str, Set[str]],
        candidates: List[Set[str]],
        tcode_module_map: Dict[str, str],
        classification: Dict[str, Any] | None = None,
        semantic_links: Sequence[Tuple[str, str]] | None = None,
        community_labels: Dict[str, int] | None = None,
        client_config: Dict[str, Any] | None = None,
        grc_evaluator: GRCFunctionalRiskEvaluator | None = None,
    ) -> Tuple[Dict[str, Set[str]], Dict[str, List[str]], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]], Dict[str, str]]:
        cfg = client_config or {}
        thresholds = cfg.get("thresholds", {})
        flags = cfg.get("flags", {})
        pop_size = int(thresholds.get("nsga_population", 96))
        n_gen = int(thresholds.get("nsga_generations", 80))
        enforce_atomic_modules = bool(flags.get("enforce_atomic_modules", True))
        min_coverage_ratio = float(thresholds.get("nsga_min_coverage_ratio", 0.90))
        max_gap_roles = int(thresholds.get("nsga_max_gap_roles", 600))

        files = cfg.get("files", {})
        license_map = self._load_license_map(files.get("license_costs"))
        has_grc = grc_evaluator is not None
        has_fue = len(license_map) > 0

        noise_dict = (classification or {}).get("noise", {})
        noise_set = set(noise_dict.get("low_frequency_noise", [])) | set(noise_dict.get("ubiquitous_background", []))
        semantic = {(str(a).upper(), str(b).upper()) for a, b in (semantic_links or [])}
        users = sorted(m_tx.keys())

        pool = self._build_candidate_pool(
            m_tx=m_tx,
            candidates=candidates,
            tcode_module_map=tcode_module_map,
            enforce_atomic_modules=enforce_atomic_modules,
            max_candidates=int(thresholds.get("nsga_max_candidates", 1200)),
        )
        if not pool:
            return {}, {u: [] for u in users}, {
                "coverage_ratio": 0.0,
                "covered_items": 0,
                "total_items": int(sum(len(v) for v in m_tx.values())),
                "uncovered_items": int(sum(len(v) for v in m_tx.values())),
                "over_entitlement_ratio": 0.0,
                "num_roles": 0,
                "grc_catalog_loaded": has_grc,
                "fue_catalog_loaded": has_fue,
            }, [], {"selected_front_rank": None, "trace_id": f"NSGA-{self.seed:04d}"}, [], {}

        if has_grc:
            for item in pool:
                item["grc_intrinsic_risks"] = grc_evaluator.intrinsic_risk_ids_from_txs(item["txs"])

        n = len(pool)
        pop_size = max(12, min(pop_size, 4 * n))
        population = self.rng.integers(0, 2, size=(pop_size, n), dtype=np.int8)
        # Ensure at least one bit on for each chromosome.
        for i in range(pop_size):
            if population[i].sum() == 0:
                population[i, int(self.rng.integers(0, n))] = 1

        best_trace: Dict[str, Any] = {}
        best_front_rank = 0
        for _ in range(max(1, n_gen)):
            fitness: List[Tuple[float, float, float, float, float]] = []
            details: List[Dict[str, Any]] = []
            for i in range(pop_size):
                f, d = self._evaluate(
                    population[i],
                    pool,
                    users,
                    m_tx,
                    semantic,
                    noise_set,
                    grc_evaluator,
                    license_map if has_fue else {},
                )
                fitness.append(f)
                details.append(d)

            fronts = self._non_dominated_sort(fitness)
            ranks = {}
            crowd = {}
            for rank, front in enumerate(fronts):
                for ix in front:
                    ranks[ix] = rank
                cdist = self._crowding_distance(front, fitness)
                crowd.update(cdist)

            # Track best from current generation.
            if fronts and fronts[0]:
                first = sorted(
                    fronts[0],
                    key=lambda ix: (
                        fitness[ix][2],  # uncovered
                        fitness[ix][1],  # over
                        fitness[ix][0],  # roles + violations
                        fitness[ix][3],  # markov
                        fitness[ix][4],  # fue
                        ix,
                    ),
                )[0]
                best_trace = {
                    "fitness": fitness[first],
                    "details": details[first],
                    "selected_idx": details[first]["selected_idx"],
                }
                best_front_rank = 0

            # Reproduction.
            children = []
            while len(children) < pop_size:
                i = int(self.rng.integers(0, pop_size))
                j = int(self.rng.integers(0, pop_size))
                p1 = population[self._tournament(ranks, crowd, i, j)].copy()
                i2 = int(self.rng.integers(0, pop_size))
                j2 = int(self.rng.integers(0, pop_size))
                p2 = population[self._tournament(ranks, crowd, i2, j2)].copy()
                # One-point crossover.
                if n > 1 and float(self.rng.random()) < 0.85:
                    cut = int(self.rng.integers(1, n))
                    c1 = np.concatenate([p1[:cut], p2[cut:]])
                    c2 = np.concatenate([p2[:cut], p1[cut:]])
                else:
                    c1, c2 = p1, p2
                # Mutation.
                mut_rate = min(0.08, 3.0 / max(4, n))
                flip1 = self.rng.random(n) < mut_rate
                flip2 = self.rng.random(n) < mut_rate
                c1 = np.where(flip1, 1 - c1, c1)
                c2 = np.where(flip2, 1 - c2, c2)
                if c1.sum() == 0:
                    c1[int(self.rng.integers(0, n))] = 1
                if c2.sum() == 0:
                    c2[int(self.rng.integers(0, n))] = 1
                children.append(c1.astype(np.int8))
                if len(children) < pop_size:
                    children.append(c2.astype(np.int8))
            population = np.array(children[:pop_size], dtype=np.int8)

        selected_idx = list(best_trace.get("selected_idx", []))
        selected_idx.sort()
        final_roles: Dict[str, Set[str]] = {}
        role_modules: Dict[str, str] = {}
        for pos, idx in enumerate(selected_idx, start=1):
            role_name = f"NUEVO_ROL_TRT_{pos:04d}"
            final_roles[role_name] = set(pool[idx]["txs"])
            role_modules[role_name] = str(pool[idx]["module"]).upper()

        # Rebuild user assignments with selected roles only.
        user_assignments: Dict[str, List[str]] = {u: [] for u in users}
        for user in users:
            actual = m_tx.get(user, set())
            if not actual:
                continue
            remaining = set(actual)
            pending_roles = set(final_roles.keys())
            while pending_roles and remaining:
                best_role = None
                best_gain = 0
                for role in pending_roles:
                    gain_size = len(final_roles[role].intersection(remaining))
                    if gain_size > best_gain:
                        best_gain = gain_size
                        best_role = role
                if best_role is None or best_gain <= 0:
                    break
                user_assignments[user].append(best_role)
                remaining.difference_update(final_roles[best_role])
                pending_roles.remove(best_role)
            user_assignments[user] = sorted(set(user_assignments[user]))

        uncovered_txs: Dict[str, Set[str]] = {}
        covered = 0
        total = 0
        over = 0
        predicted_total = 0
        for user in users:
            actual = m_tx.get(user, set())
            total += len(actual)
            predicted = set().union(*[final_roles[r] for r in user_assignments[user]]) if user_assignments[user] else set()
            covered += len(actual.intersection(predicted))
            over += len(predicted - actual)
            predicted_total += len(predicted)
            uncovered_txs[user] = actual - predicted

        # Cierre determinista de cobertura: añade micro-roles atómicos para tx todavía no cubiertas.
        coverage_ratio = float(covered / total) if total > 0 else 0.0
        if coverage_ratio < min_coverage_ratio:
            tx_users: Dict[str, Set[str]] = {}
            for user, txs in uncovered_txs.items():
                for tx in txs:
                    tx_users.setdefault(tx, set()).add(user)

            next_id = len(final_roles) + 1
            added_roles = 0
            grouped: Dict[Tuple[str, frozenset[str]], Set[str]] = {}
            for tx, needing_users in tx_users.items():
                active_users = frozenset(sorted([u for u in needing_users if tx in uncovered_txs.get(u, set())]))
                if not active_users:
                    continue
                module = str(tcode_module_map.get(str(tx).upper(), "OTHER")).upper()
                key = (module, active_users)
                grouped.setdefault(key, set()).add(str(tx).upper())

            grouped_items = sorted(
                grouped.items(),
                key=lambda kv: (-(len(kv[0][1]) * max(1, len(kv[1]))), kv[0][0], sorted(kv[1])),
            )
            for (module, users_set), txs in grouped_items:
                if added_roles >= max_gap_roles:
                    break
                role_txs = sorted({tx for tx in txs if tx})
                if not role_txs or not users_set:
                    continue
                role_name = f"NUEVO_ROL_GAP_{next_id:04d}"
                next_id += 1
                final_roles[role_name] = set(role_txs)
                role_modules[role_name] = module
                for user in sorted(users_set):
                    user_assignments.setdefault(user, [])
                    user_assignments[user].append(role_name)
                    user_assignments[user] = sorted(set(user_assignments[user]))
                    for tx in role_txs:
                        uncovered_txs[user].discard(tx)
                added_roles += 1

            covered = 0
            total = 0
            over = 0
            predicted_total = 0
            for user in users:
                actual = m_tx.get(user, set())
                total += len(actual)
                predicted = set().union(*[final_roles[r] for r in user_assignments[user]]) if user_assignments[user] else set()
                covered += len(actual.intersection(predicted))
                over += len(predicted - actual)
                predicted_total += len(predicted)
                uncovered_txs[user] = actual - predicted

        coverage_report = {
            "coverage_ratio": round(float(covered / total), 6) if total > 0 else 0.0,
            "covered_items": int(covered),
            "total_items": int(total),
            "uncovered_items": int(max(0, total - covered)),
            "over_entitlement_ratio": round(float(over / predicted_total), 6) if predicted_total > 0 else 0.0,
            "num_roles": int(len(final_roles)),
            "grc_catalog_loaded": has_grc,
            "fue_catalog_loaded": has_fue,
        }

        tx_support: Counter[str] = Counter()
        for vals in uncovered_txs.values():
            tx_support.update(vals)

        coverage_gaps: List[Dict[str, Any]] = []
        for tx, support in sorted(tx_support.items(), key=lambda x: (-x[1], x[0])):
            module = str(tcode_module_map.get(tx, "OTHER")).upper()
            reason = "Uncovered after NSGA-II selection"
            violation = ""
            if tx in noise_set:
                reason = "Noise penalty exceeded"
                violation = "noise"
            coverage_gaps.append(
                {
                    "tx": tx,
                    "support": int(support),
                    "reason": reason,
                    "penalty_components": {
                        "alpha_noise": 1.2 if tx in noise_set else 0.0,
                        "beta_sod": 1.0 if has_grc else 0.0,
                        "gamma_fue": 1.0 if has_fue else 0.0,
                        "delta_markov_break": 1.0,
                    },
                    "community_id": str(community_labels.get(next((u for u, st in m_tx.items() if tx in st), ""), "NA"))
                    if community_labels
                    else "NA",
                    "module": module,
                    "nsga_rank": int(best_front_rank),
                    "constraint_violation": violation,
                }
            )

        atomic_catalog: List[Dict[str, Any]] = []
        for role, txs in sorted(final_roles.items()):
            mod = role_modules.get(role, "OTHER")
            users_for_role = sum(1 for u, rs in user_assignments.items() if role in rs)
            atomic_catalog.append(
                {
                    "role_id": role,
                    "module": mod,
                    "atomicity_score": 1.0,
                    "tcode_count": int(len(txs)),
                    "support_users": int(users_for_role),
                    "tcodes": sorted(txs),
                }
            )

        optimizer_trace = {
            "trace_id": f"NSGA-{self.seed:04d}-{len(pool):04d}",
            "population": int(pop_size),
            "generations": int(max(1, n_gen)),
            "candidate_pool": int(len(pool)),
            "selected_front_rank": int(best_front_rank),
            "best_fitness": [float(x) for x in best_trace.get("fitness", (0, 0, 0, 0, 0))],
        }
        return (
            final_roles,
            user_assignments,
            coverage_report,
            coverage_gaps,
            optimizer_trace,
            atomic_catalog,
            role_modules,
        )


class MOEADRoleOptimizer(NSGAIIRoleOptimizer):
    """
    Runtime activo - MOEA/D determinista con escalarización Tchebycheff.
    """

    @staticmethod
    def _normalize_objectives(fitness: Tuple[float, float, float, float, float], complexity_cost: float) -> Tuple[float, ...]:
        return tuple(list(fitness) + [float(complexity_cost)])

    @staticmethod
    def _scalarize(objectives: Tuple[float, ...], weights: np.ndarray, ideal: np.ndarray) -> float:
        diff = np.abs(np.asarray(objectives, dtype=np.float64) - ideal)
        return float(np.max(np.maximum(weights, 1e-6) * diff))

    def _make_weights(self, population: int, dimensions: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        raw = rng.random((population, dimensions), dtype=np.float32)
        raw /= np.maximum(raw.sum(axis=1, keepdims=True), 1e-6)
        return raw

    @staticmethod
    def _crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mask = rng.random(parent_a.shape[0]) > 0.5
        child = np.where(mask, parent_a, parent_b).astype(np.int8)
        if not child.any():
            child[int(rng.integers(0, child.shape[0]))] = 1
        return child

    @staticmethod
    def _mutate(genome: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
        mutated = genome.copy().astype(np.int8)
        flips = rng.random(mutated.shape[0]) < rate
        mutated[flips] = 1 - mutated[flips]
        if not mutated.any():
            mutated[int(rng.integers(0, mutated.shape[0]))] = 1
        return mutated

    @staticmethod
    def _recompute_assignment_state(
        users: Sequence[str],
        m_tx: Dict[str, Set[str]],
        final_roles: Dict[str, Set[str]],
        user_assignments: Dict[str, List[str]],
    ) -> Tuple[int, int, int, int, Dict[str, Set[str]], float]:
        covered = 0
        total = 0
        over = 0
        predicted_total = 0
        uncovered_txs: Dict[str, Set[str]] = {}
        for user in users:
            actual = m_tx.get(user, set())
            total += len(actual)
            predicted = set().union(*[final_roles[r] for r in user_assignments.get(user, [])]) if user_assignments.get(user) else set()
            covered += len(actual.intersection(predicted))
            over += len(predicted - actual)
            predicted_total += len(predicted)
            uncovered_txs[str(user)] = set(actual) - set(predicted)
        coverage_ratio = float(covered / total) if total > 0 else 0.0
        return covered, total, over, predicted_total, uncovered_txs, coverage_ratio

    @staticmethod
    def _group_gap_roles(
        uncovered_txs: Dict[str, Set[str]],
        tcode_module_map: Dict[str, str],
    ) -> List[Tuple[str, frozenset[str], List[str]]]:
        grouped: Dict[Tuple[str, frozenset[str]], Set[str]] = {}
        for user, txs in uncovered_txs.items():
            for tx in txs:
                active_users = frozenset(
                    sorted(
                        other_user
                        for other_user, other_txs in uncovered_txs.items()
                        if str(tx).upper() in other_txs
                    )
                )
                if not active_users:
                    continue
                module = str(tcode_module_map.get(str(tx).upper(), "OTHER")).upper()
                grouped.setdefault((module, active_users), set()).add(str(tx).upper())
        items = [
            (module, users_set, sorted(txs))
            for (module, users_set), txs in grouped.items()
            if users_set and txs
        ]
        items.sort(key=lambda item: (-(len(item[1]) * max(1, len(item[2]))), item[0], item[2]))
        return items

    @measure_performance()
    def optimize(
        self,
        m_tx: Dict[str, Set[str]],
        candidates: List[Set[str]],
        tcode_module_map: Dict[str, str],
        classification: Dict[str, Any] | None = None,
        semantic_links: Sequence[Tuple[str, str]] | None = None,
        community_labels: Dict[str, int] | None = None,
        client_config: Dict[str, Any] | None = None,
        grc_evaluator: GRCFunctionalRiskEvaluator | None = None,
    ) -> Tuple[Dict[str, Set[str]], Dict[str, List[str]], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]], Dict[str, str]]:
        cfg = client_config or {}
        runtime_cfg = cfg.get("runtime", {})
        thresholds = runtime_cfg.get("thresholds", {})
        flags = cfg.get("flags", {})
        population = int(thresholds.get("moead_population", 120))
        generations = int(thresholds.get("moead_generations", 120))
        neighbors = int(thresholds.get("moead_neighbors", 15))
        complexity_weight = float(thresholds.get("moead_complexity_weight", 0.35))
        max_gap_roles = int(thresholds.get("moead_max_gap_roles", cfg.get("thresholds", {}).get("nsga_max_gap_roles", 600)))
        enforce_atomic_modules = bool(flags.get("enforce_atomic_modules", True))
        min_coverage_ratio = float(cfg.get("thresholds", {}).get("nsga_min_coverage_ratio", 0.90))
        post_coverage_target = float(thresholds.get("moead_post_coverage_target", min_coverage_ratio))

        files = cfg.get("files", {})
        license_map = self._load_license_map(files.get("license_costs"))
        has_grc = grc_evaluator is not None
        has_fue = len(license_map) > 0

        noise_dict = (classification or {}).get("noise", {})
        noise_set = set(noise_dict.get("low_frequency_noise", [])) | set(noise_dict.get("ubiquitous_background", []))
        semantic = {(str(a).upper(), str(b).upper()) for a, b in (semantic_links or [])}
        users = sorted(m_tx.keys())
        candidate_blueprints = {
            "|".join(sorted(item.get("transactions", []))): item
            for item in (classification or {}).get("candidate_blueprints", [])
        }
        pool = self._build_candidate_pool(
            m_tx=m_tx,
            candidates=candidates,
            tcode_module_map=tcode_module_map,
            enforce_atomic_modules=enforce_atomic_modules,
            max_candidates=int(cfg.get("thresholds", {}).get("nsga_max_candidates", 1200)),
        )
        if not pool:
            return {}, {u: [] for u in users}, {
                "coverage_ratio": 0.0,
                "covered_items": 0,
                "total_items": int(sum(len(v) for v in m_tx.values())),
                "uncovered_items": int(sum(len(v) for v in m_tx.values())),
                "over_entitlement_ratio": 0.0,
                "num_roles": 0,
                "grc_catalog_loaded": has_grc,
                "fue_catalog_loaded": has_fue,
            }, [], {"trace_id": "MOEAD-EMPTY"}, [], {}

        if has_grc:
            for item in pool:
                item["grc_intrinsic_risks"] = grc_evaluator.intrinsic_risk_ids_from_txs(item["txs"])

        dimensions = 6
        rng = np.random.default_rng(self.seed)
        weights = self._make_weights(population, dimensions)
        neighborhood = np.argsort(np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2), axis=1)[:, : max(2, neighbors)]
        genomes = rng.integers(0, 2, size=(population, len(pool)), dtype=np.int8)
        for genome in genomes:
            if not genome.any():
                genome[int(rng.integers(0, len(pool)))] = 1

        evaluations: List[Tuple[Tuple[float, ...], Dict[str, Any]]] = []
        objective_values: List[Tuple[float, ...]] = []
        for genome in genomes:
            fitness, details = self._evaluate(genome, pool, users, m_tx, semantic, noise_set, grc_evaluator, license_map)
            complexity_cost = complexity_weight * float(
                sum(
                    len(candidate_blueprints.get("|".join(sorted(pool[idx]["txs"])), {}).get("dominant_org_signature", "").split("|"))
                    for idx in details.get("selected_idx", [])
                )
            )
            objectives = self._normalize_objectives(fitness, complexity_cost)
            evaluations.append((objectives, details))
            objective_values.append(objectives)
        ideal = np.min(np.asarray(objective_values, dtype=np.float64), axis=0)

        for _ in range(max(1, generations)):
            for i in range(population):
                peers = neighborhood[i]
                pa, pb = rng.choice(peers, size=2, replace=True)
                child = self._crossover(genomes[int(pa)], genomes[int(pb)], rng)
                child = self._mutate(child, rate=max(1.0 / len(pool), 0.01), rng=rng)
                fitness, details = self._evaluate(child, pool, users, m_tx, semantic, noise_set, grc_evaluator, license_map)
                complexity_cost = complexity_weight * float(
                    sum(
                        len(candidate_blueprints.get("|".join(sorted(pool[idx]["txs"])), {}).get("dominant_org_signature", "").split("|"))
                        for idx in details.get("selected_idx", [])
                    )
                )
                objectives = self._normalize_objectives(fitness, complexity_cost)
                ideal = np.minimum(ideal, np.asarray(objectives, dtype=np.float64))
                for j in peers:
                    incumbent_score = self._scalarize(evaluations[int(j)][0], weights[int(j)], ideal)
                    challenger_score = self._scalarize(objectives, weights[int(j)], ideal)
                    if challenger_score <= incumbent_score:
                        genomes[int(j)] = child.copy()
                        evaluations[int(j)] = (objectives, details)

        scored = []
        for genome, (objectives, details) in zip(genomes, evaluations):
            coverage_ratio = 1.0 - float(details.get("uncovered", 0)) / float(max(1, details.get("total", 1)))
            penalty = 0.0 if coverage_ratio >= min_coverage_ratio else (min_coverage_ratio - coverage_ratio)
            score = self._scalarize(objectives, np.mean(weights, axis=0), ideal) + penalty * 1e6
            scored.append((score, genome, objectives, details))
        scored.sort(key=lambda item: item[0])
        _, best_genome, best_objectives, best_details = scored[0]

        selected_idx = best_details.get("selected_idx", [])
        final_roles: Dict[str, Set[str]] = {}
        role_modules: Dict[str, str] = {}
        user_assignments: Dict[str, List[str]] = {u: [] for u in users}
        for pos, idx in enumerate(selected_idx, start=1):
            role_name = f"ROLE_{pos:04d}"
            final_roles[role_name] = set(pool[idx]["txs"])
            role_modules[role_name] = str(pool[idx]["module"]).upper()
        for user, chosen_idx in best_details.get("user_assignments_idx", {}).items():
            chosen_roles = [f"ROLE_{selected_idx.index(ix)+1:04d}" for ix in chosen_idx if ix in selected_idx]
            user_assignments[str(user)] = sorted(set(chosen_roles))

        covered, total, over, predicted_total, uncovered_txs, coverage_ratio = self._recompute_assignment_state(
            users=users,
            m_tx=m_tx,
            final_roles=final_roles,
            user_assignments=user_assignments,
        )

        next_id = len(final_roles) + 1
        added_gap_roles = 0
        gap_groups = self._group_gap_roles(uncovered_txs, tcode_module_map)
        while gap_groups and added_gap_roles < max_gap_roles and coverage_ratio < post_coverage_target:
            module, active_users, role_txs = gap_groups.pop(0)
            if not role_txs or not active_users:
                continue
            if has_grc and grc_evaluator is not None and grc_evaluator.intrinsic_risk_ids_from_txs(role_txs):
                continue
            role_name = f"ROLE_{next_id:04d}"
            next_id += 1
            final_roles[role_name] = set(role_txs)
            role_modules[role_name] = module
            for user in sorted(active_users):
                user_assignments.setdefault(user, [])
                user_assignments[user].append(role_name)
                user_assignments[user] = sorted(set(user_assignments[user]))
            added_gap_roles += 1
            covered, total, over, predicted_total, uncovered_txs, coverage_ratio = self._recompute_assignment_state(
                users=users,
                m_tx=m_tx,
                final_roles=final_roles,
                user_assignments=user_assignments,
            )
            gap_groups = self._group_gap_roles(uncovered_txs, tcode_module_map)

        coverage_report = {
            "coverage_ratio": round(float(covered / total), 6) if total > 0 else 0.0,
            "covered_items": int(covered),
            "total_items": int(total),
            "uncovered_items": int(max(0, total - covered)),
            "over_entitlement_ratio": round(float(over / predicted_total), 6) if predicted_total > 0 else 0.0,
            "num_roles": int(len(final_roles)),
            "grc_catalog_loaded": has_grc,
            "fue_catalog_loaded": has_fue,
        }

        coverage_gaps: List[Dict[str, Any]] = []
        tx_support = Counter()
        for vals in uncovered_txs.values():
            tx_support.update(vals)
        for tx, support in sorted(tx_support.items(), key=lambda item: (-item[1], item[0])):
            coverage_gaps.append(
                {
                    "tx": str(tx).upper(),
                    "support": int(support),
                    "reason": "Uncovered after MOEA/D selection",
                    "module": str(tcode_module_map.get(str(tx).upper(), "OTHER")).upper(),
                    "constraint_violation": "grc_hard" if has_grc else "",
                }
            )

        atomic_catalog: List[Dict[str, Any]] = []
        for role, txs in sorted(final_roles.items()):
            blueprint = candidate_blueprints.get("|".join(sorted(txs)), {})
            atomic_catalog.append(
                {
                    "role_id": role,
                    "module": role_modules.get(role, "OTHER"),
                    "atomicity_score": 1.0,
                    "tcode_count": int(len(txs)),
                    "support_users": int(sum(1 for user_roles in user_assignments.values() if role in user_roles)),
                    "tcodes": sorted(txs),
                    "dominant_org_signature": str(blueprint.get("dominant_org_signature", "")),
                    "related_workflows": list(blueprint.get("related_workflows", [])),
                    "grc_intrinsic_risks": list(grc_evaluator.intrinsic_risk_ids_from_txs(txs)) if has_grc and grc_evaluator is not None else [],
                }
            )

        optimizer_trace = {
            "trace_id": f"MOEAD-{self.seed:04d}-{len(pool):04d}",
            "population": int(population),
            "generations": int(generations),
            "neighbors": int(neighbors),
            "candidate_pool": int(len(pool)),
            "gap_roles_added": int(added_gap_roles),
            "best_objectives": [round(float(value), 6) for value in best_objectives],
        }
        return (
            final_roles,
            user_assignments,
            coverage_report,
            coverage_gaps,
            optimizer_trace,
            atomic_catalog,
            role_modules,
        )
