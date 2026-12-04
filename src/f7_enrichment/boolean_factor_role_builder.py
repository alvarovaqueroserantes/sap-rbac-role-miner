from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from utils.performance import measure_performance


@dataclass
class _BMFComponent:
    role_indices: List[int]
    user_indices: List[int]
    gain: int
    mdl_score: float = 0.0


class BooleanFactorRoleBuilder:
    """
    Factorización booleana discreta y solapada para generar roles compuestos funcionales.
    """

    def __init__(self, seed: int = 42):
        self.seed = int(seed)

    @staticmethod
    def _matrix(user_direct_role_map: Mapping[str, Sequence[str]]) -> Tuple[List[str], List[str], np.ndarray]:
        users = sorted(str(user) for user in (user_direct_role_map or {}).keys())
        roles = sorted({str(role) for values in (user_direct_role_map or {}).values() for role in values if str(role)})
        if not users or not roles:
            return users, roles, np.zeros((len(users), len(roles)), dtype=np.int8)
        role_index = {role: idx for idx, role in enumerate(roles)}
        matrix = np.zeros((len(users), len(roles)), dtype=np.int8)
        for user_idx, user in enumerate(users):
            for role in sorted({str(role) for role in user_direct_role_map.get(user, []) if str(role)}):
                col = role_index.get(role)
                if col is not None:
                    matrix[user_idx, col] = 1
        return users, roles, matrix

    @staticmethod
    def _eligible_users(matrix: np.ndarray, role_indices: Sequence[int]) -> List[int]:
        if matrix.size == 0 or not role_indices:
            return []
        subset = matrix[:, list(role_indices)]
        mask = np.all(subset == 1, axis=1)
        return np.flatnonzero(mask).astype(int).tolist()

    def _extract_component(
        self,
        matrix: np.ndarray,
        residual: np.ndarray,
        seed_col: int,
        role_support_ratio: float,
        user_coverage_ratio: float,
        min_users: int,
        min_roles: int,
        max_iter: int = 6,
    ) -> _BMFComponent | None:
        if residual.sum() <= 0:
            return None
        role_support = residual[:, int(seed_col)].sum()
        if int(role_support) < min_users:
            return None
        user_mask = residual[:, seed_col] == 1
        role_mask = np.zeros((matrix.shape[1],), dtype=bool)
        role_mask[seed_col] = True

        for _ in range(max_iter):
            active_users = np.flatnonzero(user_mask).astype(int).tolist()
            if len(active_users) < min_users:
                return None
            role_density = matrix[user_mask].mean(axis=0)
            new_role_mask = role_density >= float(role_support_ratio)
            new_role_mask[seed_col] = True
            if int(new_role_mask.sum()) < min_roles:
                top_roles = np.argsort(role_density)[::-1][: max(min_roles, 1)]
                new_role_mask = np.zeros_like(new_role_mask, dtype=bool)
                new_role_mask[top_roles] = True
                new_role_mask[seed_col] = True

            role_indices = np.flatnonzero(new_role_mask).astype(int).tolist()
            coverage = matrix[:, role_indices].mean(axis=1) if role_indices else np.zeros((matrix.shape[0],), dtype=float)
            new_user_mask = coverage >= float(user_coverage_ratio)
            if np.array_equal(new_user_mask, user_mask) and np.array_equal(new_role_mask, role_mask):
                user_mask = new_user_mask
                role_mask = new_role_mask
                break
            user_mask = new_user_mask
            role_mask = new_role_mask

        role_indices = np.flatnonzero(role_mask).astype(int).tolist()
        while len(role_indices) > min_roles:
            eligible_users = self._eligible_users(matrix, role_indices)
            if len(eligible_users) >= min_users:
                break
            role_density = matrix[user_mask][:, role_indices].mean(axis=0)
            drop_pos = int(np.argmin(role_density))
            role_indices.pop(drop_pos)
        if len(role_indices) < min_roles:
            return None
        user_indices = self._eligible_users(matrix, role_indices)
        if len(user_indices) < min_users or len(role_indices) < min_roles:
            return None
        cover = matrix[np.ix_(user_indices, role_indices)]
        gain = int(cover.sum())
        if gain <= 0:
            return None
        return _BMFComponent(role_indices=role_indices, user_indices=user_indices, gain=gain)

    @staticmethod
    def _reconstruction_stats(matrix: np.ndarray, components: Sequence[_BMFComponent]) -> Tuple[float, float]:
        if matrix.size == 0 or matrix.sum() <= 0 or not components:
            return 0.0, 1.0
        reconstruction = np.zeros_like(matrix, dtype=np.int8)
        for component in components:
            reconstruction[np.ix_(component.user_indices, component.role_indices)] = 1
        covered = int(((reconstruction == 1) & (matrix == 1)).sum())
        false_positive = int(((reconstruction == 1) & (matrix == 0)).sum())
        false_negative = int(((reconstruction == 0) & (matrix == 1)).sum())
        reconstruction_coverage = float(covered) / float(matrix.sum()) if matrix.sum() > 0 else 0.0
        reconstruction_error = float(false_positive + false_negative) / float(matrix.size) if matrix.size > 0 else 0.0
        return reconstruction_coverage, reconstruction_error

    @staticmethod
    def _select_rank(
        candidate_scores: Sequence[Dict[str, Any]],
        target_min_rank: int,
        target_max_rank: int,
        target_coverage: float,
    ) -> Tuple[int, float]:
        if not candidate_scores:
            return 0, 0.0
        in_window = [
            item
            for item in candidate_scores
            if int(item.get("rank", 0)) >= int(target_min_rank) and int(item.get("rank", 0)) <= int(target_max_rank)
        ]
        covered = [item for item in in_window if float(item.get("reconstruction_coverage", 0.0)) >= float(target_coverage)]
        if covered:
            selected = min(covered, key=lambda item: (int(item["rank"]), float(item.get("mdl_score", 0.0))))
            return int(selected["rank"]), float(selected.get("mdl_score", 0.0))
        if in_window:
            selected = max(
                in_window,
                key=lambda item: (float(item.get("reconstruction_coverage", 0.0)), -int(item["rank"]), -float(item.get("mdl_score", 0.0))),
            )
            return int(selected["rank"]), float(selected.get("mdl_score", 0.0))
        selected = max(
            candidate_scores,
            key=lambda item: (float(item.get("reconstruction_coverage", 0.0)), -int(item["rank"]), -float(item.get("mdl_score", 0.0))),
        )
        return int(selected["rank"]), float(selected.get("mdl_score", 0.0))

    @staticmethod
    def _mdl_score(
        matrix: np.ndarray,
        components: Sequence[_BMFComponent],
        lambda_rank: float,
        lambda_usage: float,
        lambda_size: float,
    ) -> float:
        if not components:
            return float(matrix.sum())
        reconstruction = np.zeros_like(matrix, dtype=np.int8)
        user_usage = 0
        component_size = 0
        for component in components:
            user_usage += len(component.user_indices)
            component_size += len(component.role_indices)
            reconstruction[np.ix_(component.user_indices, component.role_indices)] = 1
        false_positive = int(((reconstruction == 1) & (matrix == 0)).sum())
        false_negative = int(((reconstruction == 0) & (matrix == 1)).sum())
        error = false_positive + false_negative
        complexity = (
            float(lambda_rank) * len(components)
            + float(lambda_usage) * user_usage
            + float(lambda_size) * component_size
        )
        return float(error + complexity)

    @staticmethod
    def _component_overlap(components: Sequence[_BMFComponent]) -> float:
        if not components:
            return 0.0
        role_frequency: Dict[int, int] = {}
        for component in components:
            for role_idx in component.role_indices:
                role_frequency[role_idx] = role_frequency.get(role_idx, 0) + 1
        if not role_frequency:
            return 0.0
        return float(sum(role_frequency.values())) / float(len(role_frequency))

    @measure_performance()
    def build_composite_roles(
        self,
        user_direct_role_map: Mapping[str, Sequence[str]],
        role_module_map: Mapping[str, str],
        cfg: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        runtime_cfg = ((cfg or {}).get("runtime", {}) or {}).get("thresholds", {})
        users, roles, matrix = self._matrix(user_direct_role_map)
        if matrix.size == 0 or matrix.sum() == 0:
            return {
                "composite_roles": [],
                "composite_role_components": {},
                "user_composite_role_map": {},
                "agr_agrs_rows": [],
                "factorization_report": {
                    "algorithm": "boolean_matrix_factorization",
                    "selected_rank": 0,
                    "mdl_score": 0.0,
                    "candidate_scores": [],
                    "matrix_shape": [len(users), len(roles)],
                    "overlap_degree": 0.0,
                    "reconstruction_coverage": 0.0,
                },
            }

        min_rank = int(runtime_cfg.get("bmf_min_rank", 2))
        max_rank = int(runtime_cfg.get("bmf_max_rank", min(len(users), len(roles))))
        target_min_rank = int(runtime_cfg.get("bmf_target_min_rank", 5))
        target_max_rank = int(runtime_cfg.get("bmf_target_max_rank", 15))
        role_support_ratio = float(runtime_cfg.get("bmf_role_support_ratio", 0.60))
        user_coverage_ratio = float(runtime_cfg.get("bmf_user_coverage_ratio", 0.60))
        min_users = int(runtime_cfg.get("bmf_min_component_users", 2))
        min_roles = int(runtime_cfg.get("bmf_min_component_roles", 2))
        lambda_rank = float(runtime_cfg.get("bmf_mdl_lambda_rank", 1.0))
        lambda_usage = float(runtime_cfg.get("bmf_mdl_lambda_usage", 0.20))
        lambda_size = float(runtime_cfg.get("bmf_mdl_lambda_size", 0.35))
        target_reconstruction_coverage = float(runtime_cfg.get("bmf_target_reconstruction_coverage", 0.55))
        seed_bank_multiplier = max(1, int(runtime_cfg.get("bmf_seed_bank_multiplier", 4)))

        residual = matrix.copy()
        extracted: List[_BMFComponent] = []
        seen_role_sets = set()
        upper_bound = max(min_rank, min(max_rank, matrix.shape[1]))
        candidate_bank_cap = max(upper_bound, target_max_rank) * seed_bank_multiplier
        while len(extracted) < candidate_bank_cap and residual.sum() > 0:
            role_support = np.asarray(residual.sum(axis=0)).reshape(-1)
            ranked_seed_cols = np.argsort(role_support)[::-1].tolist()
            found_component = False
            for seed_col in ranked_seed_cols:
                if int(role_support[seed_col]) < min_users:
                    continue
                component = self._extract_component(
                    matrix=matrix,
                    residual=residual,
                    seed_col=int(seed_col),
                    role_support_ratio=role_support_ratio,
                    user_coverage_ratio=user_coverage_ratio,
                    min_users=min_users,
                    min_roles=min_roles,
                )
                if component is None:
                    residual[:, int(seed_col)] = 0
                    continue
                key = tuple(component.role_indices)
                if key in seen_role_sets:
                    residual[:, int(seed_col)] = 0
                    continue
                seen_role_sets.add(key)
                extracted.append(component)
                residual[np.ix_(component.user_indices, component.role_indices)] = 0
                found_component = True
                break
            if not found_component:
                break

        if not extracted:
            return {
                "composite_roles": [],
                "composite_role_components": {},
                "user_composite_role_map": {str(user): [] for user in users},
                "agr_agrs_rows": [],
                "factorization_report": {
                    "algorithm": "boolean_matrix_factorization",
                    "selected_rank": 0,
                    "mdl_score": float(matrix.sum()),
                    "candidate_scores": [],
                    "matrix_shape": [len(users), len(roles)],
                    "candidate_bank_size": 0,
                    "target_rank_range": [int(target_min_rank), int(target_max_rank)],
                    "overlap_degree": 0.0,
                    "reconstruction_error": 1.0,
                    "reconstruction_coverage": 0.0,
                    "marginal_gain_by_rank": [],
                },
            }

        candidate_scores: List[Dict[str, Any]] = []
        marginal_gain_by_rank: List[Dict[str, Any]] = []
        previous_coverage = 0.0
        for rank in range(1, len(extracted) + 1):
            score = self._mdl_score(matrix, extracted[:rank], lambda_rank, lambda_usage, lambda_size)
            coverage, error = self._reconstruction_stats(matrix, extracted[:rank])
            candidate_scores.append(
                {
                    "rank": rank,
                    "mdl_score": round(float(score), 6),
                    "reconstruction_coverage": round(float(coverage), 6),
                    "reconstruction_error": round(float(error), 6),
                }
            )
            marginal_gain_by_rank.append(
                {
                    "rank": rank,
                    "coverage_gain": round(float(coverage - previous_coverage), 6),
                }
            )
            previous_coverage = coverage
        selected_rank, selected_score = self._select_rank(
            candidate_scores=candidate_scores,
            target_min_rank=min(target_min_rank, len(extracted)),
            target_max_rank=min(target_max_rank, len(extracted)),
            target_coverage=target_reconstruction_coverage,
        )
        selected = extracted[:selected_rank]

        reconstruction = np.zeros_like(matrix, dtype=np.int8)
        composite_roles: List[Dict[str, Any]] = []
        composite_role_components: Dict[str, List[str]] = {}
        user_composite_role_map: Dict[str, List[str]] = {str(user): [] for user in users}
        agr_agrs_rows: List[Dict[str, str]] = []
        for idx, component in enumerate(selected, start=1):
            component_roles = [roles[col] for col in component.role_indices]
            support_users = [users[row] for row in self._eligible_users(matrix, component.role_indices)]
            if len(component_roles) < min_roles or len(support_users) < min_users:
                continue
            composite_id = f"COMP_BMF_{idx:04d}"
            reconstruction[np.ix_([users.index(u) for u in support_users], component.role_indices)] = 1
            composite_role_components[composite_id] = sorted(component_roles)
            modules = sorted({str(role_module_map.get(role, "OTHER")).upper() for role in component_roles})
            coverage_gain = int(matrix[np.ix_([users.index(u) for u in support_users], component.role_indices)].sum())
            composite_roles.append(
                {
                    "composite_role_id": composite_id,
                    "component_roles": sorted(component_roles),
                    "support_users": sorted(support_users),
                    "support_user_count": int(len(support_users)),
                    "module": modules[0] if len(modules) == 1 else "MIXED",
                    "module_scope": modules,
                    "mdl_rank": int(idx),
                    "coverage_gain": int(coverage_gain),
                }
            )
            for user in support_users:
                user_composite_role_map.setdefault(str(user), []).append(composite_id)
            for role in sorted(component_roles):
                agr_agrs_rows.append(
                    {
                        "AGR_NAME": composite_id,
                        "CHILD_AGR": str(role),
                        "COMPONENT_TYPE": "derived_role",
                        "SOURCE": "bmf_factorization",
                        "CONFIDENCE": "1.0",
                    }
                )

        overlap_degree = self._component_overlap(selected)
        for item in composite_roles:
            item["overlap_degree"] = round(float(overlap_degree), 6)
        reconstruction_coverage, reconstruction_error = self._reconstruction_stats(matrix, selected)
        return {
            "composite_roles": composite_roles,
            "composite_role_components": composite_role_components,
            "user_composite_role_map": {
                user: sorted(set(values)) for user, values in sorted(user_composite_role_map.items())
            },
            "agr_agrs_rows": agr_agrs_rows,
            "factorization_report": {
                "algorithm": "boolean_matrix_factorization",
                "selected_rank": int(len(composite_roles)),
                "mdl_score": round(float(selected_score or 0.0), 6),
                "candidate_scores": candidate_scores,
                "matrix_shape": [len(users), len(roles)],
                "candidate_bank_size": int(len(extracted)),
                "target_rank_range": [int(target_min_rank), int(target_max_rank)],
                "overlap_degree": round(float(overlap_degree), 6),
                "reconstruction_error": round(float(reconstruction_error), 6),
                "reconstruction_coverage": round(float(reconstruction_coverage), 6),
                "marginal_gain_by_rank": marginal_gain_by_rank,
                "num_components": int(len(composite_roles)),
                "num_users": int(len(users)),
                "num_roles": int(len(roles)),
            },
        }
