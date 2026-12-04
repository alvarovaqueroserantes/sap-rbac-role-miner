from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import tensorly as tl
    from tensorly.cp_tensor import cp_to_tensor
    from tensorly.decomposition import parafac
except Exception:  # pragma: no cover
    tl = None
    parafac = None
    cp_to_tensor = None

from utils.performance import measure_performance


class BusinessRoleTensorBuilder:
    """
    Descubre Puestos Tipo mediante tensorización Usuario x Maestro x Firma Organizativa.
    """

    def __init__(self, seed: int = 42):
        self.seed = int(seed)

    @staticmethod
    def _role_master_map(role_ancestor_map: Mapping[str, Sequence[str]]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for role, ancestors in (role_ancestor_map or {}).items():
            if ancestors:
                out[str(role)] = str(ancestors[0])
        return out

    @staticmethod
    def _role_org_signature(df_1252: pd.DataFrame) -> Dict[str, str]:
        if df_1252.empty:
            return {}
        grouped = defaultdict(list)
        for row in df_1252.fillna("").itertuples(index=False):
            role = str(getattr(row, "AGR_NAME", "")).strip()
            field = str(getattr(row, "ORG_LEVEL", "")).strip().upper()
            value = str(getattr(row, "LOW", "")).strip()
            if role and field and value:
                grouped[role].append((field, value))
        signature_map: Dict[str, str] = {}
        for role, values in grouped.items():
            ordered = sorted({(field, value) for field, value in values})
            signature_map[str(role)] = "|".join(f"{field}={value}" for field, value in ordered) if ordered else "$GLOBAL"
        return signature_map

    @staticmethod
    def _build_tensor(
        user_direct_role_map: Mapping[str, Sequence[str]],
        role_master_map: Mapping[str, str],
        role_org_signature: Mapping[str, str],
    ) -> Tuple[List[str], List[str], List[str], np.ndarray]:
        users = sorted(str(user) for user in (user_direct_role_map or {}).keys())
        masters = sorted({str(master) for master in role_master_map.values() if str(master)})
        org_signatures = sorted(
            {
                str(role_org_signature.get(role, "$GLOBAL"))
                for roles in (user_direct_role_map or {}).values()
                for role in roles
                if str(role)
            }
        )
        if not users or not masters or not org_signatures:
            return users, masters, org_signatures, np.zeros((len(users), len(masters), len(org_signatures)), dtype=np.float32)
        user_idx = {user: idx for idx, user in enumerate(users)}
        master_idx = {master: idx for idx, master in enumerate(masters)}
        org_idx = {org: idx for idx, org in enumerate(org_signatures)}
        tensor = np.zeros((len(users), len(masters), len(org_signatures)), dtype=np.float32)
        for user, roles in (user_direct_role_map or {}).items():
            for role in {str(role) for role in roles if str(role)}:
                master = role_master_map.get(role)
                if not master:
                    continue
                signature = str(role_org_signature.get(role, "$GLOBAL"))
                tensor[user_idx[str(user)], master_idx[master], org_idx[signature]] = 1.0
        return users, masters, org_signatures, tensor

    @staticmethod
    def _distinct_bukrs(df_1252: pd.DataFrame) -> int:
        if df_1252.empty or "ORG_LEVEL" not in df_1252.columns or "LOW" not in df_1252.columns:
            return 0
        mask = df_1252["ORG_LEVEL"].astype(str).str.upper() == "BUKRS"
        if not bool(mask.any()):
            return 0
        return int(df_1252.loc[mask, "LOW"].astype(str).str.strip().replace({"": np.nan}).dropna().nunique())

    @staticmethod
    def _module_floor(role_module_map: Mapping[str, str], role_master_map: Mapping[str, str]) -> int:
        modules = {
            str(role_module_map.get(role_master_map.get(role, role), role_module_map.get(role, "OTHER"))).upper()
            for role in role_master_map.keys()
        }
        modules.discard("")
        return int(len(modules))

    @staticmethod
    def _cumulative_indices(values: np.ndarray, target_mass: float) -> List[int]:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []
        arr = np.clip(arr, 0.0, None)
        total = float(arr.sum())
        if total <= 0:
            return []
        order = np.argsort(arr)[::-1]
        cumulative = 0.0
        selected: List[int] = []
        for idx in order.tolist():
            value = float(arr[idx])
            if value <= 0:
                continue
            selected.append(int(idx))
            cumulative += value
            if (cumulative / total) >= float(target_mass):
                break
        return selected

    @staticmethod
    def _select_counter_items(
        counter: Mapping[str, int],
        target_mass: float,
        min_count: int,
        max_items: int | None = None,
    ) -> List[str]:
        if not counter:
            return []
        ranked = sorted(
            (
                (str(item_id), int(count))
                for item_id, count in counter.items()
                if str(item_id) and int(count) >= int(min_count)
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if not ranked:
            return []
        total = float(sum(count for _item_id, count in ranked))
        if total <= 0:
            return []
        selected: List[str] = []
        cumulative = 0.0
        for item_id, count in ranked:
            selected.append(item_id)
            cumulative += float(count)
            if max_items is not None and len(selected) >= int(max_items):
                break
            if (cumulative / total) >= float(target_mass):
                break
        return selected

    @staticmethod
    def _choose_rank(
        scores: List[Dict[str, Any]],
        target_explained_mass: float,
        elbow_delta: float,
    ) -> int:
        if not scores:
            return 0
        ordered = sorted(scores, key=lambda item: int(item["rank"]))
        for idx, item in enumerate(ordered):
            explained_mass = float(item.get("explained_mass", 0.0))
            marginal = float(item.get("marginal_improvement", 1.0))
            if explained_mass >= float(target_explained_mass) and (idx == len(ordered) - 1 or marginal < float(elbow_delta)):
                return int(item["rank"])
        best = max(ordered, key=lambda item: (float(item.get("explained_mass", 0.0)), -int(item["rank"])))
        return int(best["rank"])

    def _fit_cp(
        self,
        tensor: np.ndarray,
        cfg: Mapping[str, Any],
        geography_floor: int,
        module_floor: int,
    ) -> Tuple[int, Dict[str, Any], Tuple[Any, Any] | None]:
        thresholds = ((cfg or {}).get("runtime", {}) or {}).get("thresholds", {})
        dims = tensor.shape
        min_rank = max(1, int(thresholds.get("tensor_business_min_rank", 2)))
        configured_max_rank = max(min_rank, int(thresholds.get("tensor_business_max_rank", 20)))
        rank_floor = max(4, geography_floor, module_floor, min_rank)
        rank_cap = max(rank_floor, configured_max_rank)
        if tensor.size == 0 or float(tensor.sum()) <= 0 or parafac is None or tl is None or cp_to_tensor is None:
            return (
                0,
                {
                    "algorithm": "cp_tensor",
                    "selected_rank": 0,
                    "candidate_scores": [],
                    "fallback": "disabled_or_empty",
                    "tensor_shape": list(dims),
                    "rank_floor": int(rank_floor),
                    "rank_cap": int(rank_cap),
                    "geography_floor": int(geography_floor),
                    "module_floor": int(module_floor),
                },
                None,
            )
        upper = max(1, int(rank_cap))
        effective_floor = min(rank_floor, upper)
        target_explained_mass = float(thresholds.get("tensor_business_target_explained_mass", 0.85))
        elbow_delta = float(thresholds.get("tensor_business_elbow_delta", 0.02))
        candidate_scores: List[Dict[str, Any]] = []
        fitted: Dict[int, Tuple[Any, Any]] = {}
        previous_mass = 0.0
        for rank in range(effective_floor, upper + 1):
            try:
                factors = parafac(
                    tl.tensor(tensor),
                    rank=rank,
                    init="svd",
                    random_state=self.seed,
                    n_iter_max=100,
                    normalize_factors=True,
                )
                reconstructed = np.asarray(cp_to_tensor(factors), dtype=np.float32)
                error = float(np.mean(np.abs(tensor - reconstructed)))
                explained_mass = max(0.0, 1.0 - error)
                marginal = max(0.0, explained_mass - previous_mass)
                previous_mass = max(previous_mass, explained_mass)
                candidate_scores.append(
                    {
                        "rank": int(rank),
                        "reconstruction_error": round(error, 6),
                        "explained_mass": round(explained_mass, 6),
                        "marginal_improvement": round(marginal, 6),
                    }
                )
                fitted[int(rank)] = factors
            except Exception as exc:  # pragma: no cover
                candidate_scores.append(
                    {
                        "rank": int(rank),
                        "reconstruction_error": None,
                        "explained_mass": None,
                        "marginal_improvement": None,
                        "error": str(exc),
                    }
                )
        valid_scores = [item for item in candidate_scores if item.get("reconstruction_error") is not None]
        selected_rank = self._choose_rank(valid_scores, target_explained_mass=target_explained_mass, elbow_delta=elbow_delta)
        selected_factors = fitted.get(int(selected_rank))
        return (
            selected_rank,
            {
                "algorithm": "cp_tensor",
                "selected_rank": int(selected_rank),
                "candidate_scores": candidate_scores,
                "tensor_shape": list(dims),
                "rank_floor": int(rank_floor),
                "rank_cap": int(rank_cap),
                "geography_floor": int(geography_floor),
                "module_floor": int(module_floor),
            },
            selected_factors,
        )

    @staticmethod
    def _normalize_factor(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        arr = np.clip(arr, 0.0, None)
        if arr.size == 0:
            return arr
        max_value = float(arr.max())
        if max_value <= 0:
            return arr
        return arr / max_value

    @staticmethod
    def _expand_roles(
        component_items: Sequence[Dict[str, Any]],
        composite_role_components: Mapping[str, Sequence[str]],
    ) -> List[str]:
        expanded: List[str] = []
        for item in component_items:
            component_type = str(item.get("component_type", ""))
            component_id = str(item.get("component_id", ""))
            if component_type == "composite":
                expanded.extend(map(str, composite_role_components.get(component_id, [])))
            elif component_type == "simple":
                expanded.append(component_id)
        return sorted({role for role in expanded if str(role)})

    @staticmethod
    def _greedy_cover_with_composites(
        remaining_roles: set[str],
        available_composites: Sequence[str],
        composite_role_components: Mapping[str, Sequence[str]],
        role_weight_map: Mapping[str, float] | None = None,
        min_cover_roles: int = 2,
    ) -> List[str]:
        selected: List[str] = []
        uncovered = set(remaining_roles)
        composite_map = {
            str(role): set(map(str, composite_role_components.get(role, [])))
            for role in available_composites
            if composite_role_components.get(role)
        }
        while uncovered:
            best_role = None
            best_cover: set[str] = set()
            best_score: tuple[float, int, int, str] | None = None
            for role, covered_roles in composite_map.items():
                if not covered_roles or not covered_roles.issubset(uncovered):
                    continue
                if len(covered_roles) < int(min_cover_roles):
                    continue
                score = (
                    float(sum(float((role_weight_map or {}).get(simple_role, 1.0)) for simple_role in covered_roles)),
                    int(len(covered_roles)),
                    -int(len(covered_roles)),
                    str(role),
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_cover = set(covered_roles)
                    best_role = role
            if best_role is None or not best_cover:
                break
            selected.append(best_role)
            uncovered -= best_cover
            composite_map.pop(best_role, None)
        return sorted(selected)

    def compress_pt_components_with_composites(
        self,
        component_items: Sequence[Dict[str, Any]],
        composite_role_components: Mapping[str, Sequence[str]],
        role_module_map: Mapping[str, str],
        role_master_map: Mapping[str, str],
        cfg: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        thresholds = ((cfg or {}).get("runtime", {}) or {}).get("thresholds", {})
        min_cover_roles = int(thresholds.get("pt_cover_min_roles_per_composite", 2))
        items = [dict(item) for item in (component_items or [])]
        structural_simples = [
            item
            for item in items
            if str(item.get("component_type", "")) == "simple" and not bool(item.get("is_exception", False))
        ]
        preserved_items = [
            item
            for item in items
            if not (str(item.get("component_type", "")) == "simple" and not bool(item.get("is_exception", False)))
        ]
        if not structural_simples:
            total = len(items)
            composite_count = sum(1 for item in items if str(item.get("component_type", "")) == "composite")
            simple_count = sum(1 for item in items if str(item.get("component_type", "")) == "simple" and not bool(item.get("is_exception", False)))
            return {
                "compressed_items": items,
                "used_composites": [],
                "residual_simples": [],
                "cover_report": {
                    "pt_components_before_cover": int(total),
                    "pt_components_after_cover": int(total),
                    "pt_used_composites": [],
                    "pt_residual_simples": [],
                    "pt_internal_composite_ratio": round(float(composite_count / max(1, total)), 6),
                    "pt_internal_simple_residual_ratio": round(float(simple_count / max(1, total)), 6),
                    "business_role_component_compression_ratio": 0.0,
                },
            }

        role_weight_map = {
            str(item.get("component_id", "")): float(item.get("weight", 1.0) or 1.0)
            for item in structural_simples
            if str(item.get("component_id", ""))
        }
        remaining_roles = set(role_weight_map.keys())
        available_composites = []
        for composite_id, component_roles in (composite_role_components or {}).items():
            component_set = {str(role) for role in component_roles if str(role)}
            if len(component_set) < int(min_cover_roles):
                continue
            if component_set and component_set.issubset(remaining_roles):
                available_composites.append(str(composite_id))

        selected_composites = self._greedy_cover_with_composites(
            remaining_roles=remaining_roles,
            available_composites=available_composites,
            composite_role_components=composite_role_components,
            role_weight_map=role_weight_map,
            min_cover_roles=min_cover_roles,
        )
        covered_by_composites = set()
        compressed_items: List[Dict[str, Any]] = list(preserved_items)
        for composite_id in selected_composites:
            component_roles = [str(role) for role in composite_role_components.get(composite_id, []) if str(role)]
            covered_by_composites.update(component_roles)
            coverage_weight = sum(role_weight_map.get(role, 1.0) for role in component_roles)
            module_counts = Counter(
                self._component_role_module(role, role_module_map, role_master_map)
                for role in component_roles
            )
            dominant_module = max(module_counts.items(), key=lambda item: (item[1], item[0]))[0] if module_counts else "OTHER"
            compressed_items.append(
                {
                    "component_type": "composite",
                    "component_id": str(composite_id),
                    "source": "post_tensor_cover",
                    "weight": round(float(coverage_weight), 6),
                    "is_exception": False,
                    "module_scope": [str(dominant_module)],
                }
            )

        residual_simple_items = []
        for item in structural_simples:
            role_id = str(item.get("component_id", ""))
            if role_id and role_id not in covered_by_composites:
                residual_simple_items.append(dict(item))
        compressed_items.extend(residual_simple_items)
        compressed_items.sort(
            key=lambda item: (
                str(item.get("component_type", "")) != "composite",
                -float(item.get("weight", 0.0) or 0.0),
                str(item.get("component_id", "")),
            )
        )

        total_before = len(items)
        total_after = len(compressed_items)
        composite_count = sum(1 for item in compressed_items if str(item.get("component_type", "")) == "composite")
        residual_simple_count = sum(
            1
            for item in compressed_items
            if str(item.get("component_type", "")) == "simple" and not bool(item.get("is_exception", False))
        )
        return {
            "compressed_items": compressed_items,
            "used_composites": sorted(selected_composites),
            "residual_simples": sorted(str(item.get("component_id", "")) for item in residual_simple_items if str(item.get("component_id", ""))),
            "cover_report": {
                "pt_components_before_cover": int(total_before),
                "pt_components_after_cover": int(total_after),
                "pt_used_composites": sorted(selected_composites),
                "pt_residual_simples": sorted(str(item.get("component_id", "")) for item in residual_simple_items if str(item.get("component_id", ""))),
                "pt_internal_composite_ratio": round(float(composite_count / max(1, total_after)), 6),
                "pt_internal_simple_residual_ratio": round(float(residual_simple_count / max(1, total_after)), 6),
                "business_role_component_compression_ratio": round(float(1.0 - (total_after / max(1, total_before))), 6),
            },
        }

    def _fallback_business_roles(
        self,
        user_direct_role_map: Mapping[str, Sequence[str]],
        user_composite_role_map: Mapping[str, Sequence[str]],
        composite_role_components: Mapping[str, Sequence[str]],
        role_master_map: Mapping[str, str],
        role_org_signature: Mapping[str, str],
        role_module_map: Mapping[str, str],
        cfg: Mapping[str, Any] | None,
        thresholds: Mapping[str, Any],
        tensor_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        min_users = int(thresholds.get("tensor_business_min_users", 2))
        pt_min_gain = int(thresholds.get("tensor_business_pt_min_gain", 2))
        grouped_users: Dict[Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], List[str]] = defaultdict(list)
        for user, roles in (user_direct_role_map or {}).items():
            direct_roles = sorted({str(role) for role in roles if str(role)})
            composites = tuple(sorted({str(role) for role in user_composite_role_map.get(user, []) if str(role)}))
            masters = tuple(sorted({str(role_master_map.get(role, "")) for role in direct_roles if str(role_master_map.get(role, ""))}))
            orgs = tuple(sorted({str(role_org_signature.get(role, "$GLOBAL")) for role in direct_roles}))
            grouped_users[(composites, masters, orgs)].append(str(user))

        business_roles: List[Dict[str, Any]] = []
        business_role_components: Dict[str, List[Dict[str, Any]]] = {}
        business_role_rows: List[Dict[str, Any]] = []
        business_role_simple_coverage: Dict[str, List[str]] = {}
        business_role_support_users: Dict[str, List[str]] = {}
        user_pt_map: Dict[str, List[str]] = {str(user): [] for user in (user_direct_role_map or {}).keys()}

        for composites, masters, orgs in sorted(grouped_users.keys()):
            support_users = sorted(grouped_users[(composites, masters, orgs)])
            if len(support_users) < min_users:
                continue
            common_roles = None
            for user in support_users:
                roles = {str(role) for role in user_direct_role_map.get(user, []) if str(role)}
                common_roles = roles if common_roles is None else common_roles.intersection(roles)
            common_roles = sorted(common_roles or [])
            covered_by_composites = set()
            component_items: List[Dict[str, Any]] = []
            for composite_id in composites:
                covered_by_composites.update(map(str, composite_role_components.get(composite_id, [])))
                component_items.append(
                    {
                        "component_type": "composite",
                        "component_id": str(composite_id),
                        "source": "deterministic_fallback",
                        "weight": 1.0,
                        "is_exception": False,
                    }
                )
            simple_exceptions = [role for role in common_roles if role not in covered_by_composites]
            for role in simple_exceptions:
                component_items.append(
                    {
                        "component_type": "simple",
                        "component_id": str(role),
                        "source": "deterministic_fallback",
                        "weight": 1.0,
                        "is_exception": True,
                    }
                )
            cover_payload = self.compress_pt_components_with_composites(
                component_items=component_items,
                composite_role_components=composite_role_components,
                role_module_map=role_module_map,
                role_master_map=role_master_map,
                cfg=cfg,
            )
            component_items = list(cover_payload.get("compressed_items", []))
            covered_simple_roles = self._expand_roles(component_items, composite_role_components)
            if len(covered_simple_roles) < pt_min_gain:
                continue
            business_role_id = f"BUSROLE_{len(business_roles) + 1:04d}"
            business_roles.append(
                {
                    "business_role_id": business_role_id,
                    "support_users": support_users,
                    "support_user_count": int(len(support_users)),
                    "dominant_masters": list(masters),
                    "org_signature": list(orgs) or ["$GLOBAL"],
                    "component_items": component_items,
                    "tensor_weight": 1.0,
                    "tensor_component_rank": int(len(business_roles) + 1),
                    "cover_report": dict(cover_payload.get("cover_report", {})),
                }
            )
            business_role_components[business_role_id] = component_items
            business_role_simple_coverage[business_role_id] = covered_simple_roles
            business_role_support_users[business_role_id] = support_users
            for item in component_items:
                business_role_rows.append(
                    {
                        "BUSINESS_ROLE": business_role_id,
                        "COMPONENT_TYPE": str(item["component_type"]),
                        "COMPONENT_ID": str(item["component_id"]),
                        "SOURCE": str(item["source"]),
                        "WEIGHT": str(item["weight"]),
                        "IS_EXCEPTION": "X" if bool(item["is_exception"]) else "",
                    }
                )
            for user in support_users:
                user_pt_map.setdefault(user, []).append(business_role_id)

        user_business_role_map: Dict[str, List[str]] = {}
        user_business_exceptions: Dict[str, List[str]] = {}
        for user, roles in (user_direct_role_map or {}).items():
            direct_roles = {str(role) for role in roles if str(role)}
            selected_pts = sorted(user_pt_map.get(str(user), []))
            covered = set()
            for pt_id in selected_pts:
                covered.update(map(str, business_role_simple_coverage.get(pt_id, [])))
            uncovered = set(direct_roles).difference(covered)
            available_composites = [
                str(role)
                for role in user_composite_role_map.get(user, [])
                if str(role)
                and str(role)
                not in {
                    str(item.get("component_id"))
                    for pt_id in selected_pts
                    for item in business_role_components.get(pt_id, [])
                    if str(item.get("component_type")) == "composite"
                }
            ]
            role_weight_map = {str(role): 1.0 for role in uncovered}
            composite_extras = self._greedy_cover_with_composites(
                uncovered,
                available_composites,
                composite_role_components,
                role_weight_map=role_weight_map,
                min_cover_roles=int(thresholds.get("pt_cover_min_roles_per_composite", 2)),
            )
            covered_by_composites = set()
            for composite_id in composite_extras:
                covered_by_composites.update(map(str, composite_role_components.get(composite_id, [])))
            simple_extras = sorted(uncovered.difference(covered_by_composites))
            exceptions = sorted(composite_extras + simple_extras)
            user_business_role_map[str(user)] = sorted(selected_pts + exceptions)
            user_business_exceptions[str(user)] = exceptions

        tensor_report = dict(tensor_report)
        tensor_report["fallback"] = "deterministic_grouping"
        tensor_report["selected_components"] = int(len(business_roles))
        return {
            "business_roles": business_roles,
            "business_role_components": business_role_components,
            "user_business_role_map": user_business_role_map,
            "user_business_exceptions": user_business_exceptions,
            "business_role_rows": business_role_rows,
            "tensor_report": tensor_report,
            "user_pt_map": user_pt_map,
            "pt_exact_users": int(sum(1 for values in user_business_exceptions.values() if not values)),
            "pt_users_with_extras": int(sum(1 for values in user_business_exceptions.values() if values)),
        }

    @staticmethod
    def _component_role_module(
        role: str,
        role_module_map: Mapping[str, str],
        role_master_map: Mapping[str, str],
    ) -> str:
        master = str(role_master_map.get(role, ""))
        module = str(role_module_map.get(role, role_module_map.get(master, "OTHER"))).upper()
        return module or "OTHER"

    def _split_component_by_module(
        self,
        dominant_masters: Sequence[str],
        dominant_orgs: Sequence[str],
        support_users: Sequence[str],
        selected_composites: Sequence[str],
        selected_simple: Sequence[str],
        composite_counter: Mapping[str, int],
        simple_counter: Mapping[str, int],
        support_user_count: int,
        composite_role_components: Mapping[str, Sequence[str]],
        role_module_map: Mapping[str, str],
        role_master_map: Mapping[str, str],
        thresholds: Mapping[str, Any],
        source: str,
        tensor_weight: float,
        tensor_component_rank: int,
    ) -> List[Dict[str, Any]]:
        min_share = float(thresholds.get("tensor_business_module_split_min_share", 0.25))
        residual_max_share = float(thresholds.get("tensor_business_module_residual_max_share", 0.20))
        internal_exception_max_count = int(thresholds.get("tensor_business_internal_exception_max_count", 3))
        internal_exception_max_ratio = float(thresholds.get("tensor_business_internal_exception_max_ratio", 0.20))

        module_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        total_weight = 0.0
        for composite_id in selected_composites:
            component_roles = [str(role) for role in composite_role_components.get(composite_id, []) if str(role)]
            if not component_roles:
                continue
            module_counts = Counter(self._component_role_module(role, role_module_map, role_master_map) for role in component_roles)
            module = max(module_counts.items(), key=lambda item: (item[1], item[0]))[0]
            weight = float(composite_counter.get(composite_id, 0)) / float(max(1, support_user_count))
            total_weight += weight
            module_buckets[module].append(
                {
                    "component_type": "composite",
                    "component_id": str(composite_id),
                    "source": source,
                    "weight": round(weight, 6),
                    "is_exception": False,
                }
            )
        for role in selected_simple:
            module = self._component_role_module(str(role), role_module_map, role_master_map)
            weight = float(simple_counter.get(role, 0)) / float(max(1, support_user_count))
            total_weight += weight
            module_buckets[module].append(
                {
                    "component_type": "simple",
                    "component_id": str(role),
                    "source": source,
                    "weight": round(weight, 6),
                    "is_exception": False,
                }
            )

        if not module_buckets:
            return []

        material_modules = []
        for module, items in module_buckets.items():
            share = sum(float(item.get("weight", 0.0)) for item in items) / float(max(total_weight, 1e-9))
            if share >= min_share:
                material_modules.append(module)
        if len(material_modules) <= 1:
            material_modules = list(module_buckets.keys())

        split_components: List[Dict[str, Any]] = []
        for module in sorted(material_modules):
            items = list(module_buckets.get(module, []))
            if not items:
                continue
            share = sum(float(item.get("weight", 0.0)) for item in items) / float(max(total_weight, 1e-9))
            if len(material_modules) > 1 and share < min_share:
                continue
            non_exception = [item for item in items if not bool(item.get("is_exception", False))]
            exception = sorted(
                [item for item in items if bool(item.get("is_exception", False))],
                key=lambda item: (-float(item.get("weight", 0.0)), str(item.get("component_id", ""))),
            )
            max_by_ratio = int(len(non_exception) * internal_exception_max_ratio)
            allowed_exception_count = min(internal_exception_max_count, max(0, max_by_ratio))
            internal_exceptions = exception[:allowed_exception_count]
            externalized_exceptions = exception[allowed_exception_count:]
            filtered_items = non_exception + internal_exceptions
            if not filtered_items:
                continue
            split_components.append(
                {
                    "module": str(module),
                    "component_items": filtered_items,
                    "external_exceptions": externalized_exceptions,
                    "share": round(float(share), 6),
                    "support_users": sorted(set(map(str, support_users))),
                    "dominant_masters": sorted(
                        {
                            str(master)
                            for master in dominant_masters
                            if str(role_module_map.get(str(master), "OTHER")).upper() == str(module).upper()
                        }
                    )
                    or sorted(dominant_masters),
                    "org_signature": sorted(dominant_orgs),
                    "tensor_weight": round(float(tensor_weight), 6),
                    "tensor_component_rank": int(tensor_component_rank),
                    "mixed_module": len(material_modules) > 1 and share < (1.0 - residual_max_share),
                }
            )
        return split_components

    @measure_performance()
    def build_business_roles(
        self,
        user_direct_role_map: Mapping[str, Sequence[str]],
        user_composite_role_map: Mapping[str, Sequence[str]],
        composite_role_components: Mapping[str, Sequence[str]],
        role_ancestor_map: Mapping[str, Sequence[str]],
        df_1252: pd.DataFrame,
        role_module_map: Mapping[str, str] | None = None,
        cfg: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        thresholds = ((cfg or {}).get("runtime", {}) or {}).get("thresholds", {})
        role_master_map = self._role_master_map(role_ancestor_map)
        role_org_signature = self._role_org_signature(df_1252)
        users, masters, org_signatures, tensor = self._build_tensor(user_direct_role_map, role_master_map, role_org_signature)
        role_module_map = {str(key): str(value).upper() for key, value in (role_module_map or {}).items()}
        geography_floor = self._distinct_bukrs(df_1252)
        module_floor = self._module_floor(role_module_map, role_master_map)
        selected_rank, tensor_report, factors = self._fit_cp(
            tensor,
            cfg or {},
            geography_floor=geography_floor,
            module_floor=module_floor,
        )

        if factors is None or selected_rank <= 0:
            return self._fallback_business_roles(
                user_direct_role_map=user_direct_role_map,
                user_composite_role_map=user_composite_role_map,
                composite_role_components=composite_role_components,
                role_master_map=role_master_map,
                role_org_signature=role_org_signature,
                role_module_map=role_module_map,
                cfg=cfg,
                thresholds=thresholds,
                tensor_report=tensor_report,
            )

        weights, factor_mats = factors
        user_factor, master_factor, org_factor = factor_mats
        user_mass = float(thresholds.get("tensor_business_user_mass", 0.80))
        master_mass = float(thresholds.get("tensor_business_master_mass", 0.85))
        org_mass = float(thresholds.get("tensor_business_org_mass", 0.85))
        min_users = int(thresholds.get("tensor_business_min_users", 2))
        min_masters = int(thresholds.get("tensor_business_min_masters", 1))
        min_orgs = int(thresholds.get("tensor_business_min_orgs", 1))
        support_ratio = float(thresholds.get("tensor_business_component_support_ratio", 0.50))
        component_mass = float(thresholds.get("tensor_business_component_mass", 0.80))
        min_component_support_users = int(thresholds.get("tensor_business_min_component_support_users", 2))
        pt_min_gain = int(thresholds.get("tensor_business_pt_min_gain", 2))

        business_roles: List[Dict[str, Any]] = []
        business_role_components: Dict[str, List[Dict[str, Any]]] = {}
        business_role_simple_coverage: Dict[str, List[str]] = {}
        business_role_support_users: Dict[str, List[str]] = {}
        business_role_rows: List[Dict[str, Any]] = []
        pre_split_components = 0
        post_split_components = 0
        pt_cover_reports: List[Dict[str, Any]] = []

        for idx in range(int(selected_rank)):
            norm_users = self._normalize_factor(user_factor[:, idx])
            norm_masters = self._normalize_factor(master_factor[:, idx])
            norm_orgs = self._normalize_factor(org_factor[:, idx])
            support_user_indices = self._cumulative_indices(norm_users, user_mass)
            dominant_master_indices = self._cumulative_indices(norm_masters, master_mass)
            dominant_org_indices = self._cumulative_indices(norm_orgs, org_mass)
            support_users = [users[pos] for pos in support_user_indices]
            dominant_masters = [masters[pos] for pos in dominant_master_indices]
            dominant_orgs = [org_signatures[pos] for pos in dominant_org_indices]
            if len(support_users) < min_users or len(dominant_masters) < min_masters or len(dominant_orgs) < min_orgs:
                continue
            pre_split_components += 1

            composite_counter = Counter()
            for user in support_users:
                composite_counter.update(map(str, user_composite_role_map.get(user, [])))
            composite_min_support = max(min_component_support_users, int(np.ceil(len(support_users) * support_ratio)))
            selected_composites = self._select_counter_items(
                composite_counter,
                target_mass=component_mass,
                min_count=composite_min_support,
            )

            expanded_simple_roles = set()
            for composite_id in selected_composites:
                expanded_simple_roles.update(map(str, composite_role_components.get(composite_id, [])))

            simple_counter = Counter()
            for user in support_users:
                direct_roles = {str(role) for role in user_direct_role_map.get(user, []) if str(role)}
                for role in direct_roles:
                    if role in expanded_simple_roles:
                        continue
                    if role_master_map.get(role) in dominant_masters and role_org_signature.get(role, "$GLOBAL") in dominant_orgs:
                        simple_counter[role] += 1
            simple_min_support = max(min_component_support_users, int(np.ceil(len(support_users) * support_ratio)))
            selected_simple = self._select_counter_items(
                simple_counter,
                target_mass=component_mass,
                min_count=simple_min_support,
            )
            split_components = self._split_component_by_module(
                dominant_masters=dominant_masters,
                dominant_orgs=dominant_orgs,
                support_users=support_users,
                selected_composites=selected_composites,
                selected_simple=selected_simple,
                composite_counter=composite_counter,
                simple_counter=simple_counter,
                support_user_count=len(support_users),
                composite_role_components=composite_role_components,
                role_module_map=role_module_map,
                role_master_map=role_master_map,
                thresholds=thresholds,
                source="cp_tensor",
                tensor_weight=float(weights[idx]) if weights is not None else 1.0,
                tensor_component_rank=int(idx + 1),
            )
            post_split_components += len(split_components)
            for split_component in split_components:
                cover_payload = self.compress_pt_components_with_composites(
                    component_items=list(split_component.get("component_items", [])),
                    composite_role_components=composite_role_components,
                    role_module_map=role_module_map,
                    role_master_map=role_master_map,
                    cfg=cfg,
                )
                component_items = list(cover_payload.get("compressed_items", []))
                covered_simple_roles = self._expand_roles(component_items, composite_role_components)
                if len(covered_simple_roles) < pt_min_gain:
                    continue
                business_role_id = f"BUSROLE_{len(business_roles) + 1:04d}"
                cover_report = dict(cover_payload.get("cover_report", {}))
                pt_cover_reports.append({"business_role_id": business_role_id, **cover_report})
                business_roles.append(
                    {
                        "business_role_id": business_role_id,
                        "support_users": sorted(split_component.get("support_users", [])),
                        "support_user_count": int(len(split_component.get("support_users", []))),
                        "dominant_masters": sorted(split_component.get("dominant_masters", [])),
                        "org_signature": sorted(split_component.get("org_signature", [])),
                        "module_scope": [str(split_component.get("module", "OTHER"))],
                        "component_items": component_items,
                        "tensor_weight": round(float(split_component.get("tensor_weight", 1.0)), 6),
                        "tensor_component_rank": int(split_component.get("tensor_component_rank", idx + 1)),
                        "cover_report": cover_report,
                    }
                )
                business_role_components[business_role_id] = component_items
                business_role_simple_coverage[business_role_id] = covered_simple_roles
                business_role_support_users[business_role_id] = sorted(split_component.get("support_users", []))
                for item in component_items:
                    business_role_rows.append(
                        {
                            "BUSINESS_ROLE": business_role_id,
                            "COMPONENT_TYPE": str(item["component_type"]),
                            "COMPONENT_ID": str(item["component_id"]),
                            "SOURCE": str(item["source"]),
                            "WEIGHT": str(item["weight"]),
                            "IS_EXCEPTION": "X" if bool(item["is_exception"]) else "",
                        }
                    )

        if not business_roles:
            tensor_report["selected_components"] = 0
            tensor_report["pre_split_components"] = int(pre_split_components)
            tensor_report["post_module_split_components"] = int(post_split_components)
            tensor_report["fallback"] = "cp_no_viable_components"
            fallback_payload = self._fallback_business_roles(
                user_direct_role_map=user_direct_role_map,
                user_composite_role_map=user_composite_role_map,
                composite_role_components=composite_role_components,
                role_master_map=role_master_map,
                role_org_signature=role_org_signature,
                role_module_map=role_module_map,
                cfg=cfg,
                thresholds=thresholds,
                tensor_report=tensor_report,
            )
            return fallback_payload

        user_pt_map: Dict[str, List[str]] = {str(user): [] for user in users}
        user_business_role_map: Dict[str, List[str]] = {}
        user_business_exceptions: Dict[str, List[str]] = {}
        pt_exact_users = 0
        pt_users_with_extras = 0
        pt_plus_composite_users = 0
        pt_plus_simple_users = 0
        extras_per_user: List[int] = []

        for user in users:
            direct_roles = {str(role) for role in user_direct_role_map.get(user, []) if str(role)}
            available_pts = []
            for business_role in business_roles:
                pt_id = str(business_role["business_role_id"])
                if user not in business_role_support_users.get(pt_id, []):
                    continue
                covered = direct_roles.intersection(set(business_role_simple_coverage.get(pt_id, [])))
                if covered:
                    available_pts.append((pt_id, covered, float(business_role.get("tensor_weight", 0.0))))
            available_pts.sort(key=lambda item: (-len(item[1]), -item[2], item[0]))
            selected_pts: List[str] = []
            uncovered = set(direct_roles)
            for pt_id, covered, _weight in available_pts:
                overlap = covered.intersection(uncovered)
                if len(overlap) >= pt_min_gain or (not selected_pts and overlap):
                    selected_pts.append(pt_id)
                    uncovered -= overlap
            user_pt_map[user] = sorted(selected_pts)

            available_composites = [
                str(role)
                for role in user_composite_role_map.get(user, [])
                if str(role) not in {
                    str(item.get("component_id"))
                    for pt_id in selected_pts
                    for item in business_role_components.get(pt_id, [])
                    if str(item.get("component_type")) == "composite"
                }
            ]
            composite_extras = self._greedy_cover_with_composites(uncovered, available_composites, composite_role_components)
            covered_by_composites = set()
            for composite_id in composite_extras:
                covered_by_composites.update(map(str, composite_role_components.get(composite_id, [])))
            simple_extras = sorted(uncovered.difference(covered_by_composites))
            exceptions = sorted(composite_extras + simple_extras)
            user_business_role_map[user] = sorted(selected_pts + exceptions)
            user_business_exceptions[user] = exceptions
            extras_per_user.append(len(exceptions))
            if selected_pts and not exceptions:
                pt_exact_users += 1
            if selected_pts and exceptions:
                pt_users_with_extras += 1
            if composite_extras:
                pt_plus_composite_users += 1
            if simple_extras:
                pt_plus_simple_users += 1

        tensor_report["selected_components"] = int(len(business_roles))
        tensor_report["pre_split_components"] = int(pre_split_components)
        tensor_report["post_module_split_components"] = int(post_split_components)
        tensor_report["pt_cover_reports"] = pt_cover_reports
        return {
            "business_roles": business_roles,
            "business_role_components": business_role_components,
            "user_business_role_map": user_business_role_map,
            "user_business_exceptions": user_business_exceptions,
            "business_role_rows": business_role_rows,
            "tensor_report": tensor_report,
            "user_pt_map": user_pt_map,
            "pt_exact_users": int(pt_exact_users),
            "pt_users_with_extras": int(pt_users_with_extras),
            "pt_plus_composite_users": int(pt_plus_composite_users),
            "pt_plus_simple_users": int(pt_plus_simple_users),
            "avg_extras_per_user": round(float(np.mean(extras_per_user)) if extras_per_user else 0.0, 6),
        }
