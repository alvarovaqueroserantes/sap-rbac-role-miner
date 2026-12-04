from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Set, Tuple

import pandas as pd

from src.f1_data_loader.grc_catalog import GRCFunctionalRiskEvaluator, build_role_org_map

try:
    from utils.performance import measure_performance
except Exception:  # pragma: no cover
    def measure_performance():
        def _decorator(func):
            return func

        return _decorator


class HierarchyLatticeBuilder:
    """
    Fase 4 - Jerarquía N-dimensional por Posets/Hasse.
    """

    @staticmethod
    def _constraint_set(df_1252: pd.DataFrame) -> Dict[str, Set[str]]:
        out: Dict[str, Set[str]] = defaultdict(set)
        for row in df_1252.itertuples(index=False):
            role = str(getattr(row, "AGR_NAME"))
            field = str(getattr(row, "ORG_LEVEL")).strip().upper()
            val = str(getattr(row, "LOW")).strip()
            if not field or not val:
                continue
            out[role].add(f"{field}={val}")
        return out

    @staticmethod
    def _support_by_derived(df_users: pd.DataFrame) -> Dict[str, int]:
        if df_users.empty:
            return {}
        return df_users.groupby("AGR_NAME", observed=True)["UNAME"].nunique().astype(int).to_dict()

    @staticmethod
    def _roles_by_user(df_users: pd.DataFrame) -> Dict[str, List[str]]:
        if df_users.empty:
            return {}
        grouped = df_users.groupby("UNAME", observed=True)["AGR_NAME"].agg(lambda values: sorted({str(v) for v in values if str(v)}))
        return grouped.to_dict()

    @staticmethod
    def _over_ratio_for_roles(
        users: Sequence[str],
        user_roles: Dict[str, List[str]],
        role_tcodes: Dict[str, List[str]],
        user_actual_tcodes: Dict[str, Sequence[str]],
    ) -> float:
        covered = 0
        predicted_total = 0
        actual_total = 0
        for user in users:
            actual = {str(tx).upper() for tx in user_actual_tcodes.get(str(user), [])}
            predicted: Set[str] = set()
            for role in user_roles.get(str(user), []):
                predicted.update({str(tx).upper() for tx in role_tcodes.get(str(role), [])})
            covered += len(actual.intersection(predicted))
            predicted_total += len(predicted)
            actual_total += len(actual)
        if predicted_total <= 0 or actual_total <= 0:
            return 0.0
        over = max(0, predicted_total - covered)
        return float(over / predicted_total)

    def _collapse_is_safe(
        self,
        role: str,
        parent: str,
        user_roles: Dict[str, List[str]],
        role_tcodes: Dict[str, List[str]],
        role_org_map: Dict[str, Dict[str, List[str]]],
        user_actual_tcodes: Dict[str, Sequence[str]],
        grc_evaluator: GRCFunctionalRiskEvaluator | None,
        su24_dict: Dict[str, Any] | None,
        over_ratio_cap: float,
    ) -> Tuple[bool, Dict[str, Any]]:
        impacted_users = sorted(user for user, roles in user_roles.items() if role in roles)
        if not impacted_users:
            return False, {"reason": "no_impacted_users"}
        if parent not in role_org_map:
            return False, {"reason": "parent_without_org_signature"}

        simulated_user_roles = {user: list(roles) for user, roles in user_roles.items()}
        for user in impacted_users:
            updated = [parent if current == role else current for current in simulated_user_roles.get(user, [])]
            simulated_user_roles[user] = sorted(set(updated))

        if grc_evaluator is not None and su24_dict is not None:
            for user in impacted_users:
                result = grc_evaluator.evaluate_assignment(
                    roles=simulated_user_roles.get(user, []),
                    role_tcodes=role_tcodes,
                    role_org_map=role_org_map,
                    su24_dict=su24_dict,
                    user_actual_tcodes=user_actual_tcodes.get(str(user), []),
                )
                if result.get("status") != "sat":
                    return False, {
                        "reason": "grc_unsat_after_collapse",
                        "user": str(user),
                        "violated_risks": list(result.get("violated_risks", [])),
                    }

        over_ratio = self._over_ratio_for_roles(
            users=impacted_users,
            user_roles=simulated_user_roles,
            role_tcodes=role_tcodes,
            user_actual_tcodes=user_actual_tcodes,
        )
        if over_ratio > over_ratio_cap:
            return False, {
                "reason": "over_entitlement_cap_exceeded",
                "over_entitlement_ratio": round(float(over_ratio), 6),
            }
        return True, {
            "reason": "safe_collapse",
            "over_entitlement_ratio": round(float(over_ratio), 6),
            "impacted_users": impacted_users,
        }

    @measure_performance()
    def build(
        self,
        graph_data: Dict[str, Any],
        org_level_order: List[str] | None = None,
    ) -> Dict[str, Any]:
        df_define: pd.DataFrame = graph_data.get("NEW_AGR_DEFINE", pd.DataFrame()).copy()
        df_1252: pd.DataFrame = graph_data.get("NEW_AGR_1252", pd.DataFrame()).copy()
        df_users: pd.DataFrame = graph_data.get("NEW_AGR_USERS_DERIVED_TECH", pd.DataFrame()).copy()
        role_tcodes: Dict[str, List[str]] = graph_data.get("role_tcodes", {})
        role_user_map: Dict[str, List[str]] = graph_data.get("role_user_map", {})
        org_level_order = [str(x).upper() for x in (org_level_order or ["BUKRS", "WERKS", "EKORG"])]

        if df_define.empty:
            return {"tree_view": [], "flat_view": {"nodes": [], "edges": []}}

        constraints = self._constraint_set(df_1252)
        supports = self._support_by_derived(df_users)
        confidences = (
            df_1252.groupby("AGR_NAME", observed=True)["CONFIDENCE"].max().astype(float).to_dict()
            if ("CONFIDENCE" in df_1252.columns and not df_1252.empty)
            else {}
        )

        parents: Dict[str, str] = {}
        children_map: Dict[str, List[str]] = defaultdict(list)
        derived_roles: Set[str] = set()
        for row in df_define.itertuples(index=False):
            child = str(getattr(row, "AGR_NAME"))
            parent = str(getattr(row, "PARENT_AGR"))
            parents[child] = parent
            children_map[parent].append(child)
            derived_roles.add(child)

        root_masters = sorted({p for p in parents.values() if p and p not in derived_roles})

        node_index: Dict[str, Dict[str, Any]] = {}
        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        tree_payload: List[Dict[str, Any]] = []

        # Create derived nodes first.
        for child in sorted(derived_roles):
            parent = parents.get(child, "")
            org_levels: Dict[str, List[str]] = defaultdict(list)
            subset = df_1252[df_1252["AGR_NAME"] == child]
            for row in subset.itertuples(index=False):
                org_levels[str(getattr(row, "ORG_LEVEL"))].append(str(getattr(row, "LOW")))
            ordered_org: Dict[str, List[str]] = {}
            for field in org_level_order:
                if field in org_levels:
                    ordered_org[field] = sorted(set(org_levels[field]))
            for field, vals in sorted(org_levels.items()):
                if field not in ordered_org:
                    ordered_org[field] = sorted(set(vals))
            node = {
                "role_id": child,
                "parent_role": parent,
                "role_type": "DERIVED",
                "role_kind": "derived",
                "org_levels": ordered_org,
                "constraints": sorted(list(constraints.get(child, set()))),
                "confidence": round(float(confidences.get(child, 0.0)), 6),
                "support_users": int(supports.get(child, 0)),
                "alternate_parents": [],
                "derivatives": [],
            }
            node_index[child] = node
            nodes.append(node)
            edges.append({"from": parent, "to": child, "edge_type": "subsumption"})

        # Build nested hierarchy rooted at masters.
        for master in root_masters:
            root = {
                "role_id": master,
                "role_type": "MASTER",
                "role_kind": "master",
                "transactions": sorted(set(role_tcodes.get(master, []))),
                "support_users": int(len(role_user_map.get(master, []))),
                "derivatives": [],
            }
            queue = [master]
            while queue:
                parent = queue.pop(0)
                for child in sorted(set(children_map.get(parent, []))):
                    child_node = node_index.get(child)
                    if child_node is None:
                        continue
                    if parent == master:
                        root["derivatives"].append(child_node)
                    else:
                        parent_node = node_index.get(parent)
                        if parent_node is not None:
                            parent_node["derivatives"].append(child_node)
                    queue.append(child)

            tree_payload.append(root)
            nodes.append(
                {
                    "role_id": master,
                    "role_type": "MASTER",
                    "role_kind": "master",
                    "transactions": sorted(set(role_tcodes.get(master, []))),
                    "support_users": int(len(role_user_map.get(master, []))),
                    "derivatives_count": int(len(root["derivatives"])),
                }
            )

        return {"tree_view": tree_payload, "flat_view": {"nodes": nodes, "edges": edges}}

    @measure_performance()
    def build_hierarchy(
        self,
        graph_data: Dict[str, Any],
        org_level_order: List[str] | None = None,
        runtime_cfg: Dict[str, Any] | None = None,
        grc_evaluator: GRCFunctionalRiskEvaluator | None = None,
        su24_dict: Dict[str, Any] | None = None,
        user_actual_tcodes: Dict[str, Sequence[str]] | None = None,
    ) -> Dict[str, Any]:
        cfg = runtime_cfg or {}
        thresholds = cfg.get("thresholds", {})
        org_level_order = [str(x).upper() for x in (org_level_order or ["BUKRS", "WERKS", "EKORG"])]
        df_define: pd.DataFrame = graph_data.get("NEW_AGR_DEFINE", pd.DataFrame()).copy()
        df_1252: pd.DataFrame = graph_data.get("NEW_AGR_1252", pd.DataFrame()).copy()
        df_users: pd.DataFrame = graph_data.get("NEW_AGR_USERS_DERIVED_TECH", pd.DataFrame()).copy()
        role_tcodes: Dict[str, List[str]] = {
            str(role): sorted({str(tx).upper() for tx in txs})
            for role, txs in (graph_data.get("role_tcodes", {}) or {}).items()
        }
        role_user_map: Dict[str, List[str]] = graph_data.get("role_user_map", {})
        user_roles = self._roles_by_user(df_users)
        role_org_map = build_role_org_map(df_1252)
        user_actual_tcodes = {str(user): list(values) for user, values in (user_actual_tcodes or {}).items()}
        if df_define.empty or df_users.empty:
            base = self.build(graph_data, org_level_order=org_level_order)
            base["iceberg_pruning_report"] = []
            base["iceberg_preserved_exceptions"] = []
            base["df_users_direct"] = df_users
            base["role_remap"] = {}
            base["role_tcodes"] = role_tcodes
            return base

        parent_map = {str(row.AGR_NAME): str(row.PARENT_AGR) for row in df_define.itertuples(index=False)}
        support_by_role = self._support_by_derived(df_users)
        confidence_by_role = (
            df_1252.groupby("AGR_NAME", observed=True)["CONFIDENCE"].max().astype(float).to_dict()
            if ("CONFIDENCE" in df_1252.columns and not df_1252.empty)
            else {}
        )
        family_support: Dict[str, int] = {}
        for role in sorted(set(df_define["AGR_NAME"].astype(str))):
            current = str(role)
            seen = set()
            while current in parent_map and current not in seen:
                seen.add(current)
                current = parent_map[current]
            family_support[role] = max(1, len(role_user_map.get(current, [])))

        role_remap: Dict[str, str] = {}
        pruning_report: List[Dict[str, Any]] = []
        preserved_exceptions: List[Dict[str, Any]] = []
        exception_support_abs = int(thresholds.get("iceberg_exception_support_abs", 1))
        exception_min_confidence = float(thresholds.get("iceberg_exception_min_confidence", 0.8))
        over_ratio_cap = float(thresholds.get("iceberg_safe_over_ratio_cap", 0.10))
        for role, support in sorted(support_by_role.items(), key=lambda item: (item[1], item[0])):
            family_size = int(family_support.get(role, 1))
            effective_min_support = max(
                int(thresholds.get("iceberg_min_support_abs", 2)),
                int(math.ceil(float(thresholds.get("iceberg_min_support_ratio", 0.01)) * float(family_size))),
            )
            if int(support) >= effective_min_support:
                continue
            role_confidence = float(confidence_by_role.get(role, 0.0))
            if int(support) <= exception_support_abs and role_confidence >= exception_min_confidence:
                preserved_exceptions.append(
                    {
                        "role_id": role,
                        "support_users": int(support),
                        "role_confidence": round(role_confidence, 6),
                        "effective_min_support": int(effective_min_support),
                        "decision": "kept_exception_leaf",
                    }
                )
                continue
            parent = parent_map.get(role, "")
            if not parent:
                continue
            is_safe, safety_report = self._collapse_is_safe(
                role=role,
                parent=parent,
                user_roles=user_roles,
                role_tcodes=role_tcodes,
                role_org_map=role_org_map,
                user_actual_tcodes=user_actual_tcodes,
                grc_evaluator=grc_evaluator,
                su24_dict=su24_dict,
                over_ratio_cap=over_ratio_cap,
            )
            if not is_safe:
                preserved_exceptions.append(
                    {
                        "role_id": role,
                        "support_users": int(support),
                        "role_confidence": round(role_confidence, 6),
                        "effective_min_support": int(effective_min_support),
                        "decision": "kept_exception_leaf",
                        "reason": str(safety_report.get("reason", "unsafe_collapse")),
                    }
                )
                continue
            role_remap[role] = parent
            impacted_users = [user for user, roles in user_roles.items() if role in roles]
            for user in impacted_users:
                updated = [parent if current == role else current for current in user_roles.get(user, [])]
                user_roles[user] = sorted(set(updated))
            pruning_report.append(
                {
                    "pruned_role": role,
                    "collapsed_to": parent,
                    "support_users": int(support),
                    "effective_min_support": int(effective_min_support),
                    "family_support": int(family_size),
                    "decision": "collapsed_safe",
                    "over_entitlement_ratio": float(safety_report.get("over_entitlement_ratio", 0.0)),
                }
            )

        if role_remap:
            df_users = df_users.copy()
            df_users["AGR_NAME"] = df_users["AGR_NAME"].astype(str).map(lambda role: role_remap.get(str(role), str(role)))
            df_users = df_users.drop_duplicates().reset_index(drop=True)
            df_define = df_define[~df_define["AGR_NAME"].astype(str).isin(role_remap.keys())].copy()
            df_1252 = df_1252[~df_1252["AGR_NAME"].astype(str).isin(role_remap.keys())].copy()
            for role, parent in sorted(role_remap.items()):
                merged = set(role_tcodes.get(parent, []))
                merged.update(role_tcodes.get(role, []))
                if merged:
                    role_tcodes[parent] = sorted(merged)
                role_tcodes.pop(role, None)

        built = self.build(
            {
                **graph_data,
                "NEW_AGR_DEFINE": df_define,
                "NEW_AGR_1252": df_1252,
                "NEW_AGR_USERS_DERIVED_TECH": df_users,
                "role_tcodes": role_tcodes,
            },
            org_level_order=org_level_order,
        )
        built["iceberg_pruning_report"] = pruning_report
        built["iceberg_preserved_exceptions"] = preserved_exceptions
        built["df_users_direct"] = df_users
        built["role_remap"] = role_remap
        built["df_define"] = df_define
        built["df_1252"] = df_1252
        built["role_tcodes"] = role_tcodes
        return built
