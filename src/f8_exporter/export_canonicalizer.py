from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pandas as pd

from utils.performance import measure_performance


class ExportCanonicalizer:
    """
    Aplica la nomenclatura canónica a todos los artefactos exportables del runtime activo.
    """

    def __init__(self, nomenclature_registry: Dict[str, Any], client_config: Dict[str, Any] | None = None):
        self.cfg = client_config or {}
        self.aliases: Dict[str, str] = {
            str(old_id): str(new_id)
            for old_id, new_id in (nomenclature_registry or {}).get("aliases", {}).items()
            if str(old_id) and str(new_id)
        }
        self._sorted_pairs = sorted(self.aliases.items(), key=lambda item: len(item[0]), reverse=True)

    def _alias(self, value: Any) -> Any:
        if value is None:
            return value
        try:
            if pd.isna(value):
                return value
        except Exception:
            pass
        return self.aliases.get(str(value), str(value))

    def _alias_list(self, values: Sequence[Any]) -> List[str]:
        return sorted({self._alias(value) for value in values if str(value).strip()})

    def _replace_embedded_aliases(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        text = value
        for old_id, new_id in self._sorted_pairs:
            if old_id in text:
                text = text.replace(old_id, new_id)
        return text

    def _canonicalize_dataframe(self, df: pd.DataFrame, exact_alias_cols: Sequence[str]) -> pd.DataFrame:
        out = df.copy()
        for column in exact_alias_cols:
            if column in out.columns:
                out[column] = out[column].map(self._alias)
        return out

    def _canonicalize_atomic_catalog(self, atomic_catalog: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for row in atomic_catalog:
            item = dict(row)
            item["role_id"] = self._alias(item.get("role_id", ""))
            out.append(item)
        return sorted(out, key=lambda item: str(item.get("role_id", "")))

    def _canonicalize_role_user_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "role_user_map": {
                self._alias(role): sorted(set(map(str, users)))
                for role, users in (payload.get("role_user_map", {}) or {}).items()
            },
            "role_tcodes": {
                self._alias(role): sorted({str(tx).upper() for tx in txs})
                for role, txs in (payload.get("role_tcodes", {}) or {}).items()
            },
            "role_module": {
                self._alias(role): str(module).upper()
                for role, module in (payload.get("role_module", {}) or {}).items()
            },
            "atomicity_score": {
                self._alias(role): float(score)
                for role, score in (payload.get("atomicity_score", {}) or {}).items()
            },
            "internal_trace_ref": {
                self._alias(role): f"nomenclature_registry.reverse_aliases[{self._alias(role)}]"
                for role in (payload.get("role_tcodes", {}) or {}).keys()
            },
            "coverage_report": dict(payload.get("coverage_report", {}) or {}),
            "optimizer_trace_id": str(payload.get("optimizer_trace_id", "")),
            "tcode_alias_map": {
                str(raw): str(canonical)
                for raw, canonical in (payload.get("tcode_alias_map", {}) or {}).items()
            },
        }

    def _canonicalize_user_role_assignment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "assignment_model": str(payload.get("assignment_model", "direct_leaf")),
            "user_composite_role_map": {
                str(user): self._alias_list(roles)
                for user, roles in (payload.get("user_composite_role_map", {}) or {}).items()
            },
            "user_business_role_map": {
                str(user): self._alias_list(roles)
                for user, roles in (payload.get("user_business_role_map", {}) or {}).items()
            },
            "composite_role_components": {
                self._alias(role): self._alias_list(components)
                for role, components in (payload.get("composite_role_components", {}) or {}).items()
            },
            "business_role_components": {
                self._alias(role): [
                    {
                        **dict(item),
                        "component_id": self._alias(item.get("component_id", "")),
                    }
                    for item in (components or [])
                ]
                for role, components in (payload.get("business_role_components", {}) or {}).items()
            },
            "user_simple_exceptions": {
                str(user): self._alias_list(roles)
                for user, roles in (payload.get("user_simple_exceptions", {}) or {}).items()
            },
            "user_business_exceptions": {
                str(user): self._alias_list(roles)
                for user, roles in (payload.get("user_business_exceptions", {}) or {}).items()
            },
            "user_direct_role_map": {
                str(user): self._alias_list(roles)
                for user, roles in (payload.get("user_direct_role_map", {}) or {}).items()
            },
            "role_user_map": {
                self._alias(role): sorted(set(map(str, users)))
                for role, users in (payload.get("role_user_map", {}) or {}).items()
            },
            "role_tcodes": {
                self._alias(role): sorted({str(tx).upper() for tx in txs})
                for role, txs in (payload.get("role_tcodes", {}) or {}).items()
            },
            "role_ancestor_map": {
                self._alias(role): self._alias_list(ancestors)
                for role, ancestors in (payload.get("role_ancestor_map", {}) or {}).items()
            },
            "sat_validation_ref": str(payload.get("sat_validation_ref", "")),
            "coverage_report": dict(payload.get("coverage_report", {}) or {}),
        }

    def _canonicalize_composite_roles(self, composite_roles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in composite_roles:
            row = dict(item)
            row["composite_role_id"] = self._alias(row.get("composite_role_id", ""))
            row["component_roles"] = self._alias_list(row.get("component_roles", []))
            out.append(row)
        return sorted(out, key=lambda item: str(item.get("composite_role_id", "")))

    def _canonicalize_business_roles(self, business_roles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in business_roles:
            row = dict(item)
            row["business_role_id"] = self._alias(row.get("business_role_id", ""))
            row["component_items"] = [
                {
                    **dict(component),
                    "component_id": self._alias(component.get("component_id", "")),
                }
                for component in (row.get("component_items", []) or [])
            ]
            out.append(row)
        return sorted(out, key=lambda item: str(item.get("business_role_id", "")))

    def _canonicalize_generic(self, value: Any, key_hint: str = "") -> Any:
        if isinstance(value, list):
            return [self._canonicalize_generic(item, key_hint) for item in value]
        if isinstance(value, dict):
            out: Dict[str, Any] = {}
            for key, item in value.items():
                if key in {"role_id", "parent_role", "AGR_NAME", "PARENT_AGR", "from", "to"}:
                    out[key] = self._alias(item)
                elif key in {"alternate_parents"} and isinstance(item, list):
                    out[key] = self._alias_list(item)
                elif key.endswith("_id") and isinstance(item, str):
                    out[key] = self._replace_embedded_aliases(item)
                else:
                    out[key] = self._canonicalize_generic(item, key)
            return out
        if isinstance(value, str) and key_hint.endswith("_id"):
            return self._replace_embedded_aliases(value)
        return value

    @measure_performance()
    def canonicalize(
        self,
        tree_view: List[Dict[str, Any]],
        flat_view: Dict[str, Any],
        df_1251_base: pd.DataFrame,
        df_define: pd.DataFrame,
        df_1252: pd.DataFrame,
        df_users_derived_tech: pd.DataFrame,
        df_agr_agrs: pd.DataFrame,
        df_users_business: pd.DataFrame,
        df_business_roles: pd.DataFrame,
        role_user_payload: Dict[str, Any],
        user_role_assignment: Dict[str, Any],
        atomic_role_catalog: List[Dict[str, Any]],
        composite_roles: List[Dict[str, Any]],
        business_roles: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "tree_view": self._canonicalize_generic(tree_view),
            "flat_view": self._canonicalize_generic(flat_view),
            "df_1251_base": self._canonicalize_dataframe(df_1251_base, ["AGR_NAME"]),
            "df_define": self._canonicalize_dataframe(df_define, ["AGR_NAME", "PARENT_AGR"]),
            "df_1252": self._canonicalize_dataframe(df_1252, ["AGR_NAME"]),
            "df_users_derived_tech": self._canonicalize_dataframe(df_users_derived_tech, ["AGR_NAME"]),
            "df_agr_agrs": self._canonicalize_dataframe(df_agr_agrs, ["AGR_NAME", "CHILD_AGR"]),
            "df_users_business": self._canonicalize_dataframe(df_users_business, ["AGR_NAME"]),
            "df_business_roles": self._canonicalize_dataframe(df_business_roles, ["BUSINESS_ROLE", "COMPONENT_ID"]),
            "role_user_payload": self._canonicalize_role_user_payload(role_user_payload),
            "user_role_assignment": self._canonicalize_user_role_assignment(user_role_assignment),
            "atomic_role_catalog": self._canonicalize_atomic_catalog(atomic_role_catalog),
            "composite_roles": self._canonicalize_composite_roles(composite_roles),
            "business_roles": self._canonicalize_business_roles(business_roles),
        }
