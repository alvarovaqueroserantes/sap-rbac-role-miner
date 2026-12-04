from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Set

import numpy as np
import pandas as pd
from scipy import sparse


def _normalize_token(value: Any) -> str:
    text = str(value or "").strip().upper()
    return "" if text in {"", "NAN", "NONE", "NULL"} else text


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in {"", "nan", "none", "null"} else text


def _find_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.strip().lower()
        if key in normalized:
            return normalized[key]
    for col in df.columns:
        text = str(col).strip().lower()
        if any(cand.strip().lower() in text for cand in candidates):
            return col
    return None


def _coerce_active(series: pd.Series) -> pd.Series:
    raw = series.fillna("").astype(str).str.strip().str.upper()
    return raw.isin({"X", "1", "TRUE", "T", "SI", "S"})


def _org_values(signature: Mapping[str, Sequence[str]], field: str) -> Set[str]:
    values = {
        _normalize_text(value)
        for value in (signature.get(field, []) or [])
        if _normalize_text(value) and _normalize_text(value) != "$TBD_ORG_DATA$"
    }
    return {value for value in values if value}


def extract_read_only_transactions(su24_dict: Mapping[str, Any]) -> Set[str]:
    read_only: Set[str] = set()
    for tx, objects in (su24_dict or {}).items():
        tx_id = _normalize_token(tx)
        if not tx_id:
            continue
        has_actvt = False
        non_read_only = False
        for rules in (objects or {}).values():
            for rule in (rules or []):
                if _normalize_token(rule.get("FIELD")) != "ACTVT":
                    continue
                has_actvt = True
                candidates = [_normalize_token(rule.get("LOW")), _normalize_token(rule.get("HIGH"))]
                candidates = [candidate for candidate in candidates if candidate]
                if not candidates:
                    non_read_only = True
                    continue
                if any(candidate != "03" for candidate in candidates):
                    non_read_only = True
        if has_actvt and not non_read_only:
            read_only.add(tx_id)
    return read_only


def build_role_org_map(df_1252: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    role_org_map: Dict[str, Dict[str, Set[str]]] = {}
    if df_1252.empty:
        return {}
    for row in df_1252.itertuples(index=False):
        role = _normalize_text(getattr(row, "AGR_NAME", ""))
        field = _normalize_token(getattr(row, "ORG_LEVEL", ""))
        value = _normalize_text(getattr(row, "LOW", ""))
        if not role or not field or not value or value == "$TBD_ORG_DATA$":
            continue
        role_org_map.setdefault(role, {}).setdefault(field, set()).add(value)
    return {
        role: {field: sorted(values) for field, values in sorted(field_map.items())}
        for role, field_map in sorted(role_org_map.items())
    }


@dataclass
class GRCCatalog:
    tx_func_matrix: sparse.csr_matrix
    risk_func_matrix: sparse.csr_matrix
    risk_arity: np.ndarray
    tx_codes: List[str]
    function_ids: List[str]
    risk_ids: List[str]
    function_meta: Dict[str, Dict[str, Any]]
    risk_meta: Dict[str, Dict[str, Any]]
    risk_functions: Dict[str, List[str]]
    tx_index: Dict[str, int] = field(init=False)
    function_index: Dict[str, int] = field(init=False)
    risk_index: Dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.tx_index = {tx: idx for idx, tx in enumerate(self.tx_codes)}
        self.function_index = {func: idx for idx, func in enumerate(self.function_ids)}
        self.risk_index = {risk: idx for idx, risk in enumerate(self.risk_ids)}
        self.tx_func_matrix = self.tx_func_matrix.tocsr().astype(np.int8)
        self.risk_func_matrix = self.risk_func_matrix.tocsr().astype(np.int8)
        self.risk_arity = np.asarray(self.risk_arity, dtype=np.int16)

    def tx_vector(self, txs: Iterable[str]) -> np.ndarray:
        vector = np.zeros((len(self.tx_codes),), dtype=np.int8)
        for tx in txs:
            idx = self.tx_index.get(_normalize_token(tx))
            if idx is not None:
                vector[idx] = 1
        return vector

    def active_function_mask_from_vector(self, tx_vector: np.ndarray) -> np.ndarray:
        if tx_vector.size == 0:
            return np.zeros((len(self.function_ids),), dtype=bool)
        counts = np.asarray(self.tx_func_matrix.T.dot(tx_vector.astype(np.int16)), dtype=np.int16).reshape(-1)
        return counts > 0

    def active_function_ids_from_txs(self, txs: Iterable[str]) -> List[str]:
        mask = self.active_function_mask_from_vector(self.tx_vector(txs))
        return [self.function_ids[idx] for idx in np.flatnonzero(mask)]

    def intrinsic_risk_mask_from_vector(self, tx_vector: np.ndarray) -> np.ndarray:
        func_mask = self.active_function_mask_from_vector(tx_vector).astype(np.int16)
        if func_mask.size == 0 or self.risk_func_matrix.shape[0] == 0:
            return np.zeros((len(self.risk_ids),), dtype=bool)
        counts = np.asarray(self.risk_func_matrix @ func_mask, dtype=np.int16).reshape(-1)
        return counts == self.risk_arity

    def intrinsic_risk_ids_from_txs(self, txs: Iterable[str]) -> List[str]:
        mask = self.intrinsic_risk_mask_from_vector(self.tx_vector(txs))
        return [self.risk_ids[idx] for idx in np.flatnonzero(mask)]

    def risk_functions_by_id(self, risk_id: str) -> List[str]:
        return list(self.risk_functions.get(str(risk_id), []))


class GRCCatalogCompiler:
    def __init__(self, read_csv: Callable[[str], pd.DataFrame]):
        self._read_csv = read_csv

    def _load_function_action(self, filename: str) -> pd.DataFrame:
        df = self._read_csv(filename)
        if df.empty:
            raise ValueError(f"GRC function-action catalog empty or missing: {filename}")
        func_col = _find_col(df, ["ID de función", "funcion", "function"])
        tx_col = _find_col(df, ["Acción", "accion", "action", "tcode", "transaction"])
        active_col = _find_col(df, ["Activo", "active"])
        if func_col is None or tx_col is None:
            raise ValueError("GRC function-action catalog missing required columns")
        out = pd.DataFrame(
            {
                "function_id": df[func_col].map(_normalize_token),
                "tx_code": df[tx_col].map(_normalize_token),
            }
        )
        if active_col is not None:
            out = out[_coerce_active(df[active_col])]
        out = out[(out["function_id"] != "") & (out["tx_code"] != "")]
        return out.drop_duplicates().reset_index(drop=True)

    def _load_risk_function(self, filename: str) -> pd.DataFrame:
        df = self._read_csv(filename)
        if df.empty:
            raise ValueError(f"GRC risk-function catalog empty or missing: {filename}")
        risk_col = _find_col(df, ["ID de riesgo de acceso", "riesgo", "risk"])
        func_col = _find_col(df, ["ID de función", "funcion", "function"])
        if risk_col is None or func_col is None:
            raise ValueError("GRC risk-function catalog missing required columns")
        out = pd.DataFrame(
            {
                "risk_id": df[risk_col].map(_normalize_token),
                "function_id": df[func_col].map(_normalize_token),
            }
        )
        out = out[(out["risk_id"] != "") & (out["function_id"] != "")]
        return out.drop_duplicates().reset_index(drop=True)

    def _load_function_master(self, filename: str) -> Dict[str, Dict[str, Any]]:
        df = self._read_csv(filename)
        if df.empty:
            raise ValueError(f"GRC function master empty or missing: {filename}")
        func_col = _find_col(df, ["ID de función", "funcion", "function"])
        desc_col = _find_col(df, ["Descripción", "descripcion", "description"])
        process_col = _find_col(df, ["Proc.empresarial", "process"])
        if func_col is None:
            raise ValueError("GRC function master missing function identifier column")
        meta: Dict[str, Dict[str, Any]] = {}
        for _, row in df.iterrows():
            func_id = _normalize_token(row.get(func_col, ""))
            if not func_id:
                continue
            meta[func_id] = {
                "description": _normalize_text(row.get(desc_col, "")) if desc_col else "",
                "business_process": _normalize_text(row.get(process_col, "")) if process_col else "",
            }
        return meta

    def _load_risk_master(self, filename: str) -> Dict[str, Dict[str, Any]]:
        df = self._read_csv(filename)
        if df.empty:
            raise ValueError(f"GRC risk master empty or missing: {filename}")
        risk_col = _find_col(df, ["ID de riesgo de acceso", "riesgo", "risk"])
        active_col = _find_col(df, ["Activo", "active"])
        desc_col = _find_col(df, ["Descripción", "descripcion", "description"])
        level_col = _find_col(df, ["Niv.riesgo", "nivel", "level"])
        process_col = _find_col(df, ["Proc.empresarial", "process"])
        if risk_col is None:
            raise ValueError("GRC risk master missing risk identifier column")
        if active_col is not None:
            df = df[_coerce_active(df[active_col])]
        meta: Dict[str, Dict[str, Any]] = {}
        for _, row in df.iterrows():
            risk_id = _normalize_token(row.get(risk_col, ""))
            if not risk_id:
                continue
            meta[risk_id] = {
                "description": _normalize_text(row.get(desc_col, "")) if desc_col else "",
                "risk_level": _normalize_text(row.get(level_col, "")) if level_col else "",
                "business_process": _normalize_text(row.get(process_col, "")) if process_col else "",
            }
        return meta

    def compile(self, files: Mapping[str, str]) -> GRCCatalog:
        func_action = self._load_function_action(str(files["grc_function_action"]))
        risk_function = self._load_risk_function(str(files["grc_risk_function"]))
        function_meta = self._load_function_master(str(files["grc_functions"]))
        risk_meta = self._load_risk_master(str(files["grc_risks"]))

        risk_function = risk_function[risk_function["risk_id"].isin(risk_meta.keys())].copy()
        risk_functions = (
            risk_function.groupby("risk_id", observed=True)["function_id"]
            .agg(lambda values: sorted({_normalize_token(value) for value in values if _normalize_token(value)}))
            .to_dict()
        )
        risk_functions = {risk: funcs for risk, funcs in risk_functions.items() if len(funcs) >= 2}
        used_functions = sorted(
            set(func_action["function_id"].tolist())
            | {func for funcs in risk_functions.values() for func in funcs}
        )
        tx_codes = sorted(set(func_action["tx_code"].tolist()))
        risk_ids = sorted(risk_functions.keys())

        tx_index = {tx: idx for idx, tx in enumerate(tx_codes)}
        func_index = {func: idx for idx, func in enumerate(used_functions)}
        risk_index = {risk: idx for idx, risk in enumerate(risk_ids)}

        tx_rows = [tx_index[row.tx_code] for row in func_action.itertuples(index=False) if row.function_id in func_index]
        tx_cols = [func_index[row.function_id] for row in func_action.itertuples(index=False) if row.function_id in func_index]
        tx_data = np.ones((len(tx_rows),), dtype=np.int8)
        tx_func_matrix = sparse.csr_matrix((tx_data, (tx_rows, tx_cols)), shape=(len(tx_codes), len(used_functions)), dtype=np.int8)

        risk_rows: List[int] = []
        risk_cols: List[int] = []
        risk_arity = np.zeros((len(risk_ids),), dtype=np.int16)
        for risk_id, funcs in risk_functions.items():
            risk_pos = risk_index[risk_id]
            risk_arity[risk_pos] = len(funcs)
            for func in funcs:
                if func in func_index:
                    risk_rows.append(risk_pos)
                    risk_cols.append(func_index[func])
        risk_data = np.ones((len(risk_rows),), dtype=np.int8)
        risk_func_matrix = sparse.csr_matrix(
            (risk_data, (risk_rows, risk_cols)),
            shape=(len(risk_ids), len(used_functions)),
            dtype=np.int8,
        )

        function_meta = {func: dict(function_meta.get(func, {})) for func in used_functions}
        risk_meta = {risk: dict(risk_meta.get(risk, {})) for risk in risk_ids}
        return GRCCatalog(
            tx_func_matrix=tx_func_matrix,
            risk_func_matrix=risk_func_matrix,
            risk_arity=risk_arity,
            tx_codes=tx_codes,
            function_ids=used_functions,
            risk_ids=risk_ids,
            function_meta=function_meta,
            risk_meta=risk_meta,
            risk_functions={risk: list(risk_functions.get(risk, [])) for risk in risk_ids},
        )


def save_grc_catalog(catalog: GRCCatalog, npz_path: str | Path, json_path: str | Path) -> None:
    npz_target = Path(npz_path)
    json_target = Path(json_path)
    npz_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_target,
        tx_func_data=catalog.tx_func_matrix.data,
        tx_func_indices=catalog.tx_func_matrix.indices,
        tx_func_indptr=catalog.tx_func_matrix.indptr,
        tx_func_shape=np.asarray(catalog.tx_func_matrix.shape, dtype=np.int32),
        risk_func_data=catalog.risk_func_matrix.data,
        risk_func_indices=catalog.risk_func_matrix.indices,
        risk_func_indptr=catalog.risk_func_matrix.indptr,
        risk_func_shape=np.asarray(catalog.risk_func_matrix.shape, dtype=np.int32),
        risk_arity=np.asarray(catalog.risk_arity, dtype=np.int16),
    )
    payload = {
        "tx_codes": catalog.tx_codes,
        "function_ids": catalog.function_ids,
        "risk_ids": catalog.risk_ids,
        "function_meta": catalog.function_meta,
        "risk_meta": catalog.risk_meta,
        "risk_functions": catalog.risk_functions,
        "stats": {
            "num_transactions": len(catalog.tx_codes),
            "num_functions": len(catalog.function_ids),
            "num_risks": len(catalog.risk_ids),
            "num_function_action_edges": int(catalog.tx_func_matrix.nnz),
            "num_risk_function_edges": int(catalog.risk_func_matrix.nnz),
        },
    }
    with json_target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=4, ensure_ascii=False, sort_keys=True)


def load_grc_catalog(npz_path: str | Path, json_path: str | Path) -> GRCCatalog:
    npz_source = Path(npz_path)
    json_source = Path(json_path)
    if not npz_source.exists() or not json_source.exists():
        raise FileNotFoundError("Missing compiled GRC catalog artifacts")
    with json_source.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    data = np.load(npz_source)
    tx_func_matrix = sparse.csr_matrix(
        (data["tx_func_data"], data["tx_func_indices"], data["tx_func_indptr"]),
        shape=tuple(int(x) for x in data["tx_func_shape"].tolist()),
    )
    risk_func_matrix = sparse.csr_matrix(
        (data["risk_func_data"], data["risk_func_indices"], data["risk_func_indptr"]),
        shape=tuple(int(x) for x in data["risk_func_shape"].tolist()),
    )
    return GRCCatalog(
        tx_func_matrix=tx_func_matrix,
        risk_func_matrix=risk_func_matrix,
        risk_arity=np.asarray(data["risk_arity"], dtype=np.int16),
        tx_codes=list(payload.get("tx_codes", [])),
        function_ids=list(payload.get("function_ids", [])),
        risk_ids=list(payload.get("risk_ids", [])),
        function_meta={str(k): dict(v) for k, v in (payload.get("function_meta", {}) or {}).items()},
        risk_meta={str(k): dict(v) for k, v in (payload.get("risk_meta", {}) or {}).items()},
        risk_functions={str(k): list(v) for k, v in (payload.get("risk_functions", {}) or {}).items()},
    )


class GRCFunctionalRiskEvaluator:
    def __init__(
        self,
        catalog: GRCCatalog,
        org_level_order: Sequence[str] | None = None,
    ):
        self.catalog = catalog
        self.org_level_order = [str(field).upper() for field in (org_level_order or ["BUKRS", "WERKS", "EKORG"])]

    def intrinsic_risk_ids_from_txs(self, txs: Iterable[str]) -> List[str]:
        return self.catalog.intrinsic_risk_ids_from_txs(txs)

    def _signatures_compatible(self, signatures: Sequence[Mapping[str, Sequence[str]]]) -> bool:
        if not signatures:
            return False
        primary_field = self.org_level_order[0] if self.org_level_order else "BUKRS"
        primary_sets = [_org_values(signature, primary_field) for signature in signatures]
        if any(not values for values in primary_sets):
            return False
        if not set.intersection(*primary_sets):
            return False
        for field in self.org_level_order[1:]:
            field_sets = [_org_values(signature, field) for signature in signatures]
            if all(values for values in field_sets) and not set.intersection(*field_sets):
                return False
        return True

    def evaluate_assignment(
        self,
        roles: Sequence[str],
        role_tcodes: Mapping[str, Sequence[str]],
        role_org_map: Mapping[str, Mapping[str, Sequence[str]]],
        su24_dict: Mapping[str, Any],
        user_actual_tcodes: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        assigned_roles = sorted({_normalize_text(role) for role in roles if _normalize_text(role)})
        assigned_txs: Set[str] = set()
        effective_txs: Set[str] = set()
        actual_tx_set = {_normalize_token(tx) for tx in (user_actual_tcodes or []) if _normalize_token(tx)}
        read_only_txs = extract_read_only_transactions(su24_dict)
        function_signatures: Dict[str, List[Dict[str, List[str]]]] = {}
        function_roles: Dict[str, Set[str]] = {}

        for role in assigned_roles:
            txs = {_normalize_token(tx) for tx in role_tcodes.get(role, []) if _normalize_token(tx)}
            if not txs:
                continue
            assigned_txs.update(txs)
            role_effective_txs = set(txs if not actual_tx_set else txs.intersection(actual_tx_set))
            effective_txs.update(role_effective_txs)
            write_txs = sorted(role_effective_txs - read_only_txs)
            active_functions = self.catalog.active_function_ids_from_txs(write_txs)
            if not active_functions:
                continue
            signature = {
                str(field).upper(): sorted({_normalize_text(value) for value in values if _normalize_text(value)})
                for field, values in (role_org_map.get(role, {}) or {}).items()
                if sorted({_normalize_text(value) for value in values if _normalize_text(value)})
            }
            for function_id in active_functions:
                function_signatures.setdefault(function_id, []).append(signature)
                function_roles.setdefault(function_id, set()).add(role)

        active_functions = sorted(function_signatures.keys())
        func_mask = np.zeros((len(self.catalog.function_ids),), dtype=np.int16)
        for function_id in active_functions:
            idx = self.catalog.function_index.get(function_id)
            if idx is not None:
                func_mask[idx] = 1
        candidate_counts = np.asarray(self.catalog.risk_func_matrix @ func_mask, dtype=np.int16).reshape(-1)
        candidate_risks = [
            self.catalog.risk_ids[idx]
            for idx in np.flatnonzero(candidate_counts == self.catalog.risk_arity)
        ]

        risk_org_ok: Dict[str, bool] = {}
        violated_risks: List[str] = []
        conflicting_roles: Set[str] = set()
        for risk_id in candidate_risks:
            required_functions = self.catalog.risk_functions_by_id(risk_id)
            signature_groups = [function_signatures.get(function_id, []) for function_id in required_functions]
            org_ok = any(self._signatures_compatible(combo) for combo in product(*signature_groups))
            risk_org_ok[risk_id] = bool(org_ok)
            if org_ok:
                violated_risks.append(risk_id)
                for function_id in required_functions:
                    conflicting_roles.update(function_roles.get(function_id, set()))
        is_sat = len(violated_risks) == 0

        return {
            "status": "sat" if is_sat else "unsat",
            "assigned_roles": assigned_roles,
            "transactions": sorted(assigned_txs),
            "effective_transactions": sorted(effective_txs),
            "write_transactions": sorted(effective_txs - read_only_txs),
            "active_functions": active_functions,
            "violated_risks": sorted(set(violated_risks)),
            "conflicting_roles": sorted(conflicting_roles),
            "solver": "boolean_tensor",
            "solver_calls": 1,
        }
