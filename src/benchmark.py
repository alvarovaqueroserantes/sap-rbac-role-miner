from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Set

import pandas as pd

from src.config import (
    ATOMIC_ROLE_CATALOG,
    BENCHMARK_REPORT,
    BMF_FACTORIZATION_REPORT,
    COMPOSITE_ROLES_JSON,
    DATA_DIR,
    GRC_CATALOG_JSON,
    ICEBERG_PRUNING_REPORT,
    MINING_DIAGNOSTICS,
    NOMENCLATURE_REGISTRY_JSON,
    OUTPUT_DIR,
    NON_TCODE_EXECUTIONS,
    TCODE_CANONICALIZATION_REPORT,
    BUSINESS_ROLES_JSON,
    ROLES_HIERARCHY_JSON,
    SAT_SOD_VALIDATION,
    TENSOR_BUSINESS_ROLE_REPORT,
    TX_EMBEDDINGS,
    USER_ROLE_ASSIGNMENT,
    AGR_AGRS,
    BUSINESS_ROLES_CSV,
    AGR_NON_TRAN,
    AGR_USERS,
    CHECKPOINT_CLASSIFICATION,
    CHECKPOINT_COMPLIANCE,
    CHECKPOINT_SEMANTIC_LINKS,
    DICT_EMPIRICAL_ORG,
    DICT_SU24,
    ROLE_USER_MAP,
    RUN_MANIFEST,
    load_client_config,
)


TRACKED_FILES = [
    Path(CHECKPOINT_CLASSIFICATION).name,
    Path(CHECKPOINT_SEMANTIC_LINKS).name,
    Path(CHECKPOINT_COMPLIANCE).name,
    Path(NON_TCODE_EXECUTIONS).name,
    Path(TCODE_CANONICALIZATION_REPORT).name,
    Path(DICT_SU24).name,
    Path(DICT_EMPIRICAL_ORG).name,
    Path(ROLE_USER_MAP).name,
    "NEW_AGR_1251_BASE.csv",
    "NEW_AGR_1252.csv",
    "NEW_AGR_DEFINE.csv",
    "NEW_AGR_AGRS.csv",
    "NEW_AGR_USERS.csv",
    "NEW_AGR_USERS_DERIVED_TECH.csv",
    "NEW_AGR_NON_TRAN.csv",
    Path(TX_EMBEDDINGS).name,
    Path(MINING_DIAGNOSTICS).name,
    Path(ATOMIC_ROLE_CATALOG).name,
    Path(SAT_SOD_VALIDATION).name,
    Path(ROLES_HIERARCHY_JSON).name,
    Path(USER_ROLE_ASSIGNMENT).name,
    Path(ICEBERG_PRUNING_REPORT).name,
    Path(NOMENCLATURE_REGISTRY_JSON).name,
    Path(COMPOSITE_ROLES_JSON).name,
    Path(BUSINESS_ROLES_JSON).name,
    Path(BMF_FACTORIZATION_REPORT).name,
    Path(TENSOR_BUSINESS_ROLE_REPORT).name,
    Path(GRC_CATALOG_JSON).name,
    Path(BUSINESS_ROLES_CSV).name,
    Path(RUN_MANIFEST).name,
]


def _read_csv_auto(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    separators = [";", ",", "\t", "|"]
    encodings = ["utf-8-sig", "utf-8", "latin1"]
    best = pd.DataFrame()
    for enc in encodings:
        for sep in separators:
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
            except Exception:
                continue
            if len(df.columns) > len(best.columns):
                best = df
            if len(df.columns) > 2:
                return df
    return best


def _normalize_trt(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    mappings = {
        "User": ["User", "Usuarios", "USNAM", "ERNAM", "uname"],
        "TCODE": ["TCODE", "Report/Tx.", "transaction", "transaccion"],
    }
    normalized = {str(column).strip().lower(): column for column in out.columns}
    for target, aliases in mappings.items():
        for alias in aliases:
            column = normalized.get(alias.strip().lower())
            if column is not None:
                out[target] = out[column]
                break
    if "User" not in out.columns or "TCODE" not in out.columns:
        return pd.DataFrame()
    out["User"] = out["User"].astype(str).str.strip()
    out["TCODE"] = out["TCODE"].astype(str).str.strip().str.upper()
    out = out[(out["User"] != "") & (out["TCODE"] != "") & (out["TCODE"].str.lower() != "nan")]
    return out


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_role_payload(path: Path) -> tuple[Dict[str, list[str]], Dict[str, list[str]]]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        return {}, {}
    if "role_user_map" in payload:
        return payload.get("role_user_map", {}), payload.get("role_tcodes", {})
    return payload, {}


def _extract_agr1252_low_series(path: Path) -> pd.Series:
    df = _read_csv_auto(path)
    if df.empty:
        return pd.Series(dtype=str)
    if "LOW" in df.columns:
        return df["LOW"].astype(str)
    value_columns = [column for column in df.columns if str(column).startswith("Valor de la autorización")]
    if value_columns:
        return df[value_columns[0]].astype(str)
    return pd.Series(dtype=str)


def _trt_path() -> Path:
    cfg = load_client_config()
    trt_name = cfg.get("files", {}).get("trt", "")
    trt_path = Path(DATA_DIR) / trt_name if trt_name else Path(DATA_DIR)
    if trt_path.is_dir() or not trt_path.exists():
        candidates = sorted(Path(DATA_DIR).glob("TRT*.csv"))
        trt_path = candidates[0] if candidates else Path(DATA_DIR) / "TRT.csv"
    return trt_path


def _compute_pre_export_quality_metrics(output_dir: Path) -> Dict[str, float]:
    df_trt = _normalize_trt(_read_csv_auto(_trt_path()))
    if df_trt.empty:
        return {"coverage": 0.0, "over_entitlement_ratio": 0.0, "num_roles": 0.0, "tbd_ratio": 0.0}

    role_user_map, role_tcodes = _load_role_payload(output_dir / "role_user_map.json")
    if not role_user_map:
        return {"coverage": 0.0, "over_entitlement_ratio": 0.0, "num_roles": 0.0, "tbd_ratio": 0.0}

    user_tx = df_trt.groupby("User", observed=True)["TCODE"].agg(lambda values: set(map(str, values.tolist()))).to_dict()
    predicted_by_user: Dict[str, Set[str]] = {}
    for role, users in role_user_map.items():
        txs = {str(tx).upper() for tx in role_tcodes.get(role, [])}
        for user in users:
            predicted_by_user.setdefault(str(user), set()).update(txs)

    covered = 0
    total_actual = 0
    over = 0
    predicted_total = 0
    for user, actual in user_tx.items():
        predicted = predicted_by_user.get(str(user), set())
        covered += len(actual.intersection(predicted))
        total_actual += len(actual)
        over += len(predicted - actual)
        predicted_total += len(predicted)
    coverage = float(covered) / float(total_actual) if total_actual > 0 else 0.0
    over_ratio = float(over) / float(predicted_total) if predicted_total > 0 else 0.0

    tbd_ratio = 0.0
    path_1252 = output_dir / "NEW_AGR_1252.csv"
    if path_1252.exists():
        low_values = _extract_agr1252_low_series(path_1252)
        if len(low_values) > 0:
            tbd_ratio = float((low_values == "$TBD_ORG_DATA$").sum()) / float(len(low_values))
    return {
        "coverage": round(coverage, 6),
        "over_entitlement_ratio": round(over_ratio, 6),
        "num_roles": float(len(role_user_map)),
        "tbd_ratio": round(tbd_ratio, 6),
    }


def _compute_quality_metrics(output_dir: Path) -> Dict[str, float]:
    df_trt = _normalize_trt(_read_csv_auto(_trt_path()))
    assignment = _load_json(output_dir / Path(USER_ROLE_ASSIGNMENT).name) or {}
    if df_trt.empty or not assignment:
        return {
            "coverage": 0.0,
            "over_entitlement_ratio": 0.0,
            "num_roles": 0.0,
            "tbd_ratio": 0.0,
            "sat_pass_rate": 0.0,
            "workflow_preservation_rate": 0.0,
            "iceberg_compression_ratio": 0.0,
            "hierarchy_max_depth": 0.0,
            "non_tcode_rows": 0.0,
            "aliases_collapsed": 0.0,
            "num_composite_roles": 0.0,
            "composite_coverage_ratio": 0.0,
            "num_business_roles": 0.0,
            "business_role_coverage_ratio": 0.0,
            "composite_reuse_ratio": 0.0,
            "bmf_rank_selected": 0.0,
            "bmf_candidate_bank_size": 0.0,
            "bmf_reconstruction_coverage": 0.0,
            "tensor_rank_selected": 0.0,
            "tensor_explained_mass": 0.0,
            "tensor_rank_floor": 0.0,
            "mdl_score": 0.0,
            "average_components_per_business_role": 0.0,
            "business_role_exception_ratio": 0.0,
            "pt_internal_composite_ratio": 0.0,
            "pt_internal_simple_residual_ratio": 0.0,
            "business_role_component_compression_ratio": 0.0,
            "users_pt_only_ratio": 0.0,
            "users_pt_plus_extras_ratio": 0.0,
            "pt_plus_composite_ratio": 0.0,
            "pt_plus_simple_ratio": 0.0,
        }

    user_roles = assignment.get("user_direct_role_map", {})
    role_tcodes = assignment.get("role_tcodes", {})
    coverage_report = assignment.get("coverage_report", {}) if isinstance(assignment, dict) else {}
    user_tx = df_trt.groupby("User", observed=True)["TCODE"].agg(lambda values: set(map(str, values.tolist()))).to_dict()
    covered = 0
    total_actual = 0
    over = 0
    predicted_total = 0
    for user, actual in user_tx.items():
        predicted: Set[str] = set()
        for role in user_roles.get(str(user), []):
            predicted.update(set(role_tcodes.get(role, [])))
        covered += len(actual.intersection(predicted))
        total_actual += len(actual)
        over += len(predicted - actual)
        predicted_total += len(predicted)

    sat_payload = _load_json(output_dir / Path(SAT_SOD_VALIDATION).name) or {}
    process_mining = _load_json(output_dir / Path(CHECKPOINT_SEMANTIC_LINKS).name) or {}
    workflow_atoms = process_mining.get("workflow_atoms", []) if isinstance(process_mining, dict) else []
    direct_roles = {str(role) for roles in user_roles.values() for role in roles}
    satisfied_workflows = 0
    for atom in workflow_atoms:
        atom_txs = {str(tx).upper() for tx in atom.get("transactions", [])}
        if atom_txs and any(atom_txs.issubset(set(role_tcodes.get(role, []))) for role in direct_roles):
            satisfied_workflows += 1

    low_values = _extract_agr1252_low_series(output_dir / "NEW_AGR_1252.csv")
    tbd_ratio = float((low_values == "$TBD_ORG_DATA$").sum()) / float(len(low_values)) if len(low_values) > 0 else 0.0
    pruning_report = _load_json(output_dir / Path(ICEBERG_PRUNING_REPORT).name) or []
    original_roles = float((_load_json(output_dir / Path(ATOMIC_ROLE_CATALOG).name) or []).__len__() or 1)
    compression_ratio = float(len(pruning_report)) / float(original_roles) if original_roles else 0.0
    non_tcode_payload = _load_json(output_dir / Path(NON_TCODE_EXECUTIONS).name) or []
    canonical_payload = _load_json(output_dir / Path(TCODE_CANONICALIZATION_REPORT).name) or {}
    composite_payload = _load_json(output_dir / Path(COMPOSITE_ROLES_JSON).name) or {}
    business_roles_payload = _load_json(output_dir / Path(BUSINESS_ROLES_JSON).name) or {}
    bmf_report = _load_json(output_dir / Path(BMF_FACTORIZATION_REPORT).name) or {}
    tensor_report = _load_json(output_dir / Path(TENSOR_BUSINESS_ROLE_REPORT).name) or {}
    hierarchy_payload = _load_json(output_dir / Path(ROLES_HIERARCHY_JSON).name) or []
    roots = hierarchy_payload if isinstance(hierarchy_payload, list) else hierarchy_payload.get("items", [])
    max_depth = 0
    stack = [(node, 1) for node in roots]
    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)
        for child in node.get("derivatives", []) or []:
            stack.append((child, depth + 1))
    business_assignments = assignment.get("user_business_role_map", {}) if isinstance(assignment, dict) else {}
    business_exceptions = assignment.get("user_business_exceptions", {}) if isinstance(assignment, dict) else {}
    composite_components = assignment.get("composite_role_components", {}) if isinstance(assignment, dict) else {}
    business_components = assignment.get("business_role_components", {}) if isinstance(assignment, dict) else {}
    business_total = sum(len(v) for v in business_assignments.values()) if isinstance(business_assignments, dict) else 0
    pt_assignments = 0
    pt_only_users = 0
    pt_plus_extras_users = 0
    users_with_pt = 0
    for user, roles in (business_assignments.items() if isinstance(business_assignments, dict) else []):
        role_list = [str(role) for role in roles]
        pt_roles = [role for role in role_list if role.startswith("PT:")]
        if pt_roles:
            users_with_pt += 1
            pt_assignments += len(pt_roles)
            extras = [role for role in role_list if role not in pt_roles]
            if extras:
                pt_plus_extras_users += 1
            else:
                pt_only_users += 1
    composite_ids = {
        str(item.get("composite_role_id", "")).strip()
        for item in ((composite_payload.get("items", []) if isinstance(composite_payload, dict) else []) or [])
        if str(item.get("composite_role_id", "")).strip()
    }
    business_items = (business_roles_payload.get("items", []) if isinstance(business_roles_payload, dict) else []) or []
    business_ids = {
        str(item.get("business_role_id", "")).strip()
        for item in business_items
        if str(item.get("business_role_id", "")).strip()
    }
    reused_composites = set()
    business_component_count = 0
    business_internal_exception_count = 0
    business_composite_component_count = 0
    business_simple_component_count = 0
    cover_before_components = 0
    cover_after_components = 0
    for components in (business_components.values() if isinstance(business_components, dict) else []):
        business_component_count += len(components or [])
        for item in (components or []):
            if str(item.get("component_type", "")).strip() == "composite":
                reused_composites.add(str(item.get("component_id", "")).strip())
                business_composite_component_count += 1
            elif str(item.get("component_type", "")).strip() == "simple" and not bool(item.get("is_exception", False)):
                business_simple_component_count += 1
            if bool(item.get("is_exception", False)):
                business_internal_exception_count += 1
    for item in business_items:
        cover_report = item.get("cover_report", {}) if isinstance(item, dict) else {}
        cover_before_components += int(cover_report.get("pt_components_before_cover", 0) or 0)
        cover_after_components += int(cover_report.get("pt_components_after_cover", 0) or 0)
    coverage_metric = (
        float(coverage_report.get("coverage_ratio"))
        if str(coverage_report.get("coverage_ratio", "")).strip() not in {"", "None", "nan"}
        else (float(covered / total_actual) if total_actual > 0 else 0.0)
    )
    over_metric = (
        float(coverage_report.get("over_entitlement_ratio"))
        if str(coverage_report.get("over_entitlement_ratio", "")).strip() not in {"", "None", "nan"}
        else (float(over / predicted_total) if predicted_total > 0 else 0.0)
    )
    num_roles_metric = (
        float(coverage_report.get("num_roles"))
        if str(coverage_report.get("num_roles", "")).strip() not in {"", "None", "nan"}
        else float(len(direct_roles))
    )
    return {
        "coverage": round(coverage_metric, 6),
        "over_entitlement_ratio": round(over_metric, 6),
        "num_roles": num_roles_metric,
        "tbd_ratio": round(tbd_ratio, 6),
        "sat_pass_rate": round(float(sat_payload.get("sat_pass_rate", 0.0)), 6),
        "workflow_preservation_rate": round(float(satisfied_workflows / max(1, len(workflow_atoms))), 6),
        "iceberg_compression_ratio": round(compression_ratio, 6),
        "hierarchy_max_depth": float(max_depth),
        "non_tcode_rows": float(len(non_tcode_payload)),
        "aliases_collapsed": float(canonical_payload.get("distinct_aliases_collapsed", 0)),
        "num_composite_roles": float(len((composite_payload.get("items", []) if isinstance(composite_payload, dict) else []))),
        "composite_coverage_ratio": round(float(pt_assignments / business_total), 6) if business_total > 0 else 0.0,
        "num_business_roles": float(len(business_ids)),
        "business_role_coverage_ratio": round(float(users_with_pt / max(1, len(business_assignments))), 6) if isinstance(business_assignments, dict) and business_assignments else 0.0,
        "composite_reuse_ratio": round(float(len(reused_composites) / max(1, len(composite_ids))), 6) if composite_ids else 0.0,
        "bmf_rank_selected": float(bmf_report.get("selected_rank", 0) or 0),
        "bmf_candidate_bank_size": float(bmf_report.get("candidate_bank_size", 0) or 0),
        "bmf_reconstruction_coverage": round(float(bmf_report.get("reconstruction_coverage", 0.0) or 0.0), 6),
        "tensor_rank_selected": float(tensor_report.get("selected_rank", 0) or 0),
        "tensor_explained_mass": round(
            float(
                next(
                    (
                        item.get("explained_mass", 0.0)
                        for item in (tensor_report.get("candidate_scores", []) or [])
                        if int(item.get("rank", -1)) == int(tensor_report.get("selected_rank", 0))
                    ),
                    0.0,
                )
                or 0.0
            ),
            6,
        ),
        "tensor_rank_floor": float(tensor_report.get("rank_floor", 0) or 0),
        "mdl_score": round(float(bmf_report.get("mdl_score", 0.0) or 0.0), 6),
        "average_components_per_business_role": round(float(business_component_count / max(1, len(business_ids))), 6) if business_ids else 0.0,
        "business_role_exception_ratio": round(float(business_internal_exception_count / max(1, business_component_count)), 6) if business_component_count > 0 else 0.0,
        "pt_internal_composite_ratio": round(float(business_composite_component_count / max(1, business_component_count)), 6) if business_component_count > 0 else 0.0,
        "pt_internal_simple_residual_ratio": round(float(business_simple_component_count / max(1, business_component_count)), 6) if business_component_count > 0 else 0.0,
        "business_role_component_compression_ratio": round(float(1.0 - (cover_after_components / max(1, cover_before_components))), 6) if cover_before_components > 0 else 0.0,
        "users_pt_only_ratio": round(float(pt_only_users / max(1, len(business_assignments))), 6) if isinstance(business_assignments, dict) and business_assignments else 0.0,
        "users_pt_plus_extras_ratio": round(float(pt_plus_extras_users / max(1, len(business_assignments))), 6) if isinstance(business_assignments, dict) and business_assignments else 0.0,
        "pt_plus_composite_ratio": round(float(sum(1 for values in business_exceptions.values() if any(str(role).startswith("CP:") for role in values)) / max(1, len(business_assignments))), 6) if isinstance(business_exceptions, dict) and business_assignments else 0.0,
        "pt_plus_simple_ratio": round(float(sum(1 for values in business_exceptions.values() if any(not str(role).startswith("CP:") for role in values)) / max(1, len(business_assignments))), 6) if isinstance(business_exceptions, dict) and business_assignments else 0.0,
    }


def persist_benchmark_report(output_dir: str = OUTPUT_DIR, report_path: str = BENCHMARK_REPORT) -> Dict[str, Any]:
    out_dir = Path(output_dir)
    report: Dict[str, Any] = {"files_present": {}, "rows": {}, "json_sizes": {}}
    for name in TRACKED_FILES:
        path = out_dir / name
        report["files_present"][name] = path.exists()
        if name.endswith(".csv") and path.exists():
            try:
                report["rows"][name] = int(len(_read_csv_auto(path)))
            except Exception:
                report["rows"][name] = 0
        elif name.endswith(".json") and path.exists():
            payload = _load_json(path)
            report["json_sizes"][name] = len(payload) if hasattr(payload, "__len__") else 0

    report["quality_metrics"] = _compute_quality_metrics(out_dir)
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    with rp.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=4, ensure_ascii=False, sort_keys=True)
    return report
