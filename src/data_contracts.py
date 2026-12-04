from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Sequence

import pandas as pd

from src.config import (
    ATOMIC_ROLE_CATALOG,
    BENCHMARK_REPORT,
    BMF_FACTORIZATION_REPORT,
    COMPOSITE_ROLES_JSON,
    BUSINESS_ROLES_CSV,
    BUSINESS_ROLES_JSON,
    GRC_CATALOG_JSON,
    ICEBERG_PRUNING_REPORT,
    MINING_DIAGNOSTICS,
    NOMENCLATURE_REGISTRY_JSON,
    NON_TCODE_EXECUTIONS,
    OUTPUT_DIR,
    AGR_AGRS,
    AGR_NON_TRAN,
    AGR_USERS,
    ROLES_HIERARCHY_JSON,
    RUN_MANIFEST,
    SAT_SOD_VALIDATION,
    TCODE_CANONICALIZATION_REPORT,
    TENSOR_BUSINESS_ROLE_REPORT,
    TX_EMBEDDINGS,
    USER_ROLE_ASSIGNMENT,
    CHECKPOINT_CLASSIFICATION,
    CHECKPOINT_COMPLIANCE,
    CHECKPOINT_SEMANTIC_LINKS,
    DICT_EMPIRICAL_ORG,
    DICT_SU24,
    ROLE_USER_MAP,
)


def _require_exact_header(path: Path, expected: Sequence[str], delimiter: str) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        header = next(reader, [])
    if list(header) != list(expected):
        raise ValueError(f"{path.name}: invalid header {header}")


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


DEPRECATED_OUTPUT_NAMES = {
    "csv_exports",
    "workflow_atoms.json",
    "process_model_summary.json",
    "community_memberships.json",
    "tensor_factors.json",
    "optimizer_trace.json",
    "tx_coverage_gaps.json",
    "roles_hierarchy_flat.json",
    "tx_core.json",
    "tx_seasonal.json",
    "tx_noise.json",
    "fiori_topology.json",
}

DEPRECATED_OUTPUT_VERSION_RE = re.compile(r".+_v\d+(?:[^/]*)\.(?:json|npz)$")


def _collect_unsupported_outputs(out: Path) -> list[str]:
    found: set[str] = set()
    for name in DEPRECATED_OUTPUT_NAMES:
        if (out / name).exists():
            found.add(name)
    for target in out.iterdir():
        if target.is_file() and DEPRECATED_OUTPUT_VERSION_RE.match(target.name):
            found.add(target.name)
    return sorted(found)


def validate_outputs(output_dir: str = OUTPUT_DIR) -> None:
    out = Path(output_dir)
    required_json = [
        Path(CHECKPOINT_CLASSIFICATION).name,
        Path(CHECKPOINT_SEMANTIC_LINKS).name,
        Path(CHECKPOINT_COMPLIANCE).name,
        Path(NON_TCODE_EXECUTIONS).name,
        Path(TCODE_CANONICALIZATION_REPORT).name,
        Path(DICT_SU24).name,
        Path(DICT_EMPIRICAL_ORG).name,
        Path(ROLE_USER_MAP).name,
        Path(TX_EMBEDDINGS).name,
        Path(MINING_DIAGNOSTICS).name,
        Path(ATOMIC_ROLE_CATALOG).name,
        Path(SAT_SOD_VALIDATION).name,
        Path(ROLES_HIERARCHY_JSON).name,
        Path(USER_ROLE_ASSIGNMENT).name,
        Path(BENCHMARK_REPORT).name,
        Path(ICEBERG_PRUNING_REPORT).name,
        Path(NOMENCLATURE_REGISTRY_JSON).name,
        Path(COMPOSITE_ROLES_JSON).name,
        Path(BUSINESS_ROLES_JSON).name,
        Path(BMF_FACTORIZATION_REPORT).name,
        Path(TENSOR_BUSINESS_ROLE_REPORT).name,
        Path(GRC_CATALOG_JSON).name,
        Path(RUN_MANIFEST).name,
    ]
    for name in required_json:
        target = out / name
        if not target.exists():
            raise ValueError(f"Missing output: {name}")
        with target.open("r", encoding="utf-8") as fh:
            json.load(fh)

    required_csv_headers = [
        (
            "NEW_AGR_1251_BASE.csv",
            ",",
            [
                "Mdte.",
                "Rol",
                "ID",
                "Objeto",
                "Actual.maestro usuario: Nombr.autoriz.",
                "Variante",
                "Nom.campo",
                "Valor de la autorización",
                "Valor de la autorización",
                "Status del objeto",
                "Indica, si objeto es borrado",
                "Indica, si objeto es copiado",
                "Indica, si el objeto es nuevo",
                "ID",
            ],
        ),
        (
            "NEW_AGR_DEFINE.csv",
            ",",
            [
                "Mdte.",
                "Rol",
                "Rol",
                "Usuario",
                "Fecha",
                "Hora",
                "Cronomarcador UTC en forma breve (AAAAMM",
                "Usuario",
                "Fecha",
                "Hora",
                "Cronomarcador UTC en forma breve (AAAAMM",
                "Atributos",
                "Descripción breve del rol",
            ],
        ),
        (
            "NEW_AGR_1252.csv",
            ";",
            ["Mdte.", "Rol", "ID", "Nivel org.", "Valor de la autorización", "Valor de la autorización"],
        ),
        (
            "NEW_AGR_USERS_DERIVED_TECH.csv",
            ";",
            [
                "Mdte.",
                "Rol",
                "Usuario",
                "Fecha de inicio",
                "Fecha fin",
                "Excluido",
                "Fecha",
                "Hora",
                "Cronomarcador UTC en forma breve (AAAAMM",
                "Asignación proviene de gestión organizac",
                "Asignación proviene de rol compuesto",
            ],
        ),
        (
            Path(AGR_USERS).name,
            ";",
            [
                "Mdte.",
                "Rol",
                "Usuario",
                "Fecha de inicio",
                "Fecha fin",
                "Excluido",
                "Fecha",
                "Hora",
                "Cronomarcador UTC en forma breve (AAAAMM",
                "Asignación proviene de gestión organizac",
                "Asignación proviene de rol compuesto",
            ],
        ),
        (
            Path(AGR_AGRS).name,
            ";",
            ["Mdte.", "Rol compuesto", "Rol", "Activa"],
        ),
        (
            Path(AGR_NON_TRAN).name,
            ";",
            ["User", "Raw Identifier", "Periodo", "Task Type", "Descripcion", "Steps", "Reason"],
        ),
        (
            Path(BUSINESS_ROLES_CSV).name,
            ";",
            ["BUSINESS_ROLE", "COMPONENT_TYPE", "COMPONENT_ID", "SOURCE", "WEIGHT", "IS_EXCEPTION"],
        ),
    ]
    for name, delimiter, header in required_csv_headers:
        target = out / name
        if not target.exists():
            raise ValueError(f"Missing output: {name}")
        _require_exact_header(target, header, delimiter)

    assignment_path = out / Path(USER_ROLE_ASSIGNMENT).name
    with assignment_path.open("r", encoding="utf-8") as fh:
        assignment = json.load(fh)
    if assignment.get("assignment_model") not in {"direct_leaf", "composite_first", "business_role_first"}:
        raise ValueError(f"{assignment_path.name}: invalid assignment_model")
    if "user_direct_role_map" not in assignment:
        raise ValueError(f"{assignment_path.name}: missing user_direct_role_map")
    if "role_ancestor_map" not in assignment:
        raise ValueError(f"{assignment_path.name}: missing role_ancestor_map")
    if assignment.get("assignment_model") == "composite_first":
        if "user_business_role_map" not in assignment:
            raise ValueError(f"{assignment_path.name}: missing user_business_role_map")
        if "composite_role_components" not in assignment:
            raise ValueError(f"{assignment_path.name}: missing composite_role_components")
    if assignment.get("assignment_model") == "business_role_first":
        for key in ["user_business_role_map", "business_role_components", "user_composite_role_map", "composite_role_components"]:
            if key not in assignment:
                raise ValueError(f"{assignment_path.name}: missing {key}")
    all_roles = {str(role) for roles in assignment.get("user_direct_role_map", {}).values() for role in roles}
    ancestor_map = assignment.get("role_ancestor_map", {})
    for role in all_roles:
        ancestors = ancestor_map.get(str(role), [])
        if not isinstance(ancestors, list):
            raise ValueError(f"{assignment_path.name}: role_ancestor_map must contain lists")
        if not ancestors:
            raise ValueError(f"{assignment_path.name}: direct assignments must not point to masters")

    sat_path = out / Path(SAT_SOD_VALIDATION).name
    with sat_path.open("r", encoding="utf-8") as fh:
        sat_payload = json.load(fh)
    for user, result in sat_payload.get("users", {}).items():
        if result.get("status") == "unsat" and user in assignment.get("user_direct_role_map", {}):
            raise ValueError(f"{sat_path.name}: unsat assignment exported for user {user}")

    nomenclature_path = out / Path(NOMENCLATURE_REGISTRY_JSON).name
    with nomenclature_path.open("r", encoding="utf-8") as fh:
        nomenclature_payload = json.load(fh)
    for item in nomenclature_payload.get("registry", []):
        if item.get("role_kind") not in {"master", "derived", "composite", "business_role"}:
            raise ValueError(f"{nomenclature_path.name}: unsupported role_kind {item.get('role_kind')}")
        if item.get("export_scope") != "sap_authorization":
            raise ValueError(f"{nomenclature_path.name}: unsupported export_scope {item.get('export_scope')}")

    hierarchy_path = out / Path(ROLES_HIERARCHY_JSON).name
    with hierarchy_path.open("r", encoding="utf-8") as fh:
        hierarchy = json.load(fh)
    roots = hierarchy if isinstance(hierarchy, list) else hierarchy.get("items", [])
    stack = [(node, 1) for node in roots]
    while stack:
        node, depth = stack.pop()
        if depth > 2:
            raise ValueError(f"{hierarchy_path.name}: hierarchy depth exceeds 2")
        for child in node.get("derivatives", []) or []:
            stack.append((child, depth + 1))

    business_roles_path = out / Path(BUSINESS_ROLES_JSON).name
    with business_roles_path.open("r", encoding="utf-8") as fh:
        business_roles_payload = json.load(fh)
    business_role_ids = {
        str(item.get("business_role_id", "")).strip()
        for item in ((business_roles_payload.get("items", []) if isinstance(business_roles_payload, dict) else []) or [])
        if str(item.get("business_role_id", "")).strip()
    }
    business_csv_path = out / Path(BUSINESS_ROLES_CSV).name
    business_csv = pd.read_csv(business_csv_path, sep=";", dtype=str)
    csv_pt_ids = {str(value).strip() for value in business_csv.get("BUSINESS_ROLE", pd.Series(dtype=str)).tolist() if str(value).strip()}
    if not csv_pt_ids.issubset(business_role_ids):
        raise ValueError(f"{business_csv_path.name}: exported business roles missing in {business_roles_path.name}")
    if assignment.get("assignment_model") == "business_role_first" and business_role_ids:
        df_users = pd.read_csv(out / Path(AGR_USERS).name, sep=";", dtype=str)
        assigned_roles = {
            str(value).strip()
            for value in df_users.get("Rol", pd.Series(dtype=str)).tolist()
            if str(value).strip()
        }
        if not assigned_roles.intersection(business_role_ids):
            raise ValueError(f"{Path(AGR_USERS).name}: no business roles assigned despite business_role_first model")

        composite_ids = {
            str(item.get("composite_role_id", "")).strip()
            for item in ((_load_json(out / Path(COMPOSITE_ROLES_JSON).name) or {}).get("items", []) or [])
            if str(item.get("composite_role_id", "")).strip()
        }
        simple_ids = set(map(str, assignment.get("role_tcodes", {}).keys()))
        for row in business_csv.fillna("").itertuples(index=False):
            component_type = str(getattr(row, "COMPONENT_TYPE", "")).strip()
            component_id = str(getattr(row, "COMPONENT_ID", "")).strip()
            if component_type == "composite" and component_id not in composite_ids:
                raise ValueError(f"{business_csv_path.name}: unknown composite component {component_id}")
            if component_type == "simple" and component_id not in simple_ids:
                raise ValueError(f"{business_csv_path.name}: unknown simple component {component_id}")

    for name in _collect_unsupported_outputs(out):
        raise ValueError(f"Unsupported output emitted: {name}")
