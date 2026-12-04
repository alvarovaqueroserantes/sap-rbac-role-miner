from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from typing import Any, Dict, List

import pandas as pd

from src.config import (
    AGR_1251_BASE,
    AGR_1252,
    AGR_AGRS,
    AGR_DEFINE,
    AGR_USERS,
    AGR_USERS_DERIVED_TECH,
    ATOMIC_ROLE_CATALOG,
    BMF_FACTORIZATION_REPORT,
    BUSINESS_ROLES_CSV,
    BUSINESS_ROLES_JSON,
    COMPOSITE_ROLES_JSON,
    DATA_DIR,
    DICT_SU24,
    DICT_EMPIRICAL_ORG,
    GRC_CATALOG_JSON,
    GRC_CATALOG_NPZ,
    ICEBERG_PRUNING_REPORT,
    NOMENCLATURE_REGISTRY_JSON,
    PIPELINE_RELEASE,
    ROLE_USER_MAP,
    SAT_SOD_VALIDATION,
    TENSOR_BUSINESS_ROLE_REPORT,
    TX_EMBEDDINGS,
    deterministic_run_id,
    load_client_config,
    resolve_client_file_paths,
)
from src.f1_data_loader.grc_catalog import GRCFunctionalRiskEvaluator, build_role_org_map, load_grc_catalog
from src.f6_hierarchy.graph_builder import EmpiricalGraphBuilder
from src.f4_builder.auth_injector import DeterministicAuthInjector
from src.f6_hierarchy.hierarchy_lattice_builder import HierarchyLatticeBuilder
from src.f7_enrichment.boolean_factor_role_builder import BooleanFactorRoleBuilder
from src.f7_enrichment.business_role_tensor_builder import BusinessRoleTensorBuilder
from src.f7_enrichment.nomenclature_engine import NomenclatureEngine
from src.f7_enrichment.sat_sod_validator import TensorSoDValidator
from src.f8_exporter.export_canonicalizer import ExportCanonicalizer
from src.f8_exporter.json_generator import SemanticPayloadGenerator
from src.f8_exporter.output_manager import cleanup_legacy_outputs
from src.f8_exporter.sap_csv_formatter import SAPCSVExportFormatter
from utils.performance import configure_logging, log_phase_end, log_phase_start, measure_performance, set_runtime_context


def _load_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_csv_auto(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, sep=None, engine="python", dtype=str)
    except Exception:
        return pd.read_csv(path, sep=";", dtype=str)


def _build_role_ancestor_map(tree_view: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    ancestors: Dict[str, List[str]] = {}

    def visit(node: Dict[str, Any], stack: List[str]) -> None:
        role_id = str(node.get("role_id", ""))
        if role_id:
            ancestors[role_id] = list(stack)
        for child in node.get("derivatives", []) or []:
            visit(child, stack + ([role_id] if role_id else []))

    for node in tree_view:
        visit(node, [])
    return ancestors


def _group_users_by_role(df_users: pd.DataFrame) -> Dict[str, List[str]]:
    if df_users.empty:
        return {}
    grouped = df_users.groupby("AGR_NAME", observed=True)["UNAME"].agg(lambda values: sorted({str(v) for v in values if str(v)}))
    return grouped.to_dict()


def _group_roles_by_user(df_users: pd.DataFrame) -> Dict[str, List[str]]:
    if df_users.empty:
        return {}
    grouped = df_users.groupby("UNAME", observed=True)["AGR_NAME"].agg(lambda values: sorted({str(v) for v in values if str(v)}))
    return grouped.to_dict()


def _to_dataframe(rows: List[Dict[str, Any]], columns: List[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def _build_business_user_rows(user_business_role_map: Dict[str, List[str]], user_business_exceptions: Dict[str, List[str]]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for user, roles in sorted((user_business_role_map or {}).items()):
        exception_set = {str(role) for role in (user_business_exceptions or {}).get(str(user), []) if str(role)}
        for role in sorted({str(role) for role in roles if str(role)}):
            source = "business_role_first"
            if role in exception_set:
                source = "business_role_exception"
            rows.append({"AGR_NAME": role, "UNAME": str(user), "SOURCE": source})
    return rows


@measure_performance()
def run_phase3_topology_and_exports() -> None:
    cfg_hint = load_client_config()
    configure_logging(run_id=deterministic_run_id(cfg_hint), pipeline_release=PIPELINE_RELEASE)
    log_phase_start("F3", "topología, iceberg seguro, SAT y exports")

    if not os.path.exists(AGR_1251_BASE):
        logging.error("[F3] Falta NEW_AGR_1251_BASE.csv. Ejecuta la Fase 2.")
        return

    cfg = resolve_client_file_paths(load_client_config())
    role_user_payload = _load_json(ROLE_USER_MAP, {})
    empirical_org_data = _load_json(DICT_EMPIRICAL_ORG, {})
    atomic_role_catalog = _load_json(ATOMIC_ROLE_CATALOG, [])
    tx_embeddings = _load_json(TX_EMBEDDINGS, {"tx_embeddings": {}})
    su24_dict = _load_json(DICT_SU24, {})
    injector = DeterministicAuthInjector(org_fields_standard=cfg.get("rules", {}).get("org_fields_standard"))
    df_1251_base = injector.build_technical_roles(role_user_payload.get("role_tcodes", {}), su24_dict)
    grc_catalog = load_grc_catalog(GRC_CATALOG_NPZ, GRC_CATALOG_JSON)
    grc_evaluator = GRCFunctionalRiskEvaluator(
        catalog=grc_catalog,
        org_level_order=cfg.get("rules", {}).get("org_level_order", ["BUKRS", "WERKS", "EKORG"]),
    )
    set_runtime_context(
        solver_backend="boolean_tensor",
        grc_matrix_shapes=(
            f"tx_func={grc_catalog.tx_func_matrix.shape[0]}x{grc_catalog.tx_func_matrix.shape[1]};"
            f"risk_func={grc_catalog.risk_func_matrix.shape[0]}x{grc_catalog.risk_func_matrix.shape[1]}"
        ),
    )

    builder = EmpiricalGraphBuilder()
    graph_data = builder.build_topology(
        df_1251_base=df_1251_base,
        role_user_payload=role_user_payload,
        empirical_org_data=empirical_org_data,
        tx_embeddings=tx_embeddings,
        cfg=cfg,
    )
    lattice_builder = HierarchyLatticeBuilder()
    lattice = lattice_builder.build_hierarchy(
        graph_data=graph_data,
        org_level_order=[str(x).upper() for x in cfg.get("rules", {}).get("org_level_order", ["BUKRS", "WERKS", "EKORG"])],
        runtime_cfg=cfg.get("runtime", {}),
        grc_evaluator=grc_evaluator,
        su24_dict=su24_dict,
        user_actual_tcodes=role_user_payload.get("user_actual_tcodes", {}),
    )

    df_define = lattice.get("df_define", graph_data["NEW_AGR_DEFINE"])
    df_1252 = lattice.get("df_1252", graph_data["NEW_AGR_1252"])
    df_users_direct = lattice.get("df_users_direct", graph_data["NEW_AGR_USERS_DERIVED_TECH"])
    formatter = SAPCSVExportFormatter(data_dir=DATA_DIR)

    role_ancestor_map = _build_role_ancestor_map(lattice.get("tree_view", []))
    user_direct_role_map = _group_roles_by_user(df_users_direct)
    role_user_map = _group_users_by_role(df_users_direct)
    role_tcodes = {
        str(role): sorted({str(tx).upper() for tx in txs})
        for role, txs in lattice.get("role_tcodes", graph_data.get("role_tcodes", {})).items()
    }
    role_module_map = dict(role_user_payload.get("role_module", {}))
    for role, ancestors in role_ancestor_map.items():
        master = ancestors[0] if ancestors else role
        role_module_map.setdefault(role, str(role_module_map.get(master, "OTHER")).upper())

    role_org_map = build_role_org_map(df_1252)
    user_actual_tcodes = role_user_payload.get("user_actual_tcodes", {})
    sat_validator = TensorSoDValidator(catalog=grc_catalog)
    sat_validation = sat_validator.validate(
        user_direct_role_map=user_direct_role_map,
        role_tcodes=role_tcodes,
        role_org_map=role_org_map,
        su24_dict=su24_dict,
        user_actual_tcodes=user_actual_tcodes,
        client_config=cfg,
    )
    if any(result.get("status") == "unsat" for result in sat_validation.get("users", {}).values()):
        repaired_map: Dict[str, List[str]] = {}
        for user, roles in sorted(user_direct_role_map.items()):
            current_roles = list(roles)
            while current_roles:
                probe = sat_validator.validate(
                    user_direct_role_map={user: current_roles},
                    role_tcodes=role_tcodes,
                    role_org_map=role_org_map,
                    su24_dict=su24_dict,
                    user_actual_tcodes={user: user_actual_tcodes.get(user, [])},
                    client_config=cfg,
                )
                result = probe.get("users", {}).get(user, {})
                if result.get("status") == "sat":
                    break
                conflicting = result.get("conflicting_roles", [])
                if conflicting:
                    actual_user_txs = {str(tx).upper() for tx in user_actual_tcodes.get(user, [])}
                    scored_conflicts = []
                    for role in conflicting:
                        role_set = {str(tx).upper() for tx in role_tcodes.get(role, [])}.intersection(actual_user_txs)
                        other_set = set()
                        for other_role in current_roles:
                            if other_role == role:
                                continue
                            other_set.update({str(tx).upper() for tx in role_tcodes.get(other_role, [])}.intersection(actual_user_txs))
                        unique_loss = len(role_set - other_set)
                        scored_conflicts.append((unique_loss, len(role_set), str(role)))
                    scored_conflicts.sort(key=lambda item: (item[0], item[1], item[2]))
                    role_to_remove = scored_conflicts[0][2]
                    current_roles = [role for role in current_roles if role != role_to_remove]
                else:
                    current_roles = current_roles[:-1]
            repaired_map[user] = sorted(set(current_roles))
        user_direct_role_map = repaired_map
        role_user_map = defaultdict(list)
        for user, roles in user_direct_role_map.items():
            for role in roles:
                role_user_map[str(role)].append(str(user))
        role_user_map = {role: sorted(set(users)) for role, users in role_user_map.items()}
        sat_validation = sat_validator.validate(
            user_direct_role_map=user_direct_role_map,
            role_tcodes=role_tcodes,
            role_org_map=role_org_map,
            su24_dict=su24_dict,
            user_actual_tcodes=user_actual_tcodes,
            client_config=cfg,
        )
    set_runtime_context(
        equivalence_classes=int(sat_validation.get("equivalence_classes", 0)),
        solver_backend=str(sat_validation.get("solver", "boolean_tensor")),
    )
    with open(SAT_SOD_VALIDATION, "w", encoding="utf-8") as fh:
        json.dump(sat_validation, fh, indent=4, ensure_ascii=False, sort_keys=True)

    composite_builder = BooleanFactorRoleBuilder(seed=int(cfg.get("seed", 42)))
    composite_payload = composite_builder.build_composite_roles(
        user_direct_role_map=user_direct_role_map,
        role_module_map=role_module_map,
        cfg=cfg,
    )
    business_builder = BusinessRoleTensorBuilder(seed=int(cfg.get("seed", 42)))
    business_payload = business_builder.build_business_roles(
        user_direct_role_map=user_direct_role_map,
        user_composite_role_map=composite_payload.get("user_composite_role_map", {}),
        composite_role_components=composite_payload.get("composite_role_components", {}),
        role_ancestor_map=role_ancestor_map,
        df_1252=df_1252,
        role_module_map=role_module_map,
        cfg=cfg,
    )
    df_agr_agrs = _to_dataframe(
        composite_payload.get("agr_agrs_rows", []),
        ["AGR_NAME", "CHILD_AGR", "COMPONENT_TYPE", "SOURCE", "CONFIDENCE"],
    )
    df_agr_users = _to_dataframe(
        _build_business_user_rows(
            business_payload.get("user_business_role_map", {}),
            business_payload.get("user_business_exceptions", {}),
        ),
        ["AGR_NAME", "UNAME", "SOURCE"],
    )
    df_business_roles = _to_dataframe(
        business_payload.get("business_role_rows", []),
        ["BUSINESS_ROLE", "COMPONENT_TYPE", "COMPONENT_ID", "SOURCE", "WEIGHT", "IS_EXCEPTION"],
    )
    user_role_assignment = {
        "assignment_model": "business_role_first",
        "user_business_role_map": business_payload.get("user_business_role_map", {}),
        "user_composite_role_map": composite_payload.get("user_composite_role_map", {}),
        "composite_role_components": composite_payload.get("composite_role_components", {}),
        "business_role_components": business_payload.get("business_role_components", {}),
        "user_business_exceptions": business_payload.get("user_business_exceptions", {}),
        "user_simple_exceptions": {
            str(user): sorted(
                str(role)
                for role in (business_payload.get("user_business_exceptions", {}) or {}).get(str(user), [])
                if str(role) in role_tcodes
            )
            for user in sorted((business_payload.get("user_business_exceptions", {}) or {}).keys())
        },
        "user_direct_role_map": user_direct_role_map,
        "role_user_map": role_user_map,
        "role_ancestor_map": role_ancestor_map,
        "role_tcodes": {
            str(role): sorted({str(tx).upper() for tx in role_tcodes.get(role, [])})
            for role in sorted(role_tcodes.keys())
        },
        "sat_validation_ref": os.path.basename(SAT_SOD_VALIDATION),
        "coverage_report": role_user_payload.get("coverage_report", {}),
    }
    naming_engine = NomenclatureEngine()
    naming_payload = naming_engine.assign(
        tree_view=lattice.get("tree_view", []),
        role_module_map=role_module_map,
        composite_roles=composite_payload.get("composite_roles", []),
        business_roles=business_payload.get("business_roles", []),
        cfg=cfg,
    )
    canonicalizer = ExportCanonicalizer(nomenclature_registry=naming_payload, client_config=cfg)
    canonical = canonicalizer.canonicalize(
        tree_view=lattice.get("tree_view", []),
        flat_view=lattice.get("flat_view", {"nodes": [], "edges": []}),
        df_1251_base=df_1251_base,
        df_define=df_define,
        df_1252=df_1252,
        df_users_derived_tech=df_users_direct,
        df_agr_agrs=df_agr_agrs,
        df_users_business=df_agr_users,
        df_business_roles=df_business_roles,
        role_user_payload=role_user_payload,
        user_role_assignment=user_role_assignment,
        atomic_role_catalog=atomic_role_catalog,
        composite_roles=composite_payload.get("composite_roles", []),
        business_roles=business_payload.get("business_roles", []),
    )
    formatter.write_agr_1251_base(canonical["df_1251_base"], AGR_1251_BASE)
    formatter.write_agr_define(canonical["df_define"], AGR_DEFINE)
    formatter.write_agr_1252(canonical["df_1252"], AGR_1252)
    formatter.write_agr_users(canonical["df_users_derived_tech"], AGR_USERS_DERIVED_TECH)
    formatter.write_agr_agrs(canonical["df_agr_agrs"], AGR_AGRS)
    formatter.write_business_roles(canonical["df_business_roles"], BUSINESS_ROLES_CSV)
    formatter.write_agr_users(canonical["df_users_business"], AGR_USERS)
    with open(COMPOSITE_ROLES_JSON, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "items": canonical["composite_roles"],
                "factorization": composite_payload.get("factorization_report", {}),
            },
            fh,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
        )
    with open(BUSINESS_ROLES_JSON, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "items": canonical["business_roles"],
                "tensor_report": business_payload.get("tensor_report", {}),
            },
            fh,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
        )
    with open(BMF_FACTORIZATION_REPORT, "w", encoding="utf-8") as fh:
        json.dump(composite_payload.get("factorization_report", {}), fh, indent=4, ensure_ascii=False, sort_keys=True)
    with open(TENSOR_BUSINESS_ROLE_REPORT, "w", encoding="utf-8") as fh:
        json.dump(business_payload.get("tensor_report", {}), fh, indent=4, ensure_ascii=False, sort_keys=True)
    cleanup_legacy_outputs()
    generator = SemanticPayloadGenerator()
    generator.generate_payload(
        tree_view=canonical["tree_view"],
        flat_view=canonical["flat_view"],
        user_role_assignment=canonical["user_role_assignment"],
        sat_validation=sat_validation,
        atomic_role_catalog=canonical["atomic_role_catalog"],
        nomenclature_registry=naming_payload,
        composite_roles={"items": canonical["composite_roles"], "factorization": composite_payload.get("factorization_report", {})},
        business_roles={"items": canonical["business_roles"], "tensor_report": business_payload.get("tensor_report", {})},
        bmf_factorization_report=composite_payload.get("factorization_report", {}),
        tensor_business_role_report=business_payload.get("tensor_report", {}),
        non_tcode_executions=_load_json(os.path.join(os.path.dirname(SAT_SOD_VALIDATION), "non_tcode_executions.json"), []),
        tcode_canonicalization_report=_load_json(os.path.join(os.path.dirname(SAT_SOD_VALIDATION), "tcode_canonicalization_report.json"), {}),
    )
    with open(NOMENCLATURE_REGISTRY_JSON, "w", encoding="utf-8") as fh:
        json.dump(naming_payload, fh, indent=4, ensure_ascii=False, sort_keys=True)
    with open(ICEBERG_PRUNING_REPORT, "w", encoding="utf-8") as fh:
        json.dump(lattice.get("iceberg_pruning_report", []), fh, indent=4, ensure_ascii=False, sort_keys=True)

    logging.info(
        "[F3][PIPELINE] define_rows=%d org_rows=%d users_direct=%d users_business=%d masters=%d composites=%d business_roles=%d sat_pass=%.2f%%",
        len(df_define),
        len(df_1252),
        len(df_users_direct),
        len(df_agr_users),
        len(canonical["tree_view"]),
        len(composite_payload.get("composite_roles", [])),
        len(business_payload.get("business_roles", [])),
        100.0 * float(sat_validation.get("sat_pass_rate", 0.0)),
    )
    log_phase_end(
        "F3",
        define_rows=len(df_define),
        org_rows=len(df_1252),
        users_direct=len(df_users_direct),
        users_business=len(df_agr_users),
        masters=len(canonical["tree_view"]),
        composites=len(composite_payload.get("composite_roles", [])),
        business_roles=len(business_payload.get("business_roles", [])),
        sat_pass=round(float(sat_validation.get("sat_pass_rate", 0.0)), 6),
    )
