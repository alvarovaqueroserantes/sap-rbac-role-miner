from __future__ import annotations

import json
import logging
import os
from collections import defaultdict

from src.config import (
    AGR_1251_BASE,
    ATOMIC_ROLE_CATALOG,
    CHECKPOINT_CLASSIFICATION,
    CHECKPOINT_COMPLIANCE,
    CHECKPOINT_SEMANTIC_LINKS,
    DATA_DIR,
    DICT_SU24,
    GRC_CATALOG_JSON,
    GRC_CATALOG_NPZ,
    MINING_DIAGNOSTICS,
    PIPELINE_RELEASE,
    ROLE_USER_MAP,
    deterministic_run_id,
    load_client_config,
    resolve_client_file_paths,
)
from src.f1_data_loader.grc_catalog import GRCFunctionalRiskEvaluator, load_grc_catalog
from src.f1_data_loader.preprocessor import SAPDataPreprocessor
from src.f3_miner.pattern_miner import TransactionMiner
from src.f4_builder.auth_injector import DeterministicAuthInjector
from src.f5_optimizer.multi_objective_optimizer import MOEADRoleOptimizer
from src.f8_exporter.sap_csv_formatter import SAPCSVExportFormatter
from utils.performance import configure_logging, log_phase_end, log_phase_start, measure_performance


@measure_performance()
def run_phase2_role_mining() -> None:
    cfg_hint = load_client_config()
    configure_logging(run_id=deterministic_run_id(cfg_hint), pipeline_release=PIPELINE_RELEASE)
    log_phase_start("F2", "comunidades, tensorización y optimización multiobjetivo")

    classification = {}
    if os.path.exists(CHECKPOINT_CLASSIFICATION):
        with open(CHECKPOINT_CLASSIFICATION, "r", encoding="utf-8") as f:
            classification = json.load(f)
    if not classification:
        logging.error("[F2] Falta tx_classification.json. Ejecuta la Fase 1.")
        return
    tx_core_set = {str(tx).upper() for tx in classification.get("core", [])}
    tx_seasonal_set = {str(tx).upper() for tx in classification.get("seasonal", [])}
    semantic_payload = {"semantic_links": [], "locked_components": []}
    if os.path.exists(CHECKPOINT_SEMANTIC_LINKS):
        with open(CHECKPOINT_SEMANTIC_LINKS, "r", encoding="utf-8") as f:
            semantic_payload = json.load(f)
    compliance_payload = {"se16_bucket": {}}
    if os.path.exists(CHECKPOINT_COMPLIANCE):
        with open(CHECKPOINT_COMPLIANCE, "r", encoding="utf-8") as f:
            compliance_payload = json.load(f)

    preprocessor = SAPDataPreprocessor(data_dir=DATA_DIR)
    data = preprocessor.process_all()
    cfg = resolve_client_file_paths(data["client_config"], DATA_DIR)
    thresholds = cfg.get("thresholds", {})
    rules = cfg.get("rules", {})
    flags = cfg.get("flags", {})
    grc_catalog = load_grc_catalog(GRC_CATALOG_NPZ, GRC_CATALOG_JSON)
    grc_evaluator = GRCFunctionalRiskEvaluator(
        catalog=grc_catalog,
        org_level_order=cfg.get("rules", {}).get("org_level_order", ["BUKRS", "WERKS", "EKORG"]),
    )

    df_trt = data["df_trt"]
    se16_bucket = data.get("se16_bucket", {})
    empirical_org_data = data.get("empirical_org_data", {})
    tcode_alias_map = {str(k).upper(): str(v).upper() for k, v in (data.get("tcode_alias_map", {}) or {}).items()}
    if not se16_bucket:
        se16_bucket = compliance_payload.get("se16_bucket", {})
    if df_trt.empty:
        logging.error("[F2] No hay datos transaccionales para minar.")
        return

    # Incluimos locks semánticos fuertes en el universo de minería.
    locked_txs = set()
    for edge in semantic_payload.get("semantic_links", []):
        locked_txs.add(str(edge.get("from", "")).upper())
        locked_txs.add(str(edge.get("to", "")).upper())
    ubiquitous_txs = set(
        map(
            lambda x: str(x).upper(),
            (classification.get("noise", {}) or {}).get("ubiquitous_background", []),
        )
    )
    include_seasonal = bool(flags.get("include_seasonal_in_mining", True))
    include_ubiquitous = bool(flags.get("include_ubiquitous_in_mining", True))
    selected_txs = tx_core_set.union(locked_txs)
    if include_seasonal:
        selected_txs = selected_txs.union(tx_seasonal_set)
    if include_ubiquitous:
        selected_txs = selected_txs.union(ubiquitous_txs)

    m_tx = defaultdict(set)
    for row in df_trt.itertuples(index=False):
        user = str(getattr(row, "User"))
        tcode = str(getattr(row, "TCODE")).upper()
        if tcode in selected_txs:
            m_tx[user].add(tcode)

    semantic_components = semantic_payload.get("locked_components", [])
    miner = TransactionMiner(
        min_support=float(thresholds.get("min_support", 0.05)),
        min_transactions_per_role=int(thresholds.get("min_transactions_per_role", 2)),
        seed=int(cfg.get("seed", 42)),
    )
    tcode_module_map = miner.build_tcode_module_map(
        tcodes=sorted(selected_txs.union({"SE16"})),
        cfg=cfg,
        data_dir=DATA_DIR,
        valid_tcodes=data.get("valid_tcodes", []),
        tcode_alias_map=tcode_alias_map,
    )
    workflow_atoms = list(semantic_payload.get("workflow_atoms", []) or [])

    candidates, miner_meta = miner.mine_candidates(
        dict(m_tx),
        empirical_org_data=empirical_org_data,
        workflow_atoms=workflow_atoms,
        tcode_module_map=tcode_module_map,
        cfg=cfg,
    )

    optimizer_trace = {"trace_id": "GREEDY-FALLBACK"}
    atomic_catalog = []
    role_modules: dict[str, str] = {}
    classification_for_optimizer = dict(classification)
    classification_for_optimizer["candidate_blueprints"] = miner_meta.get("candidate_blueprints", [])
    optimizer = MOEADRoleOptimizer(seed=int(cfg.get("seed", 42)))
    (
        final_roles,
        user_assignments,
        coverage_report,
        coverage_gaps,
        optimizer_trace,
        atomic_catalog,
        role_modules,
    ) = optimizer.optimize(
        dict(m_tx),
        candidates,
        tcode_module_map=tcode_module_map,
        classification=classification_for_optimizer,
        semantic_links=[(x.get("from", ""), x.get("to", "")) for x in semantic_payload.get("semantic_links", [])],
        community_labels=miner_meta.get("community_labels", {}),
        client_config=cfg,
        grc_evaluator=grc_evaluator,
    )

    # Encapsulación técnica obligatoria de SE16.
    se16_users = sorted({str(u).strip() for u in se16_bucket.keys() if str(u).strip()})
    if se16_users:
        se16_role = "SE16_TECH_0001"
        final_roles[se16_role] = {"SE16"}
        role_modules[se16_role] = "TECH_SE16"
        for user in se16_users:
            user_assignments.setdefault(user, [])
            if se16_role not in user_assignments[user]:
                user_assignments[user].append(se16_role)
            user_assignments[user] = sorted(set(user_assignments[user]))
        atomic_catalog.append(
            {
                "role_id": se16_role,
                "module": "TECH_SE16",
                "atomicity_score": 1.0,
                "tcode_count": 1,
                "support_users": int(len(se16_users)),
                "tcodes": ["SE16"],
                "compliance_role": True,
            }
        )

    role_user_map = defaultdict(list)
    for user, roles in user_assignments.items():
        for role in roles:
            role_user_map[role].append(user)
    used_roles = sorted(role_user_map.keys())
    filtered_role_tcodes = {role: sorted(set(map(str, final_roles.get(role, set())))) for role in used_roles}

    role_user_payload = {
        "role_user_map": {role: sorted(set(users)) for role, users in role_user_map.items()},
        "role_tcodes": filtered_role_tcodes,
        "role_module": {role: str(role_modules.get(role, "OTHER")).upper() for role in used_roles},
        "atomicity_score": {
            str(x.get("role_id")): float(x.get("atomicity_score", 0.0))
            for x in atomic_catalog
            if str(x.get("role_id"))
        },
        "optimizer_trace_id": str(optimizer_trace.get("trace_id", "TRACE-NA")),
        "coverage_report": coverage_report,
        "user_actual_tcodes": {
            str(user): sorted({str(tx).upper() for tx in txs})
            for user, txs in (
                df_trt.groupby("User", observed=True)["TCODE"].agg(lambda values: {_tx for _tx in map(str, values.tolist()) if _tx})
            ).to_dict().items()
        },
        "tcode_alias_map": tcode_alias_map,
    }
    with open(ROLE_USER_MAP, "w", encoding="utf-8") as f:
        json.dump(role_user_payload, f, indent=4, ensure_ascii=False, sort_keys=True)

    for gap in coverage_gaps:
        tx = str(gap.get("tx", "")).upper()
        gap.setdefault("module", str(tcode_module_map.get(tx, "OTHER")).upper())
        gap.setdefault("nsga_rank", 0)
        gap.setdefault("constraint_violation", "")
    with open(MINING_DIAGNOSTICS, "w", encoding="utf-8") as f:
        json.dump(
            {
                "coverage_gaps": coverage_gaps,
                "community_memberships": miner_meta.get("community_memberships", {}),
                "tensor_factors": miner_meta.get("tensor_factors", {}),
                "optimizer_trace": optimizer_trace,
                "candidate_blueprints": miner_meta.get("candidate_blueprints", []),
            },
            f,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
        )
    with open(ATOMIC_ROLE_CATALOG, "w", encoding="utf-8") as f:
        alias_sources = defaultdict(list)
        for raw_tx, canonical_tx in tcode_alias_map.items():
            alias_sources[str(canonical_tx).upper()].append(str(raw_tx).upper())
        enriched_catalog = []
        for item in atomic_catalog:
            enriched = dict(item)
            canonical_tcodes = sorted({str(tx).upper() for tx in enriched.get("tcodes", [])})
            enriched["canonical_tcodes"] = canonical_tcodes
            enriched["source_aliases"] = {
                tx: sorted(set(alias_sources.get(tx, [tx])))
                for tx in canonical_tcodes
            }
            enriched_catalog.append(enriched)
        json.dump(enriched_catalog, f, indent=4, ensure_ascii=False, sort_keys=True)

    with open(DICT_SU24, "r", encoding="utf-8") as f:
        su24_dict = json.load(f)

    injector = DeterministicAuthInjector(org_fields_standard=rules.get("org_fields_standard"))
    df_1251_base = injector.build_technical_roles(role_user_payload["role_tcodes"], su24_dict)
    SAPCSVExportFormatter(data_dir=DATA_DIR).write_agr_1251_base(df_1251_base, AGR_1251_BASE)

    logging.info(
        "[F2] roles=%d candidates=%d coverage=%.2f%% over=%.2f%% gaps=%d atomic=%d trace=%s",
        len(role_user_payload["role_tcodes"]),
        len(candidates),
        100.0 * float(coverage_report.get("coverage_ratio", 0.0)),
        100.0 * float(coverage_report.get("over_entitlement_ratio", 0.0)),
        len(coverage_gaps),
        len(atomic_catalog),
        str(optimizer_trace.get("trace_id", "TRACE-NA")),
    )
    logging.info(
        "[F2][PIPELINE] memberships=%d tensor_users=%d tensor_txs=%d grc_risks=%d",
        int(miner_meta.get("community_memberships", {}).get("n_communities", 0)),
        len(miner_meta.get("tensor_factors", {}).get("users", [])),
        len(miner_meta.get("tensor_factors", {}).get("txs", [])),
        len(grc_catalog.risk_ids),
    )
    log_phase_end(
        "F2",
        roles=len(role_user_payload["role_tcodes"]),
        candidates=len(candidates),
        coverage=round(float(coverage_report.get("coverage_ratio", 0.0)), 6),
        over=round(float(coverage_report.get("over_entitlement_ratio", 0.0)), 6),
        gaps=len(coverage_gaps),
        grc_risks=len(grc_catalog.risk_ids),
    )
