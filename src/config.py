from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


PIPELINE_RELEASE = "production"
PIPELINE_PROFILE = "default"
PIPELINE_LABEL = "production backend pipeline with TADIR gating, GRC validation, BMF composites and tensor business roles"


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = str(PROJECT_ROOT / "data")
OUTPUT_DIR = str(PROJECT_ROOT / "output")
CONFIGS_DIR = PROJECT_ROOT / "configs" / "client"
DATA_CONTRACTS_DIR = PROJECT_ROOT / "data_contracts"
SUPPORTED_CLIENT_CONFIG = CONFIGS_DIR / "default.yaml"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CONFIGS_DIR, exist_ok=True)
os.makedirs(DATA_CONTRACTS_DIR, exist_ok=True)


CHECKPOINT_CLASSIFICATION = os.path.join(OUTPUT_DIR, "tx_classification.json")
CHECKPOINT_SEMANTIC_LINKS = os.path.join(OUTPUT_DIR, "process_mining.json")
CHECKPOINT_COMPLIANCE = os.path.join(OUTPUT_DIR, "compliance_report.json")
NON_TCODE_EXECUTIONS = os.path.join(OUTPUT_DIR, "non_tcode_executions.json")
TCODE_CANONICALIZATION_REPORT = os.path.join(OUTPUT_DIR, "tcode_canonicalization_report.json")

TX_EMBEDDINGS = os.path.join(OUTPUT_DIR, "tx_embeddings.json")
MINING_DIAGNOSTICS = os.path.join(OUTPUT_DIR, "mining_diagnostics.json")
ATOMIC_ROLE_CATALOG = os.path.join(OUTPUT_DIR, "atomic_role_catalog.json")
SAT_SOD_VALIDATION = os.path.join(OUTPUT_DIR, "sat_sod_validation.json")
ROLES_HIERARCHY_JSON = os.path.join(OUTPUT_DIR, "roles_hierarchy.json")
USER_ROLE_ASSIGNMENT = os.path.join(OUTPUT_DIR, "user_role_assignment.json")
ICEBERG_PRUNING_REPORT = os.path.join(OUTPUT_DIR, "iceberg_pruning_report.json")
NOMENCLATURE_REGISTRY_JSON = os.path.join(OUTPUT_DIR, "nomenclature_registry.json")
GRC_CATALOG_NPZ = os.path.join(OUTPUT_DIR, "grc_catalog.npz")
GRC_CATALOG_JSON = os.path.join(OUTPUT_DIR, "grc_catalog.json")
RUN_MANIFEST = os.path.join(OUTPUT_DIR, "run_manifest.json")
COMPOSITE_ROLES_JSON = os.path.join(OUTPUT_DIR, "composite_roles.json")
BUSINESS_ROLES_JSON = os.path.join(OUTPUT_DIR, "business_roles.json")
BMF_FACTORIZATION_REPORT = os.path.join(OUTPUT_DIR, "bmf_factorization_report.json")
TENSOR_BUSINESS_ROLE_REPORT = os.path.join(OUTPUT_DIR, "tensor_business_role_report.json")

DICT_SU24 = os.path.join(OUTPUT_DIR, "su24_dict.json")
DICT_EMPIRICAL_ORG = os.path.join(OUTPUT_DIR, "empirical_org_data.json")
ROLE_USER_MAP = os.path.join(OUTPUT_DIR, "role_user_map.json")
BENCHMARK_REPORT = os.path.join(OUTPUT_DIR, "benchmark_report.json")

AGR_1251_BASE = os.path.join(OUTPUT_DIR, "NEW_AGR_1251_BASE.csv")
AGR_DEFINE = os.path.join(OUTPUT_DIR, "NEW_AGR_DEFINE.csv")
AGR_1252 = os.path.join(OUTPUT_DIR, "NEW_AGR_1252.csv")
AGR_USERS_DERIVED_TECH = os.path.join(OUTPUT_DIR, "NEW_AGR_USERS_DERIVED_TECH.csv")
AGR_USERS = os.path.join(OUTPUT_DIR, "NEW_AGR_USERS.csv")
AGR_AGRS = os.path.join(OUTPUT_DIR, "NEW_AGR_AGRS.csv")
AGR_NON_TRAN = os.path.join(OUTPUT_DIR, "NEW_AGR_NON_TRAN.csv")
BUSINESS_ROLES_CSV = os.path.join(OUTPUT_DIR, "NEW_BUSINESS_ROLES.csv")


def _default_client_config() -> Dict[str, Any]:
    return {
        "client_name": PIPELINE_PROFILE,
        "seed": 42,
        "files": {
            "users": "Usuarios y Roles Noruega.csv",
            "trt": "TRT_y_PROG_usados_XP8_500_01.01.2025_28.02.2026.csv",
            "usobx": ["USOBX_TRAN_1.csv", "USOBX_TRAN_2.csv"],
            "usobt": ["USOBT_C_TRAN_1.csv", "USOBT_TRAN_2.csv"],
            "bkpf": "BKPF_FB01.csv",
            "bseg": "BSEG_FB01.csv",
            "t003": "T003_BKPF_BRGRU.csv",
            "ekko": "EKKO.csv",
            "ekpo": "EKPO.csv",
            "eban": "EBAN.csv",
            "license_costs": "license_costs.csv",
            "hr_fallback": "hr_org_map.csv",
            "grc_function_action": "GRAC XP8 500 1_Funcion_Accion.csv",
            "grc_risk_function": "GRAC XP8 500 1_Riesgo_Funcion.csv",
            "grc_functions": "GRAC XP8 500 1_Funciones.csv",
            "grc_risks": "GRAC XP8 500 1_Riesgos.csv",
            "tadir": "TADIR-TRAN.csv",
            "tstc": "TSTC.csv",
            "tcode_equivalences": "tcode_equivalences.csv",
        },
        "columns": {
            "users": {"user": ["Usuarios", "USER", "User", "uname"]},
            "trt": {
                "user": ["User", "Usuarios", "USNAM", "ERNAM", "uname"],
                "tcode": ["TCODE", "Report/Tx.", "REPORT/TX.", "transaction", "transaccion"],
                "period": ["Periodo", "PERIODO", "period"],
                "desc": ["Descripcion", "Descrip.", "Task Type Desc", "TASK_DESC"],
                "task_type": ["Task Type", "TaskType", "TASK_TYPE"],
                "steps": ["Nº Pasos", "No Pasos", "Steps", "STEPS"],
            },
        },
        "rules": {
            "blacklist_tcodes": ["SU01", "PFCG", "SE38", "SA38"],
            "exception_tcodes": ["SE16", "SE16N"],
            "hard_blacklist_patterns": [
                "^SU01$",
                "^SU10$",
                "^PFCG$",
                "^SE38$",
                "^SA38$",
                "^SCC.*$",
                "^SM.*$",
                "^DB.*$",
            ],
            "hard_allowlist_tcodes": ["SM35", "SM36", "SM37"],
            "table_blocked_tcodes": ["SE16N", "SE17", "SM30", "SM31"],
            "se16_isolation_tcodes": ["SE16"],
            "task_weights": {"DIALOG": 1.0, "BATCH": 0.5, "RFC": 0.5, "UPDATE": 0.5},
            "org_fields_standard": ["BUKRS", "WERKS", "EKORG", "VKORG", "GSBER", "PRCTR"],
            "org_level_order": ["BUKRS", "WERKS", "EKORG"],
            "module_overrides": {},
            "tcode_equivalences": {},
            "module_prefix_map": {
                "FI": ["F", "FB", "FBL", "FS", "FK", "FD", "GJ", "KSB", "KAH", "KE"],
                "MM": ["ME", "MM", "ML", "MB", "MR", "MMP", "MIR", "MK"],
                "SD": ["VA", "VF", "VL", "VK", "VD"],
                "PM": ["IW", "IP", "IL", "IM"],
                "HR": ["PA", "PT", "PY", "PC"],
                "BASIS": ["SU", "SM", "SE", "SCC", "DB", "RS", "RZ", "SP", "ST"],
            },
            "default_module": "OTHER",
            "fue_tier_default": "CORE",
        },
        "thresholds": {
            "entropy_threshold": 0.40,
            "noise_percentile": 0.05,
            "ubiquitous_threshold": 0.80,
            "markov_prob": 0.95,
            "markov_min_support": 20,
            "link_confidence": 0.90,
            "min_support": 0.05,
            "min_transactions_per_role": 2,
            "nsga_population": 96,
            "nsga_generations": 80,
            "nsga_max_candidates": 1200,
            "nsga_min_coverage_ratio": 0.98,
            "nsga_max_gap_roles": 600,
        },
        "weights": {
            "alpha_noise": 1.2,
            "beta_sod": 2.0,
            "gamma_fue": 1.0,
            "delta_markov_break": 3.0,
            "eta_complexity": 0.05,
            "fallback_confidence_scale": 0.30,
        },
        "nomenclature": {
            "company_code": "REP",
            "system_code": "XP8",
        },
        "flags": {
            "enable_process_mining": True,
            "enforce_atomic_modules": True,
            "include_seasonal_in_mining": True,
            "include_ubiquitous_in_mining": True,
        },
        "runtime": {
            "algorithms": {
                "process_miner": "heuristic",
                "embedding": "sppmi_svd",
                "community": "bigclam",
                "tensor": "cp",
                "optimizer": "moead",
                "org_inference": "harmonic_label_propagation",
                "lattice": "iceberg",
                "sod_validator": "boolean_tensor",
                "business_grouping": "bmf_cp",
            },
            "native_extensions": {
                "mode": "preferred",
            },
            "thresholds": {
                "embedding_dim": 128,
                "embedding_window": 10,
                "embedding_shift_k": 1.0,
                "cp_rank": 32,
                "org_inference_k_neighbors": 12,
                "org_inference_min_similarity": 0.05,
                "org_inference_confidence_threshold": 0.85,
                "org_inference_relaxed_confidence_threshold": 0.72,
                "org_inference_margin_threshold": 0.03,
                "iceberg_min_support_abs": 2,
                "iceberg_min_support_ratio": 0.01,
                "iceberg_exception_support_abs": 1,
                "iceberg_exception_min_confidence": 0.8,
                "iceberg_safe_over_ratio_cap": 0.10,
                "moead_population": 120,
                "moead_generations": 120,
                "moead_neighbors": 15,
                "moead_complexity_weight": 0.35,
                "moead_max_gap_roles": 800,
                "moead_post_coverage_target": 0.97,
                "bigclam_communities": 6,
                "bmf_min_rank": 2,
                "bmf_max_rank": 48,
                "bmf_target_min_rank": 5,
                "bmf_target_max_rank": 15,
                "bmf_role_support_ratio": 0.45,
                "bmf_user_coverage_ratio": 0.45,
                "bmf_min_component_users": 2,
                "bmf_min_component_roles": 2,
                "bmf_mdl_lambda_rank": 0.20,
                "bmf_mdl_lambda_usage": 0.05,
                "bmf_mdl_lambda_size": 0.10,
                "bmf_target_reconstruction_coverage": 0.55,
                "bmf_seed_bank_multiplier": 4,
                "tensor_business_min_rank": 2,
                "tensor_business_max_rank": 20,
                "tensor_business_user_threshold": 0.45,
                "tensor_business_master_threshold": 0.45,
                "tensor_business_org_threshold": 0.45,
                "tensor_business_min_users": 2,
                "tensor_business_min_masters": 1,
                "tensor_business_min_orgs": 1,
                "tensor_business_component_support_ratio": 0.50,
                "tensor_business_min_component_support_users": 2,
                "tensor_business_pt_min_gain": 2,
                "tensor_business_user_mass": 0.80,
                "tensor_business_master_mass": 0.85,
                "tensor_business_org_mass": 0.85,
                "tensor_business_elbow_delta": 0.02,
                "tensor_business_target_explained_mass": 0.85,
                "tensor_business_module_split_min_share": 0.25,
                "tensor_business_module_residual_max_share": 0.20,
                "tensor_business_internal_exception_max_count": 3,
                "tensor_business_internal_exception_max_ratio": 0.20,
                "pt_cover_min_roles_per_composite": 2,
            },
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve_config_target(config_path: str | None = None) -> Path:
    explicit_path = config_path or os.getenv("SAP_CLIENT_CONFIG", "").strip()
    if explicit_path:
        target = Path(explicit_path)
        if target.exists():
            return target
    return SUPPORTED_CLIENT_CONFIG


def load_client_config(config_path: str | None = None) -> Dict[str, Any]:
    default_cfg = _default_client_config()
    target = _resolve_config_target(config_path)
    if not target.exists() or yaml is None:
        return default_cfg
    with target.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    return _deep_merge(default_cfg, loaded)


def resolve_client_file_paths(cfg: Dict[str, Any], data_dir: str = DATA_DIR) -> Dict[str, Any]:
    resolved = dict(cfg)
    files = dict(resolved.get("files", {}))
    absolute_files: Dict[str, Any] = {}
    for key, raw in files.items():
        if isinstance(raw, list):
            absolute_files[key] = [
                str((Path(data_dir) / str(item)).resolve()) if item and not Path(str(item)).is_absolute() else str(item)
                for item in raw
            ]
        elif isinstance(raw, str) and raw:
            absolute_files[key] = str((Path(data_dir) / raw).resolve()) if not Path(raw).is_absolute() else raw
        else:
            absolute_files[key] = raw
    resolved["files"] = absolute_files
    return resolved


def deterministic_run_id(client_config: Dict[str, Any] | None = None) -> str:
    cfg = client_config or load_client_config()
    trt_name = cfg.get("files", {}).get("trt", "TRT_UNKNOWN.csv")
    seed = cfg.get("seed", 42)
    key = json.dumps({"trt": trt_name, "seed": seed, "client": cfg.get("client_name", "unknown")}, sort_keys=True)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


FILES = _default_client_config()["files"]
