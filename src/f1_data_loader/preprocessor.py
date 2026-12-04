from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from src.config import DATA_DIR, load_client_config
from src.f1_data_loader.canonical_tcode_resolver import CanonicalTCodeResolver
from src.f1_data_loader.grc_catalog import GRCCatalogCompiler

try:
    from utils.performance import measure_performance
except Exception:  # pragma: no cover
    def measure_performance():
        def _decorator(func):
            return func

        return _decorator


class SAPDataPreprocessor:
    """
    V3.0 - Ingesta agnóstica por cliente, normalización robusta y enriquecimiento organizativo.
    """

    def __init__(self, data_dir: str = DATA_DIR, client_config_path: str | None = None):
        self.data_dir = str(data_dir)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.client_config = load_client_config(client_config_path)
        self.files = self.client_config.get("files", {})
        self.column_rules = self.client_config.get("columns", {})
        self._normative_filter_report: Dict[str, Any] = {}
        self._se16_bucket: Dict[str, List[str]] = {}
        self._valid_tcodes: set[str] = set()
        self._non_tcode_executions: List[Dict[str, Any]] = []
        self._tcode_alias_map: Dict[str, str] = {}
        self._tcode_canonicalization_report: Dict[str, Any] = {}

    def _resolve_path(self, filename: str) -> Path:
        return Path(self.data_dir) / str(filename)

    def _read_csv_auto(self, filename: str, dtype: Dict[str, str] | None = None) -> pd.DataFrame:
        path = self._resolve_path(filename)
        if not path.exists():
            level = logging.INFO if str(filename).strip().lower() in {"tcode_equivalences.csv", "tstc.csv"} else logging.WARNING
            self.logger.log(level, "Archivo no encontrado: %s", filename)
            return pd.DataFrame()

        separators = [";", ",", "\t", "|"]
        encodings = ["utf-8-sig", "utf-8", "latin1"]
        best = pd.DataFrame()

        for enc in encodings:
            for sep in separators:
                try:
                    df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False, dtype=dtype)
                except Exception:
                    continue
                if len(df.columns) > len(best.columns):
                    best = df
                if len(df.columns) > 2:
                    return df
        return best

    @staticmethod
    def _find_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
        normalized = {str(c).strip().lower(): c for c in df.columns}
        for cand in candidates:
            if cand.strip().lower() in normalized:
                return normalized[cand.strip().lower()]
        for c in df.columns:
            lc = str(c).strip().lower()
            if any(cand.strip().lower() in lc for cand in candidates):
                return c
        return None

    def _normalize_trt(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        out = df.copy()
        trt_cols = self.column_rules.get("trt", {})
        mappings = {
            "User": trt_cols.get("user", ["User", "USNAM", "ERNAM"]),
            "TCODE": trt_cols.get("tcode", ["TCODE", "Report/Tx."]),
            "Periodo": trt_cols.get("period", ["Periodo"]),
            "Descripcion": trt_cols.get("desc", ["Descripcion", "Descrip."]),
            "TaskType": trt_cols.get("task_type", ["Task Type"]),
            "Steps": trt_cols.get("steps", ["Nº Pasos", "Steps"]),
        }
        for target, candidates in mappings.items():
            source = self._find_col(out, candidates)
            if source is not None and source != target:
                out[target] = out[source]

        if "TaskType" not in out.columns:
            out["TaskType"] = ""
        if "Descripcion" not in out.columns:
            out["Descripcion"] = ""
        if "Steps" not in out.columns:
            out["Steps"] = 1.0

        out["User"] = out.get("User", pd.Series(dtype=str)).astype(str).str.strip()
        out["TCODE"] = out.get("TCODE", pd.Series(dtype=str)).astype(str).str.strip().str.upper()
        out["Periodo"] = pd.to_numeric(out.get("Periodo", pd.Series(dtype=int)), errors="coerce").fillna(0).astype(int)
        out["Descripcion"] = out.get("Descripcion", pd.Series(dtype=str)).astype(str).str.strip().str.upper()
        out["TaskType"] = out.get("TaskType", pd.Series(dtype=str)).astype(str).str.strip().str.upper()
        out["Steps"] = pd.to_numeric(out.get("Steps", pd.Series(dtype=float)), errors="coerce").fillna(1.0).clip(lower=1.0)
        out = out[out["User"] != ""]
        out = out[(out["TCODE"] != "") & (out["TCODE"].str.lower() != "nan")]
        out = out.reset_index(drop=True)
        out["_row_idx"] = out.index.astype(int)
        return out

    def _extract_valid_users(self) -> List[str]:
        user_file = self.files.get("users", "Usuarios y Roles Noruega.csv")
        df = self._read_csv_auto(user_file)
        if df.empty:
            raise ValueError("No se pudo cargar el censo de usuarios.")

        candidates = self.column_rules.get("users", {}).get("user", ["Usuarios", "User", "USER", "uname"])
        user_col = self._find_col(df, candidates)
        if user_col is None:
            user_col = df.columns[0]

        users = (
            df[user_col]
            .dropna()
            .astype(str)
            .str.strip()
            .replace("", np.nan)
            .dropna()
            .unique()
            .tolist()
        )
        users = sorted(users)
        self.logger.info("[F1] Censo cargado: %d usuarios válidos", len(users))
        return users

    def _process_transaction_log(self, valid_users: Iterable[str]) -> pd.DataFrame:
        trt_file = self.files.get("trt")
        if not trt_file:
            raise ValueError("No hay archivo TRT configurado en client config.")
        df_raw = self._read_csv_auto(trt_file)
        df = self._normalize_trt(df_raw)
        if df.empty:
            return df
        valid = set(valid_users)
        df = df[df["User"].isin(valid)].reset_index(drop=True)
        df = self._apply_normative_filter(df)
        df = self._apply_tadir_gate(df)
        df = self._apply_tcode_canonicalization(df)
        self.logger.info("[F1] TRT procesado: %d registros tras filtro por censo", len(df))
        return df

    def _load_valid_tcodes_from_tadir(self) -> set[str]:
        filename = self.files.get("tadir")
        df = self._read_csv_auto(filename) if filename else pd.DataFrame()
        if df.empty:
            self.logger.warning("[F1] TADIR no disponible: se aceptan todos los identificadores TRT como t-codes.")
            self._valid_tcodes = set()
            return set()
        df.columns = [str(c).strip().upper() for c in df.columns]
        required = {"PGMID", "OBJECT", "OBJ_NAME"}
        if not required.issubset(df.columns):
            self.logger.warning("[F1] TADIR sin columnas requeridas: %s", sorted(required))
            self._valid_tcodes = set()
            return set()
        filtered = df[
            (df["PGMID"].astype(str).str.strip().str.upper() == "R3TR")
            & (df["OBJECT"].astype(str).str.strip().str.upper() == "TRAN")
        ].copy()
        valid_tcodes = {
            str(value).strip().upper()
            for value in filtered["OBJ_NAME"].astype(str).tolist()
            if str(value).strip() and str(value).strip().lower() != "nan"
        }
        self._valid_tcodes = valid_tcodes
        self.logger.info("[F1] TADIR gate cargado: valid_trans=%d", len(valid_tcodes))
        return valid_tcodes

    def _apply_tadir_gate(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self._non_tcode_executions = []
            return df
        valid_tcodes = self._load_valid_tcodes_from_tadir()
        if not valid_tcodes:
            self._non_tcode_executions = []
            return df
        tcode_mask = df["TCODE"].astype(str).str.upper().isin(valid_tcodes)
        non_tcode_df = df.loc[~tcode_mask].copy()
        self._non_tcode_executions = []
        for row in non_tcode_df.to_dict(orient="records"):
            self._non_tcode_executions.append(
                {
                    "user": str(row.get("User", "")),
                    "raw_identifier": str(row.get("TCODE", "")).upper(),
                    "periodo": int(pd.to_numeric(row.get("Periodo", 0), errors="coerce") or 0),
                    "task_type": str(row.get("TaskType", "")),
                    "descripcion": str(row.get("Descripcion", "")),
                    "steps": float(pd.to_numeric(row.get("Steps", 0.0), errors="coerce") or 0.0),
                    "row_idx": int(pd.to_numeric(row.get("_row_idx", 0), errors="coerce") or 0),
                    "reason": "not_r3tr_tran",
                }
            )
        if self._non_tcode_executions:
            self.logger.info("[F1] TADIR gate: non_tcode_rows=%d", len(self._non_tcode_executions))
        return df.loc[tcode_mask].reset_index(drop=True)

    def _apply_tcode_canonicalization(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self._tcode_alias_map = {}
            self._tcode_canonicalization_report = {
                "algorithm": "config_csv_canonicalization",
                "aliases_defined": 0,
                "canonical_tcodes": 0,
                "raw_tcodes": 0,
                "distinct_aliases_collapsed": 0,
                "canonical_groups": {},
                "diagnostic_program_suggestions": {},
            }
            return df
        resolver = CanonicalTCodeResolver(read_csv=self._read_csv_auto)
        alias_map, report = resolver.resolve(df["TCODE"].astype(str).tolist(), self.client_config)
        out = df.copy()
        out["RAW_TCODE"] = out["TCODE"].astype(str).str.strip().str.upper()
        out["TCODE"] = out["RAW_TCODE"].map(lambda tx: str(alias_map.get(str(tx).upper(), str(tx).upper())))
        out = out.reset_index(drop=True)
        out["_row_idx"] = out.index.astype(int)
        self._tcode_alias_map = alias_map
        self._tcode_canonicalization_report = report
        if int(report.get("distinct_aliases_collapsed", 0)) > 0:
            self.logger.info(
                "[F1] Canonicalización tcode: raw=%d canonical=%d collapsed=%d",
                int(report.get("raw_tcodes", 0)),
                int(report.get("canonical_tcodes", 0)),
                int(report.get("distinct_aliases_collapsed", 0)),
            )
        return out

    def _apply_normative_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self._normative_filter_report = {
                "input_rows": 0,
                "output_rows": 0,
                "purged_rows": 0,
                "purged_ratio": 0.0,
                "hard_blocked_rows": 0,
                "table_blocked_rows": 0,
                "allowlist_bypass_rows": 0,
                "se16_isolated_rows": 0,
                "active_patterns": [],
                "hard_blocked_tcodes": {},
                "table_blocked_tcodes": {},
                "se16_isolated_tcodes": [],
            }
            self._se16_bucket = {}
            return df

        rules = self.client_config.get("rules", {})
        patterns_raw = [str(x).strip() for x in rules.get("hard_blacklist_patterns", []) if str(x).strip()]
        patterns = []
        for pat in patterns_raw:
            try:
                patterns.append(re.compile(pat, flags=re.IGNORECASE))
            except re.error:
                self.logger.warning("[F1] Patrón regex inválido ignorado: %s", pat)

        allowlist = {str(x).strip().upper() for x in rules.get("hard_allowlist_tcodes", [])}
        table_blocked = {str(x).strip().upper() for x in rules.get("table_blocked_tcodes", [])}
        se16_isolation = {str(x).strip().upper() for x in rules.get("se16_isolation_tcodes", ["SE16"])}

        baseline_rows = int(len(df))
        rows = df.copy()
        rows["TCODE"] = rows["TCODE"].astype(str).str.upper().str.strip()

        is_allowlist = rows["TCODE"].isin(allowlist)
        is_table_blocked = rows["TCODE"].isin(table_blocked)
        is_se16 = rows["TCODE"].isin(se16_isolation)
        is_hard_regex = rows["TCODE"].apply(lambda x: any(p.search(str(x)) for p in patterns) if patterns else False)
        is_hard_blocked = (~is_allowlist) & (~is_table_blocked) & is_hard_regex
        is_total_blocked = is_hard_blocked | is_table_blocked

        # SE16 se deriva a bucket técnico, no entra en minería funcional estándar.
        se16_rows = rows[is_se16].copy()
        se16_bucket: Dict[str, List[str]] = defaultdict(list)
        for row in se16_rows.itertuples(index=False):
            user = str(getattr(row, "User"))
            tcode = str(getattr(row, "TCODE")).upper().strip()
            se16_bucket[user].append(tcode)
        self._se16_bucket = {u: sorted(set(v)) for u, v in se16_bucket.items()}

        keep_mask = (~is_total_blocked) & (~is_se16)
        filtered = rows[keep_mask].copy().reset_index(drop=True)
        filtered["_row_idx"] = filtered.index.astype(int)

        hard_counts = rows.loc[is_hard_blocked, "TCODE"].value_counts().to_dict()
        table_counts = rows.loc[is_table_blocked, "TCODE"].value_counts().to_dict()
        se16_counts = rows.loc[is_se16, "TCODE"].value_counts().to_dict()
        purged_rows = baseline_rows - int(len(filtered))

        self._normative_filter_report = {
            "input_rows": baseline_rows,
            "output_rows": int(len(filtered)),
            "purged_rows": int(purged_rows),
            "purged_ratio": float(purged_rows / baseline_rows) if baseline_rows else 0.0,
            "hard_blocked_rows": int(is_hard_blocked.sum()),
            "table_blocked_rows": int(is_table_blocked.sum()),
            "allowlist_bypass_rows": int(is_allowlist.sum()),
            "se16_isolated_rows": int(is_se16.sum()),
            "active_patterns": [p.pattern for p in patterns],
            "hard_blocked_tcodes": {str(k): int(v) for k, v in hard_counts.items()},
            "table_blocked_tcodes": {str(k): int(v) for k, v in table_counts.items()},
            "se16_isolated_tcodes": sorted(se16_counts.keys()),
            "se16_bucket_users": int(len(self._se16_bucket)),
        }

        self.logger.info(
            "[F1] Hard-compliance: input=%d output=%d purged=%d (%.2f%%) se16_iso=%d",
            baseline_rows,
            len(filtered),
            purged_rows,
            100.0 * self._normative_filter_report["purged_ratio"],
            self._normative_filter_report["se16_isolated_rows"],
        )
        return filtered

    def _concat_csv(self, files: Sequence[str]) -> pd.DataFrame:
        frames = [self._read_csv_auto(f) for f in files]
        valid_frames = [df for df in frames if not df.empty]
        if not valid_frames:
            return pd.DataFrame()
        return pd.concat(valid_frames, ignore_index=True)

    def _build_su24_dictionary(self) -> Dict[str, Dict[str, List[Dict[str, str]]]]:
        usobx_files = self.files.get("usobx", [])
        usobt_files = self.files.get("usobt", [])
        df_x = self._concat_csv(usobx_files)
        df_t = self._concat_csv(usobt_files)
        if df_x.empty or df_t.empty:
            self.logger.warning("[F1] SU24 incompleto: diccionario vacío.")
            return {}

        df_x.columns = [str(c).strip().upper() for c in df_x.columns]
        df_t.columns = [str(c).strip().upper() for c in df_t.columns]
        required_x = {"NAME", "TYPE", "OBJECT", "OKFLAG"}
        required_t = {"NAME", "TYPE", "OBJECT", "FIELD", "LOW", "HIGH"}
        if not required_x.issubset(set(df_x.columns)) or not required_t.issubset(set(df_t.columns)):
            self.logger.warning("[F1] SU24 no tiene columnas requeridas.")
            return {}

        df_x = df_x[df_x["OKFLAG"].astype(str).str.upper() == "X"][["NAME", "TYPE", "OBJECT"]].drop_duplicates()
        df = pd.merge(df_x, df_t[list(required_t)], on=["NAME", "TYPE", "OBJECT"], how="inner")
        df = df.fillna("")
        su24: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
        for row in df.itertuples(index=False):
            tcode = str(row.NAME).strip().upper()
            obj = str(row.OBJECT).strip().upper()
            field = str(row.FIELD).strip().upper()
            if not tcode or not obj or not field:
                continue
            su24.setdefault(tcode, {}).setdefault(obj, []).append(
                {"FIELD": field, "LOW": str(row.LOW).strip(), "HIGH": str(row.HIGH).strip()}
            )
        self.logger.info("[F1] SU24 construido para %d transacciones", len(su24))
        return su24

    def _extract_empirical_org_levels(self, valid_users: Sequence[str]) -> Dict[str, Dict[str, List[str]]]:
        self.logger.info("[F1] Extrayendo niveles organizativos empíricos...")
        org = defaultdict(lambda: defaultdict(set))
        valid = set(valid_users)

        def add_values(df: pd.DataFrame, user_col: str, field_col: str, target: str | None = None):
            if df.empty or user_col not in df.columns or field_col not in df.columns:
                return
            t_field = target or field_col
            subset = df[[user_col, field_col]].copy()
            subset[user_col] = subset[user_col].astype(str).str.strip()
            subset[field_col] = subset[field_col].astype(str).str.strip()
            subset = subset[subset[user_col].isin(valid)]
            subset = subset[subset[field_col] != ""]
            subset = subset[~subset[field_col].str.lower().isin({"nan", "none", "null"})]
            for row in subset.itertuples(index=False):
                org[str(getattr(row, user_col))][str(t_field).upper()].add(str(getattr(row, field_col)))

        df_bkpf = self._read_csv_auto(self.files.get("bkpf", "BKPF_FB01.csv"))
        if not df_bkpf.empty:
            add_values(df_bkpf, "USNAM", "BUKRS")

        df_bseg = self._read_csv_auto(self.files.get("bseg", "BSEG_FB01.csv"))
        if not df_bkpf.empty and not df_bseg.empty:
            keys = [k for k in ["BUKRS", "BELNR", "GJAHR"] if k in df_bkpf.columns and k in df_bseg.columns]
            if len(keys) == 3:
                df_fi = pd.merge(df_bkpf, df_bseg, on=keys, how="inner")
                add_values(df_fi, "USNAM", "GSBER")
                add_values(df_fi, "USNAM", "KOART")

        df_t003 = self._read_csv_auto(self.files.get("t003", "T003_BKPF_BRGRU.csv"))
        if not df_bkpf.empty and not df_t003.empty and "BLART" in df_bkpf.columns and "BLART" in df_t003.columns:
            df_join = pd.merge(df_bkpf[["USNAM", "BLART"]], df_t003[["BLART", "BRGRU"]], on="BLART", how="inner")
            add_values(df_join, "USNAM", "BRGRU")

        df_ekko = self._read_csv_auto(self.files.get("ekko", "EKKO.csv"))
        if not df_ekko.empty:
            add_values(df_ekko, "ERNAM", "EKORG")
            add_values(df_ekko, "ERNAM", "EKGRP")
            add_values(df_ekko, "ERNAM", "BUKRS")
            add_values(df_ekko, "ERNAM", "FRGGR")
            add_values(df_ekko, "ERNAM", "FRGZU", target="FRGCO")

        df_ekpo = self._read_csv_auto(self.files.get("ekpo", "EKPO.csv"))
        if not df_ekko.empty and not df_ekpo.empty and "EBELN" in df_ekko.columns and "EBELN" in df_ekpo.columns:
            df_mm = pd.merge(df_ekko[["ERNAM", "EBELN"]], df_ekpo[["EBELN", "WERKS"]], on="EBELN", how="inner")
            add_values(df_mm, "ERNAM", "WERKS")

        df_eban = self._read_csv_auto(self.files.get("eban", "EBAN.csv"))
        if not df_eban.empty:
            add_values(df_eban, "ERNAM", "WERKS")
            add_values(df_eban, "ERNAM", "EKGRP")
            add_values(df_eban, "ERNAM", "FRGGR")
            add_values(df_eban, "ERNAM", "FRGKZ", target="FRGCO")

        packed: Dict[str, Dict[str, List[str]]] = {}
        for user, vals in org.items():
            cleaned = {}
            for field, bucket in vals.items():
                non_null = sorted(v for v in bucket if v and str(v).lower() not in {"nan", "none", "null"})
                if non_null:
                    cleaned[field] = non_null
            if cleaned:
                packed[user] = cleaned
        self.logger.info("[F1] Empírico enriquecido para %d usuarios", len(packed))
        return packed

    def _sessionize_trt(self, df_trt: pd.DataFrame) -> pd.DataFrame:
        if df_trt.empty:
            return df_trt
        df = df_trt.sort_values(["User", "Periodo", "_row_idx"], kind="mergesort").copy()
        period_change = df.groupby("User", observed=True)["Periodo"].diff().fillna(0).astype(int).ne(0)
        df["session_id"] = period_change.groupby(df["User"]).cumsum().astype(int)
        return df

    def _data_quality_report(self, df_trt: pd.DataFrame, valid_users: Sequence[str]) -> Dict[str, Any]:
        return {
            "valid_users_count": int(len(valid_users)),
            "trt_rows": int(len(df_trt)),
            "trt_unique_users": int(df_trt["User"].nunique()) if not df_trt.empty else 0,
            "trt_unique_tcodes": int(df_trt["TCODE"].nunique()) if not df_trt.empty else 0,
            "missing_steps_ratio": float((df_trt["Steps"] <= 1.0).mean()) if not df_trt.empty else 0.0,
        }

    def _compile_grc_catalog(self) -> Dict[str, Any]:
        compiler = GRCCatalogCompiler(read_csv=self._read_csv_auto)
        files = self.files
        required = {
            "grc_function_action": files.get("grc_function_action"),
            "grc_risk_function": files.get("grc_risk_function"),
            "grc_functions": files.get("grc_functions"),
            "grc_risks": files.get("grc_risks"),
        }
        missing = [name for name, filename in required.items() if not str(filename or "").strip()]
        if missing:
            raise ValueError(f"Faltan archivos GRC requeridos en client config: {missing}")
        catalog = compiler.compile(required)
        return {
            "catalog": catalog,
            "stats": {
                "num_transactions": len(catalog.tx_codes),
                "num_functions": len(catalog.function_ids),
                "num_risks": len(catalog.risk_ids),
                "num_function_action_edges": int(catalog.tx_func_matrix.nnz),
                "num_risk_function_edges": int(catalog.risk_func_matrix.nnz),
            },
        }

    @measure_performance()
    def process_all(self) -> Dict[str, Any]:
        self.logger.info("[F1] Iniciando ingesta holística y normalización...")
        valid_users = self._extract_valid_users()
        df_trt = self._process_transaction_log(valid_users)
        sessionized = self._sessionize_trt(df_trt)
        su24_dict = self._build_su24_dictionary()
        empirical_org_data = self._extract_empirical_org_levels(valid_users)
        grc_catalog = self._compile_grc_catalog()
        quality = self._data_quality_report(df_trt, valid_users)
        compliance = dict(self._normative_filter_report)
        compliance["non_tcode_rows"] = int(len(self._non_tcode_executions))
        compliance["canonicalized_rows"] = int(
            ((df_trt["RAW_TCODE"].astype(str).str.upper() != df_trt["TCODE"].astype(str).str.upper()).sum())
            if ("RAW_TCODE" in df_trt.columns and not df_trt.empty)
            else 0
        )
        compliance["distinct_aliases_collapsed"] = int(self._tcode_canonicalization_report.get("distinct_aliases_collapsed", 0))
        self.logger.info("[F1] Preprocesamiento finalizado.")
        return {
            "valid_users": valid_users,
            "valid_tcodes": sorted(self._valid_tcodes),
            "df_trt": df_trt,
            "sessionized_trt": sessionized,
            "su24_dict": su24_dict,
            "empirical_org_data": empirical_org_data,
            "grc_catalog": grc_catalog,
            "client_config": self.client_config,
            "data_quality_report": quality,
            "normative_filter_report": compliance,
            "se16_bucket": self._se16_bucket,
            "non_tcode_executions": self._non_tcode_executions,
            "tcode_alias_map": self._tcode_alias_map,
            "tcode_canonicalization_report": self._tcode_canonicalization_report,
        }
