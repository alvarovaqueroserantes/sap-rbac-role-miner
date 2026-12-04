from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from src.config import DATA_DIR


@dataclass(frozen=True)
class SAPExportContext:
    mandant: str
    export_user: str
    valid_from: str
    valid_to: str
    stamp_date: str
    stamp_time_ampm: str
    stamp_time_24h: str
    short_timestamp: str


class SAPCSVExportFormatter:
    AGR1251_HEADER = [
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
    ]
    AGRDEFINE_HEADER = [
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
    ]
    AGR1252_HEADER = [
        "Mdte.",
        "Rol",
        "ID",
        "Nivel org.",
        "Valor de la autorización",
        "Valor de la autorización",
    ]
    AGRUSERS_HEADER = [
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
    ]
    AGRAGRS_HEADER = ["Mdte.", "Rol compuesto", "Rol", "Activa"]
    NONTRAN_HEADER = ["User", "Raw Identifier", "Periodo", "Task Type", "Descripcion", "Steps", "Reason"]
    BUSINESS_ROLES_HEADER = ["BUSINESS_ROLE", "COMPONENT_TYPE", "COMPONENT_ID", "SOURCE", "WEIGHT", "IS_EXCEPTION"]

    def __init__(self, data_dir: str = DATA_DIR, export_user: str = "SAP_ROLE_MINER") -> None:
        self.data_dir = Path(data_dir)
        self.export_user = export_user

    def _sample_path(self, pattern: str) -> Path | None:
        matches = sorted(self.data_dir.glob(pattern))
        return matches[0] if matches else None

    @staticmethod
    def _format_short_date(value: datetime) -> str:
        return f"{value.month}/{value.day}/{str(value.year)[-2:]}"

    @staticmethod
    def _format_ampm_time(value: datetime) -> str:
        return value.strftime("%I:%M:%S %p").lstrip("0")

    def _infer_mandant(self) -> str:
        for pattern, separator in [("AGR_1252*.csv", ";"), ("AGR_USERS*.csv", ";"), ("AGR_1251*.csv", ","), ("AGR_DEFINE*.csv", ",")]:
            sample = self._sample_path(pattern)
            if sample is None:
                continue
            try:
                row = pd.read_csv(sample, sep=separator, nrows=1, dtype=str)
            except Exception:
                continue
            if not row.empty and row.columns.size > 0:
                value = str(row.iloc[0, 0]).strip()
                if value and value.lower() != "nan":
                    return value
        return "500"

    def _context(self) -> SAPExportContext:
        now = datetime.now()
        valid_from = self._format_short_date(now)
        return SAPExportContext(
            mandant=self._infer_mandant(),
            export_user=self.export_user,
            valid_from=valid_from,
            valid_to="31/12/99",
            stamp_date=valid_from,
            stamp_time_ampm=self._format_ampm_time(now),
            stamp_time_24h=now.strftime("%H:%M:%S"),
            short_timestamp="0/1/00 0:00",
        )

    @staticmethod
    def _auth_name(role_id: str, obj: str) -> str:
        digest = hashlib.sha256(f"{role_id}:{obj}".encode("utf-8")).hexdigest().upper()[:12]
        return f"ZR{digest}"

    @staticmethod
    def _role_description(role_id: str, parent_role: str) -> str:
        if parent_role and parent_role != role_id:
            return f"Derived from {parent_role}"
        return f"Generated role {role_id}"

    @staticmethod
    def _write_rows(path: str, header: List[str], rows: Iterable[List[str]], delimiter: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL)
            writer.writerow(header)
            writer.writerows(rows)

    def write_agr_1251_base(self, df_1251_base: pd.DataFrame, path: str) -> None:
        ctx = self._context()
        rows: List[List[str]] = []
        for role_id, group in df_1251_base.fillna("").groupby("AGR_NAME", sort=True):
            for idx, row in enumerate(group.itertuples(index=False), start=1):
                obj = str(getattr(row, "OBJECT", "")).strip()
                field = str(getattr(row, "FIELD", "")).strip()
                low = str(getattr(row, "LOW", "")).strip()
                high = str(getattr(row, "HIGH", "")).strip()
                rows.append(
                    [
                        ctx.mandant,
                        str(role_id),
                        str(idx),
                        obj,
                        self._auth_name(str(role_id), obj),
                        "",
                        field,
                        low,
                        high,
                        "M",
                        "",
                        "",
                        "O",
                        str(idx),
                    ]
                )
        self._write_rows(path, self.AGR1251_HEADER, rows, delimiter=",")

    def write_agr_define(self, df_define: pd.DataFrame, path: str) -> None:
        ctx = self._context()
        rows: List[List[str]] = []
        for row in df_define.fillna("").itertuples(index=False):
            role_id = str(getattr(row, "AGR_NAME", "")).strip()
            parent_role = str(getattr(row, "PARENT_AGR", "")).strip()
            rows.append(
                [
                    ctx.mandant,
                    role_id,
                    parent_role,
                    ctx.export_user,
                    ctx.stamp_date,
                    ctx.stamp_time_ampm,
                    ctx.short_timestamp,
                    ctx.export_user,
                    ctx.stamp_date,
                    ctx.stamp_time_ampm,
                    ctx.short_timestamp,
                    "",
                    self._role_description(role_id, parent_role),
                ]
            )
        self._write_rows(path, self.AGRDEFINE_HEADER, rows, delimiter=",")

    def write_agr_1252(self, df_1252: pd.DataFrame, path: str) -> None:
        ctx = self._context()
        rows: List[List[str]] = []
        for role_id, group in df_1252.fillna("").groupby("AGR_NAME", sort=True):
            for idx, row in enumerate(group.itertuples(index=False), start=1):
                org_level = str(getattr(row, "ORG_LEVEL", "")).strip().upper()
                if org_level and not org_level.startswith("$"):
                    org_level = f"${org_level}"
                rows.append(
                    [
                        ctx.mandant,
                        str(role_id),
                        str(idx),
                        org_level,
                        str(getattr(row, "LOW", "")).strip(),
                        "",
                    ]
                )
        self._write_rows(path, self.AGR1252_HEADER, rows, delimiter=";")

    def write_agr_users(self, df_users: pd.DataFrame, path: str) -> None:
        ctx = self._context()
        rows: List[List[str]] = []
        for row in df_users.fillna("").itertuples(index=False):
            source = str(getattr(row, "SOURCE", "")).strip()
            is_composite = "X" if source in {"composite_first", "business_role_first", "business_role_exception"} else ""
            rows.append(
                [
                    ctx.mandant,
                    str(getattr(row, "AGR_NAME", "")).strip(),
                    str(getattr(row, "UNAME", "")).strip(),
                    ctx.valid_from,
                    ctx.valid_to,
                    "",
                    ctx.stamp_date,
                    ctx.stamp_time_24h,
                    ctx.short_timestamp,
                    "",
                    is_composite,
                ]
            )
        self._write_rows(path, self.AGRUSERS_HEADER, rows, delimiter=";")

    def write_agr_agrs(self, df_agrs: pd.DataFrame, path: str) -> None:
        ctx = self._context()
        rows: List[List[str]] = []
        for row in df_agrs.fillna("").itertuples(index=False):
            rows.append(
                [
                    ctx.mandant,
                    str(getattr(row, "AGR_NAME", "")).strip(),
                    str(getattr(row, "CHILD_AGR", "")).strip(),
                    "",
                ]
            )
        self._write_rows(path, self.AGRAGRS_HEADER, rows, delimiter=";")

    def write_non_tran_executions(self, rows_payload: Iterable[dict], path: str) -> None:
        rows: List[List[str]] = []
        for item in rows_payload:
            rows.append(
                [
                    str(item.get("user", "")).strip(),
                    str(item.get("raw_identifier", "")).strip(),
                    str(item.get("periodo", "")).strip(),
                    str(item.get("task_type", "")).strip(),
                    str(item.get("descripcion", "")).strip(),
                    str(item.get("steps", "")).strip(),
                    str(item.get("reason", "")).strip(),
                ]
            )
        self._write_rows(path, self.NONTRAN_HEADER, rows, delimiter=";")

    def write_business_roles(self, df_business_roles: pd.DataFrame, path: str) -> None:
        rows: List[List[str]] = []
        for row in df_business_roles.fillna("").itertuples(index=False):
            rows.append(
                [
                    str(getattr(row, "BUSINESS_ROLE", "")).strip(),
                    str(getattr(row, "COMPONENT_TYPE", "")).strip(),
                    str(getattr(row, "COMPONENT_ID", "")).strip(),
                    str(getattr(row, "SOURCE", "")).strip(),
                    str(getattr(row, "WEIGHT", "")).strip(),
                    str(getattr(row, "IS_EXCEPTION", "")).strip(),
                ]
            )
        self._write_rows(path, self.BUSINESS_ROLES_HEADER, rows, delimiter=";")
