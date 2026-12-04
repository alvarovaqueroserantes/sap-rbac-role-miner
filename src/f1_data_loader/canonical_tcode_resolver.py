from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import pandas as pd


def _norm(value: Any) -> str:
    text = str(value or "").strip().upper()
    return "" if text in {"", "NAN", "NONE", "NULL"} else text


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


class CanonicalTCodeResolver:
    """
    Resuelve aliases de t-code a un token canónico usando configuración explícita y,
    opcionalmente, sugerencias diagnósticas desde TSTC/TADIR.
    """

    def __init__(self, read_csv):
        self._read_csv = read_csv

    def _load_csv_aliases(self, filename: str | None) -> Dict[str, str]:
        if not filename:
            return {}
        df = self._read_csv(filename)
        if df.empty:
            return {}
        alias_col = _find_col(df, ["alias", "raw_tcode", "source_tcode", "origen", "transaccion origen"])
        canonical_col = _find_col(df, ["canonical", "canonical_tcode", "target_tcode", "canonico", "transaccion canonica"])
        if alias_col is None or canonical_col is None:
            return {}
        out: Dict[str, str] = {}
        for row in df.itertuples(index=False):
            alias = _norm(getattr(row, alias_col))
            canonical = _norm(getattr(row, canonical_col))
            if alias and canonical:
                out[alias] = canonical
        return out

    def _load_config_aliases(self, rules: Mapping[str, Any]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for alias, canonical in (rules.get("tcode_equivalences", {}) or {}).items():
            alias_norm = _norm(alias)
            canonical_norm = _norm(canonical)
            if alias_norm and canonical_norm:
                out[alias_norm] = canonical_norm
        return out

    def _load_tstc_program_map(self, filename: str | None) -> Dict[str, str]:
        if not filename:
            return {}
        df = self._read_csv(filename)
        if df.empty:
            return {}
        tcode_col = _find_col(df, ["TCODE", "tcode", "transaction"])
        program_col = _find_col(df, ["PGMNA", "program", "programa"])
        if tcode_col is None or program_col is None:
            return {}
        out: Dict[str, str] = {}
        for row in df.itertuples(index=False):
            tx = _norm(getattr(row, tcode_col))
            program = _norm(getattr(row, program_col))
            if tx and program:
                out[tx] = program
        return out

    def _build_program_suggestions(self, tx_codes: Iterable[str], tstc_file: str | None) -> Dict[str, List[str]]:
        program_map = self._load_tstc_program_map(tstc_file)
        grouped: Dict[str, List[str]] = defaultdict(list)
        for tx in sorted({_norm(tx) for tx in tx_codes if _norm(tx)}):
            program = program_map.get(tx)
            if program:
                grouped[program].append(tx)
        suggestions: Dict[str, List[str]] = {}
        for txs in grouped.values():
            uniq = sorted(set(txs))
            if len(uniq) >= 2:
                canonical = uniq[0]
                suggestions[canonical] = uniq
        return suggestions

    def resolve(
        self,
        tx_codes: Iterable[str],
        client_config: Mapping[str, Any],
    ) -> tuple[Dict[str, str], Dict[str, Any]]:
        tx_codes = sorted({_norm(tx) for tx in tx_codes if _norm(tx)})
        files = (client_config or {}).get("files", {})
        rules = (client_config or {}).get("rules", {})

        alias_map = self._load_config_aliases(rules)
        csv_alias_map = self._load_csv_aliases(files.get("tcode_equivalences"))
        alias_map.update(csv_alias_map)

        resolved: Dict[str, str] = {}
        distinct_collapsed = 0
        canonical_sources: Dict[str, List[str]] = defaultdict(list)
        for tx in tx_codes:
            canonical = _norm(alias_map.get(tx, tx)) or tx
            resolved[tx] = canonical
            canonical_sources[canonical].append(tx)
        for canonical, aliases in canonical_sources.items():
            uniq = sorted(set(aliases))
            if len(uniq) > 1:
                distinct_collapsed += len(uniq) - 1

        suggestions = self._build_program_suggestions(tx_codes, files.get("tstc"))
        report = {
            "algorithm": "config_csv_canonicalization",
            "aliases_defined": int(len(alias_map)),
            "canonical_tcodes": int(len({resolved[tx] for tx in resolved})),
            "raw_tcodes": int(len(resolved)),
            "distinct_aliases_collapsed": int(distinct_collapsed),
            "canonical_groups": {
                canonical: sorted(set(aliases))
                for canonical, aliases in sorted(canonical_sources.items())
                if len(set(aliases)) > 1
            },
            "diagnostic_program_suggestions": suggestions,
        }
        return resolved, report
