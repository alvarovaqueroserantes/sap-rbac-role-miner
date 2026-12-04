from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from utils.performance import measure_performance, set_runtime_context


class EmpiricalGraphBuilder:
    """
    Inyección organizativa determinista con propagación armónica.
    """

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _parse_role_user_payload(payload: Dict[str, Any]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        if "role_user_map" in payload and isinstance(payload.get("role_user_map"), dict):
            role_user_map = {str(k): sorted(set(map(str, v))) for k, v in payload.get("role_user_map", {}).items()}
            role_tcodes = {str(k): sorted(set(map(str, v))) for k, v in payload.get("role_tcodes", {}).items()}
            return role_user_map, role_tcodes
        role_user_map = {str(k): sorted(set(map(str, v))) for k, v in payload.items() if isinstance(v, list)}
        return role_user_map, {}

    @staticmethod
    def _load_hr_map(path: str | None) -> Dict[str, Dict[str, List[str]]]:
        if not path:
            return {}
        source = Path(path)
        if not source.exists():
            return {}
        try:
            df = pd.read_csv(source)
        except Exception:
            return {}
        if df.empty:
            return {}
        user_col = next((col for col in df.columns if "user" in str(col).lower() or "uname" in str(col).lower()), df.columns[0])
        out: Dict[str, Dict[str, List[str]]] = {}
        for _, row in df.iterrows():
            user = str(row.get(user_col, "")).strip()
            if not user:
                continue
            field_map: Dict[str, List[str]] = {}
            for col in df.columns:
                if col == user_col:
                    continue
                raw = str(row.get(col, "")).strip()
                if raw and raw.lower() not in {"nan", "none", "null"}:
                    field_map[str(col).upper()] = sorted({value.strip() for value in raw.split("|") if value.strip()})
            if field_map:
                out[user] = field_map
        return out

    @staticmethod
    def _prediction_payload(
        values: Sequence[str],
        source: str,
        confidence: float,
        provenance_rule: str,
        probabilities: Mapping[str, float] | None = None,
    ) -> Dict[str, Any]:
        ordered_values = sorted({str(value).strip() for value in values if str(value).strip()}) or ["$TBD_ORG_DATA$"]
        return {
            "values": ordered_values,
            "source": source,
            "confidence": round(float(confidence), 6),
            "provenance_rule": provenance_rule,
            "probabilities": {str(key): round(float(val), 6) for key, val in sorted((probabilities or {}).items())},
        }

    @staticmethod
    def _user_tx_matrix(role_user_map: Dict[str, List[str]], role_tcodes: Dict[str, List[str]]) -> Tuple[List[str], sparse.csr_matrix]:
        users = sorted({str(user) for members in role_user_map.values() for user in members})
        tx_codes = sorted({str(tx).upper() for txs in role_tcodes.values() for tx in txs})
        if not users or not tx_codes:
            return users, sparse.csr_matrix((len(users), len(tx_codes)), dtype=np.float32)
        user_index = {user: idx for idx, user in enumerate(users)}
        tx_index = {tx: idx for idx, tx in enumerate(tx_codes)}
        rows: List[int] = []
        cols: List[int] = []
        for role, members in role_user_map.items():
            tx_cols = [tx_index[str(tx).upper()] for tx in role_tcodes.get(role, []) if str(tx).upper() in tx_index]
            if not tx_cols:
                continue
            for user in members:
                user_idx = user_index.get(str(user))
                if user_idx is None:
                    continue
                rows.extend([user_idx] * len(tx_cols))
                cols.extend(tx_cols)
        if not rows:
            return users, sparse.csr_matrix((len(users), len(tx_codes)), dtype=np.float32)
        data = np.ones((len(rows),), dtype=np.float32)
        matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(users), len(tx_codes)), dtype=np.float32)
        matrix.sum_duplicates()
        matrix.data[:] = 1.0
        return users, matrix

    @staticmethod
    def _top_k_similarity(similarity: sparse.csr_matrix, k_neighbors: int, min_similarity: float) -> sparse.csr_matrix:
        if similarity.nnz == 0:
            return similarity.tocsr()
        matrix = similarity.tocsr().astype(np.float32)
        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []
        for row_idx in range(matrix.shape[0]):
            start, end = matrix.indptr[row_idx], matrix.indptr[row_idx + 1]
            row_cols = matrix.indices[start:end]
            row_data = matrix.data[start:end]
            if row_data.size == 0:
                continue
            mask = (row_cols != row_idx) & (row_data >= float(min_similarity))
            if not np.any(mask):
                continue
            filtered_cols = row_cols[mask]
            filtered_data = row_data[mask]
            order = np.argsort(filtered_data)[::-1][: max(1, int(k_neighbors))]
            for idx in order.tolist():
                rows.append(int(row_idx))
                cols.append(int(filtered_cols[idx]))
                data.append(float(filtered_data[idx]))
        reduced = sparse.csr_matrix((np.asarray(data, dtype=np.float32), (rows, cols)), shape=matrix.shape, dtype=np.float32)
        reduced = reduced.maximum(reduced.T).tocsr()
        reduced.setdiag(0.0)
        reduced.eliminate_zeros()
        return reduced

    @classmethod
    def _user_graph(cls, role_user_map: Dict[str, List[str]], role_tcodes: Dict[str, List[str]], k_neighbors: int, min_similarity: float) -> Tuple[List[str], sparse.csr_matrix]:
        users, user_tx = cls._user_tx_matrix(role_user_map, role_tcodes)
        if user_tx.shape[0] <= 1 or user_tx.nnz == 0:
            return users, sparse.csr_matrix((len(users), len(users)), dtype=np.float32)
        row_norms = np.sqrt(np.asarray(user_tx.power(2).sum(axis=1)).reshape(-1))
        inv_norms = np.where(row_norms > 0, 1.0 / row_norms, 0.0)
        normalized = sparse.diags(inv_norms, format="csr") @ user_tx
        similarity = (normalized @ normalized.T).tocsr()
        similarity.setdiag(0.0)
        similarity.eliminate_zeros()
        return users, cls._top_k_similarity(similarity, k_neighbors=k_neighbors, min_similarity=min_similarity)

    @staticmethod
    def _field_values(field_map: Mapping[str, Sequence[str]], field: str) -> List[str]:
        values = sorted({str(value).strip() for value in field_map.get(field, []) if str(value).strip() and str(value).strip() != "$TBD_ORG_DATA$"})
        return values

    def _harmonic_predict(
        self,
        users: List[str],
        adjacency: sparse.csr_matrix,
        empirical_org_data: Dict[str, Dict[str, List[str]]],
        required_fields: Sequence[str],
        hr_map: Dict[str, Dict[str, List[str]]],
        confidence_threshold: float,
        relaxed_threshold: float,
        margin_threshold: float,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        predictions: Dict[str, Dict[str, Dict[str, Any]]] = {user: {} for user in users}
        if not users:
            return predictions

        if adjacency.shape[0] != len(users):
            adjacency = sparse.csr_matrix((len(users), len(users)), dtype=np.float32)
        laplacian = sparse.diags(np.asarray(adjacency.sum(axis=1)).reshape(-1), format="csr") - adjacency

        for field in sorted({str(field).upper() for field in required_fields if str(field).strip()}):
            user_empirical = {
                user: self._field_values(empirical_org_data.get(user, {}), field)
                for user in users
            }
            candidates = sorted({value for values in user_empirical.values() for value in values})
            labeled_indices = [idx for idx, user in enumerate(users) if user_empirical[user]]
            unlabeled_indices = [idx for idx, user in enumerate(users) if not user_empirical[user]]

            user_scores: Dict[str, Dict[str, float]] = {}
            if candidates and labeled_indices and unlabeled_indices:
                label_index = {value: idx for idx, value in enumerate(candidates)}
                y_l = np.zeros((len(labeled_indices), len(candidates)), dtype=np.float64)
                for row_idx, user_idx in enumerate(labeled_indices):
                    values = user_empirical[users[user_idx]]
                    share = 1.0 / float(len(values))
                    for value in values:
                        y_l[row_idx, label_index[value]] = share
                l_uu = laplacian[unlabeled_indices, :][:, unlabeled_indices].tocsc()
                if l_uu.shape[0] > 0:
                    diagonal = np.asarray(l_uu.diagonal()).reshape(-1)
                    boost = np.where(diagonal > 0, 1e-6, 1.0)
                    l_uu = l_uu + sparse.diags(boost, format="csc")
                    l_ul = laplacian[unlabeled_indices, :][:, labeled_indices].tocsc()
                    rhs = (-l_ul @ y_l).astype(np.float64)
                    solved = spsolve(l_uu, rhs)
                    solved = np.asarray(solved, dtype=np.float64)
                    if solved.ndim == 1:
                        solved = solved.reshape(-1, 1)
                    solved = np.nan_to_num(solved, nan=0.0, posinf=0.0, neginf=0.0)
                    solved = np.clip(solved, 0.0, None)
                    for row_idx, user_idx in enumerate(unlabeled_indices):
                        row = solved[row_idx] if row_idx < solved.shape[0] else np.zeros((len(candidates),), dtype=np.float64)
                        total = float(row.sum())
                        if total <= 0:
                            continue
                        user_scores[users[user_idx]] = {
                            candidates[col_idx]: float(score / total)
                            for col_idx, score in enumerate(row.tolist())
                            if float(score) > 0.0
                        }

            for user in users:
                empirical_values = user_empirical.get(user, [])
                if empirical_values:
                    predictions[user][field] = self._prediction_payload(
                        values=empirical_values,
                        source="empirical",
                        confidence=1.0,
                        provenance_rule="empirical_direct",
                        probabilities={value: 1.0 / float(len(empirical_values)) for value in empirical_values},
                    )
                    continue

                probabilities = user_scores.get(user, {})
                hr_values = self._field_values(hr_map.get(user, {}), field)
                if probabilities:
                    ordered = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
                    best_value, best_score = ordered[0]
                    second_score = float(ordered[1][1]) if len(ordered) > 1 else 0.0
                    margin = float(best_score) - second_score
                    if best_score >= confidence_threshold:
                        predictions[user][field] = self._prediction_payload(
                            values=[best_value],
                            source="harmonic_propagation",
                            confidence=best_score,
                            provenance_rule="harmonic_label_propagation",
                            probabilities=dict(ordered[:5]),
                        )
                        continue
                    if best_score >= relaxed_threshold and margin >= margin_threshold:
                        predictions[user][field] = self._prediction_payload(
                            values=[best_value],
                            source="harmonic_propagation",
                            confidence=best_score,
                            provenance_rule="harmonic_label_propagation_relaxed",
                            probabilities=dict(ordered[:5]),
                        )
                        continue
                    if not hr_values:
                        predictions[user][field] = self._prediction_payload(
                            values=[best_value],
                            source="harmonic_propagation",
                            confidence=best_score,
                            provenance_rule="harmonic_label_propagation_low_confidence",
                            probabilities=dict(ordered[:5]),
                        )
                        continue

                if hr_values:
                    predictions[user][field] = self._prediction_payload(
                        values=hr_values,
                        source="hr_fallback",
                        confidence=0.75,
                        provenance_rule="hr_fallback",
                        probabilities={hr_values[0]: 0.75},
                    )
                else:
                    predictions[user][field] = self._prediction_payload(
                        values=["$TBD_ORG_DATA$"],
                        source="tbd",
                        confidence=0.0,
                        provenance_rule="no_evidence_tbd",
                    )

        return predictions

    @measure_performance()
    def build_topology(
        self,
        df_1251_base: pd.DataFrame,
        role_user_payload: Dict[str, Any],
        empirical_org_data: Dict[str, Dict[str, List[str]]],
        tx_embeddings: Dict[str, Any] | None = None,
        cfg: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        _ = tx_embeddings
        cfg = cfg or {}
        rules = cfg.get("rules", {})
        runtime_cfg = cfg.get("runtime", {})
        thresholds = runtime_cfg.get("thresholds", {})
        ordered_org_fields = [str(value).upper() for value in rules.get("org_level_order", ["BUKRS", "WERKS", "EKORG"])]
        role_user_map, role_tcodes = self._parse_role_user_payload(role_user_payload)
        hr_map = self._load_hr_map(cfg.get("files", {}).get("hr_fallback"))

        users, adjacency = self._user_graph(
            role_user_map=role_user_map,
            role_tcodes=role_tcodes,
            k_neighbors=int(thresholds.get("org_inference_k_neighbors", 12)),
            min_similarity=float(thresholds.get("org_inference_min_similarity", 0.05)),
        )
        set_runtime_context(org_inference_backend="harmonic_label_propagation")
        predictions = self._harmonic_predict(
            users=users,
            adjacency=adjacency,
            empirical_org_data=empirical_org_data,
            required_fields=ordered_org_fields,
            hr_map=hr_map,
            confidence_threshold=float(thresholds.get("org_inference_confidence_threshold", 0.85)),
            relaxed_threshold=float(thresholds.get("org_inference_relaxed_confidence_threshold", 0.72)),
            margin_threshold=float(thresholds.get("org_inference_margin_threshold", 0.03)),
        )

        define_rows: List[Dict[str, Any]] = []
        org_rows: List[Dict[str, Any]] = []
        user_rows_derived_tech: List[Dict[str, Any]] = []
        derived_cache: Dict[Tuple[str, int, Tuple[Tuple[str, str], ...]], str] = {}
        role_ancestor_map: Dict[str, List[str]] = {}
        leaf_role_tcodes: Dict[str, List[str]] = {}
        direct_user_role_map: Dict[str, List[str]] = {}

        for master_role, users_for_role in sorted(role_user_map.items()):
            users_unique = sorted(set(users_for_role))
            role_ancestor_map.setdefault(master_role, [])
            for user in users_unique:
                user_pred = predictions.get(user, {})
                leaf_conf = 1.0
                signature = []
                for field in ordered_org_fields:
                    pred = user_pred.get(
                        field,
                        self._prediction_payload(
                            values=["$TBD_ORG_DATA$"],
                            source="tbd",
                            confidence=0.0,
                            provenance_rule="no_evidence_tbd",
                        ),
                    )
                    value = str((pred.get("values") or ["$TBD_ORG_DATA$"])[0]).strip() or "$TBD_ORG_DATA$"
                    leaf_conf = min(leaf_conf, float(pred.get("confidence", 0.0)))
                    signature.append((str(field).upper(), value, pred))
                cache_signature = tuple((field, value) for field, value, _ in signature)
                cache_key = (master_role, 1, cache_signature)
                if cache_key not in derived_cache:
                    digest = hashlib.sha256(str(cache_key).encode("utf-8")).hexdigest()[:8].upper()
                    role_id = f"{master_role}_D_{digest}"
                    derived_cache[cache_key] = role_id
                    leaf_role_tcodes[role_id] = sorted({str(tx).upper() for tx in role_tcodes.get(master_role, [])})
                    define_rows.append(
                        {
                            "AGR_NAME": role_id,
                            "PARENT_AGR": master_role,
                            "DERIVATION_HASH": digest,
                            "DERIVATION_CONFIDENCE": round(float(leaf_conf), 6),
                            "DERIVATION_LEVEL": 1,
                            "ROLE_KIND": "derived",
                        }
                    )
                    for field_name, field_value, field_pred in signature:
                        org_rows.append(
                            {
                                "AGR_NAME": role_id,
                                "ORG_LEVEL": str(field_name).upper(),
                                "LOW": field_value if field_value != "*" else "$TBD_ORG_DATA$",
                                "SOURCE": field_pred.get("source", "tbd"),
                                "CONFIDENCE": round(float(field_pred.get("confidence", 0.0)), 6),
                                "PROVENANCE_RULE": field_pred.get("provenance_rule", "unknown"),
                                "PROBABILITIES": json.dumps(field_pred.get("probabilities", {}), sort_keys=True),
                            }
                        )
                leaf_role = derived_cache[cache_key]
                role_ancestor_map[leaf_role] = [master_role]
                user_rows_derived_tech.append(
                    {
                        "AGR_NAME": leaf_role,
                        "UNAME": user,
                        "SOURCE": "direct_leaf_assignment",
                        "CONFIDENCE": round(float(leaf_conf), 6),
                    }
                )
                direct_user_role_map.setdefault(str(user), []).append(leaf_role)

        self.logger.info(
            "[F3][ORG] backend=harmonic_label_propagation users=%d edges=%d derived_roles=%d",
            len(users),
            int(adjacency.nnz // 2),
            len(define_rows),
        )
        return {
            "NEW_AGR_DEFINE": pd.DataFrame(
                define_rows,
                columns=["AGR_NAME", "PARENT_AGR", "DERIVATION_HASH", "DERIVATION_CONFIDENCE", "DERIVATION_LEVEL", "ROLE_KIND"],
            ),
            "NEW_AGR_1252": pd.DataFrame(
                org_rows,
                columns=["AGR_NAME", "ORG_LEVEL", "LOW", "SOURCE", "CONFIDENCE", "PROVENANCE_RULE", "PROBABILITIES"],
            ),
            "NEW_AGR_USERS_DERIVED_TECH": pd.DataFrame(
                user_rows_derived_tech,
                columns=["AGR_NAME", "UNAME", "SOURCE", "CONFIDENCE"],
            ),
            "NEW_AGR_1251": df_1251_base,
            "role_tcodes": {**role_tcodes, **leaf_role_tcodes},
            "role_user_map": role_user_map,
            "predictions": predictions,
            "role_ancestor_map": role_ancestor_map,
            "direct_user_role_map": {user: sorted(set(roles)) for user, roles in sorted(direct_user_role_map.items())},
        }

    @measure_performance()
    def build_hierarchy(
        self,
        df_1251_base: pd.DataFrame,
        role_user_payload: Dict[str, Any],
        empirical_org_data: Dict[str, Dict[str, List[str]]],
        role_tcodes: Dict[str, List[str]] | None = None,
        tx_embeddings: Dict[str, Any] | None = None,
        cfg: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        payload = dict(role_user_payload)
        if role_tcodes:
            payload.setdefault("role_tcodes", role_tcodes)
        return self.build_topology(
            df_1251_base=df_1251_base,
            role_user_payload=payload,
            empirical_org_data=empirical_org_data,
            tx_embeddings=tx_embeddings,
            cfg=cfg,
        )
