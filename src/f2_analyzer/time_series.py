from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

try:
    from utils.performance import measure_performance
except Exception:  # pragma: no cover
    def measure_performance():
        def decorator(func):
            return func

        return decorator


class TimeSeriesAnalyzer:
    """
    Fase 1 - clasificación de transacciones con Entropía + TF-IDF.
    """

    def __init__(self, entropy_threshold: float = 0.40, noise_percentile: float = 0.05):
        self.entropy_threshold = float(entropy_threshold)
        self.noise_percentile = float(noise_percentile)
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _module_from_prefix(tcode: str, cfg: Dict[str, Any] | None = None) -> str:
        rules = (cfg or {}).get("rules", {})
        prefix_map = {str(k).upper(): list(v) for k, v in rules.get("module_prefix_map", {}).items()}
        tx = str(tcode).strip().upper()
        for module, prefixes in prefix_map.items():
            if any(tx.startswith(str(prefix).upper()) for prefix in prefixes):
                return module
        return str(rules.get("default_module", "OTHER")).upper()

    @staticmethod
    def _adjacency_from_sessions(sessionized_trt: pd.DataFrame) -> Dict[str, List[str]]:
        adjacency: Dict[str, Counter[str]] = defaultdict(Counter)
        if sessionized_trt.empty:
            return {}
        ordered = sessionized_trt.sort_values(["User", "Periodo", "_row_idx"], kind="mergesort")
        for _, group in ordered.groupby("User", sort=False):
            txs = [str(tx).strip().upper() for tx in group["TCODE"].astype(str).tolist() if str(tx).strip()]
            for src, dst in zip(txs[:-1], txs[1:]):
                adjacency[src][dst] += 1
                adjacency[dst][src] += 1
        return {
            src: [dst for dst, _ in sorted(neighbors.items(), key=lambda item: (-item[1], item[0]))]
            for src, neighbors in adjacency.items()
        }

    @staticmethod
    def _ordered_sequences(sessionized_trt: pd.DataFrame) -> List[List[str]]:
        if sessionized_trt.empty:
            return []
        ordered = sessionized_trt.sort_values(["User", "Periodo", "_row_idx"], kind="mergesort")
        sequences: List[List[str]] = []
        for _, group in ordered.groupby("User", sort=False):
            txs = [str(tx).strip().upper() for tx in group["TCODE"].astype(str).tolist() if str(tx).strip()]
            if txs:
                sequences.append(txs)
        return sequences

    @staticmethod
    def _cooccurrence_from_sequences(
        sequences: List[List[str]],
        window_size: int,
    ) -> Tuple[List[str], sparse.csr_matrix]:
        vocabulary = sorted({token for seq in sequences for token in seq})
        if not vocabulary:
            return [], sparse.csr_matrix((0, 0), dtype=np.float32)
        index = {token: idx for idx, token in enumerate(vocabulary)}
        counts: Counter[Tuple[int, int]] = Counter()
        span = max(1, int(window_size))
        for seq in sequences:
            for pos, token in enumerate(seq):
                src = index[token]
                start = max(0, pos - span)
                end = min(len(seq), pos + span + 1)
                for ctx_pos in range(start, end):
                    if ctx_pos == pos:
                        continue
                    dst = index[seq[ctx_pos]]
                    distance = abs(ctx_pos - pos)
                    counts[(src, dst)] += 1.0 / float(distance)
        if not counts:
            eye = sparse.eye(len(vocabulary), dtype=np.float32, format="csr")
            return vocabulary, eye
        rows = np.fromiter((pair[0] for pair in counts.keys()), dtype=np.int32, count=len(counts))
        cols = np.fromiter((pair[1] for pair in counts.keys()), dtype=np.int32, count=len(counts))
        data = np.fromiter((float(value) for value in counts.values()), dtype=np.float32, count=len(counts))
        matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(vocabulary), len(vocabulary)), dtype=np.float32)
        return vocabulary, matrix

    @staticmethod
    def _sign_normalize(vectors: np.ndarray) -> np.ndarray:
        out = np.asarray(vectors, dtype=np.float32).copy()
        if out.ndim != 2:
            return out
        for col in range(out.shape[1]):
            pivot = int(np.argmax(np.abs(out[:, col])))
            if out[pivot, col] < 0:
                out[:, col] *= -1.0
        return out

    @classmethod
    def _sppmi_embeddings(
        cls,
        sequences: List[List[str]],
        embedding_dim: int,
        window_size: int,
        shift_k: float,
    ) -> Dict[str, np.ndarray]:
        vocabulary, cooc = cls._cooccurrence_from_sequences(sequences, window_size)
        if not vocabulary:
            return {}
        cooc = cooc.tocoo()
        total = float(cooc.data.sum())
        if total <= 0:
            return {token: np.zeros((embedding_dim,), dtype=np.float32) for token in vocabulary}
        row_sum = np.asarray(cooc.tocsr().sum(axis=1)).reshape(-1).astype(np.float64)
        col_sum = np.asarray(cooc.tocsc().sum(axis=0)).reshape(-1).astype(np.float64)
        shift = math.log(max(float(shift_k), 1e-6))
        sppmi_data = []
        sppmi_rows = []
        sppmi_cols = []
        for row, col, value in zip(cooc.row, cooc.col, cooc.data):
            denom = float(row_sum[row] * col_sum[col])
            if value <= 0 or denom <= 0:
                continue
            pmi = math.log((float(value) * total) / denom)
            sppmi = max(0.0, pmi - shift)
            if sppmi > 0.0:
                sppmi_rows.append(int(row))
                sppmi_cols.append(int(col))
                sppmi_data.append(float(sppmi))
        if not sppmi_data:
            base = sparse.eye(len(vocabulary), dtype=np.float32, format="csr")
        else:
            base = sparse.csr_matrix(
                (np.asarray(sppmi_data, dtype=np.float32), (sppmi_rows, sppmi_cols)),
                shape=cooc.shape,
                dtype=np.float32,
            )
        if min(base.shape) <= 1:
            vectors = np.ones((len(vocabulary), 1), dtype=np.float32)
        else:
            target_dim = min(int(embedding_dim), max(1, min(base.shape) - 1))
            use_dense = min(base.shape) <= max(64, target_dim + 1)
            if use_dense:
                dense = base.toarray()
                u, s, _ = np.linalg.svd(dense, full_matrices=False)
                vectors = (u[:, :target_dim] * np.sqrt(s[:target_dim])).astype(np.float32)
            else:
                u, s, _ = svds(base.astype(np.float64), k=target_dim)
                order = np.argsort(s)[::-1]
                s = s[order]
                u = u[:, order]
                vectors = (u * np.sqrt(s)).astype(np.float32)
        vectors = cls._sign_normalize(vectors)
        dim = vectors.shape[1]
        if dim < int(embedding_dim):
            vectors = np.hstack([vectors, np.zeros((vectors.shape[0], int(embedding_dim) - dim), dtype=np.float32)])
        return {token: vectors[idx].astype(np.float32) for idx, token in enumerate(vocabulary)}

    @measure_performance()
    def build_graph_embeddings(
        self,
        sessionized_trt: pd.DataFrame,
        cfg: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cfg = cfg or {}
        runtime_cfg = cfg.get("runtime", {})
        algorithms = runtime_cfg.get("algorithms", {})
        thresholds = runtime_cfg.get("thresholds", {})
        embedding_dim = int(thresholds.get("embedding_dim", 128))
        window = int(thresholds.get("embedding_window", 10))
        shift_k = float(thresholds.get("embedding_shift_k", 1.0))
        embedding_algorithm = str(algorithms.get("embedding", "sppmi_svd")).strip().lower()
        if embedding_algorithm != "sppmi_svd":
            self.logger.warning("Unsupported embedding backend '%s'. Falling back to sppmi_svd.", embedding_algorithm)

        sequences = self._ordered_sequences(sessionized_trt)
        if not sequences:
            return {"embedding_dim": embedding_dim, "tx_embeddings": {}, "nearest_neighbors": {}, "walks": 0}

        embeddings = self._sppmi_embeddings(
            sequences=sequences,
            embedding_dim=embedding_dim,
            window_size=window,
            shift_k=shift_k,
        )

        ordered_tokens = sorted(embeddings.keys())
        nearest_neighbors: Dict[str, List[Dict[str, Any]]] = {}
        for token in ordered_tokens:
            source = embeddings[token]
            sims = []
            for other in ordered_tokens:
                if other == token:
                    continue
                target = embeddings[other]
                denom = float(np.linalg.norm(source) * np.linalg.norm(target))
                score = float(np.dot(source, target) / denom) if denom else 0.0
                sims.append((score, other))
            sims.sort(key=lambda item: (-item[0], item[1]))
            nearest_neighbors[token] = [
                {"tcode": other, "cosine_similarity": round(score, 6)}
                for score, other in sims[:5]
            ]

        tx_embeddings = {
            token: {
                "vector": [round(float(x), 6) for x in embeddings[token].tolist()],
                "norm": round(float(np.linalg.norm(embeddings[token])), 6),
                "module": self._module_from_prefix(token, cfg),
            }
            for token in ordered_tokens
        }
        return {
            "algorithm": "sppmi_svd",
            "embedding_dim": embedding_dim,
            "walks": len(sequences),
            "tx_embeddings": tx_embeddings,
            "nearest_neighbors": nearest_neighbors,
        }

    @staticmethod
    def _normalized_entropy(values: np.ndarray) -> float:
        total = float(values.sum())
        if total <= 0 or len(values) <= 1:
            return 0.0
        p = values / total
        p = p[p > 0]
        if len(p) <= 1:
            return 0.0
        h = -np.sum(p * np.log(p))
        return float(h / math.log(len(values)))

    @measure_performance()
    def analyze_seasonality(
        self,
        df_trt: pd.DataFrame,
        valid_users: Set[str],
        ignored_txs: Set[str],
        exception_txs: Set[str] | None = None,
        task_weights: Dict[str, float] | None = None,
        idf_mode: str = "smooth",
        ubiquitous_threshold: float = 0.80,
        noise_percentile: float | None = None,
        entropy_threshold: float | None = None,
    ) -> Tuple[List[str], List[str], Dict[str, List[str]], Dict[str, Any]]:
        self.logger.info("[F1][TIME-SERIES] Entropía + TF-IDF en ejecución...")
        noise_pct = self.noise_percentile if noise_percentile is None else float(noise_percentile)
        ent_thr = self.entropy_threshold if entropy_threshold is None else float(entropy_threshold)
        task_weights = task_weights or {"DIALOG": 1.0, "BATCH": 0.5, "RFC": 0.5, "UPDATE": 0.5}
        exception_txs = exception_txs or set()

        categories = {
            "system_blacklist": set(),
            "exception_flagged": set(),
            "low_frequency_noise": set(),
            "ubiquitous_background": set(),
        }

        if df_trt.empty:
            classification = {
                "core": [],
                "seasonal": [],
                "noise": {k: [] for k in categories},
                "tfidf_signature": {},
                "tx_stats": {},
            }
            return [], [], {k: [] for k in categories}, classification

        df = df_trt.copy()
        df["User"] = df["User"].astype(str).str.strip()
        df["TCODE"] = df["TCODE"].astype(str).str.strip().str.upper()
        df = df[df["User"].isin(valid_users)]
        df = df[(df["TCODE"] != "") & (df["TCODE"].str.lower() != "nan")]
        if df.empty:
            classification = {
                "core": [],
                "seasonal": [],
                "noise": {k: [] for k in categories},
                "tfidf_signature": {},
                "tx_stats": {},
            }
            return [], [], {k: [] for k in categories}, classification

        mask_black = df["TCODE"].isin(set(ignored_txs))
        categories["system_blacklist"].update(df.loc[mask_black, "TCODE"].unique().tolist())
        categories["exception_flagged"].update(df.loc[df["TCODE"].isin(exception_txs), "TCODE"].unique().tolist())
        df_math = df.loc[~mask_black].copy()
        if df_math.empty:
            classification = {
                "core": [],
                "seasonal": [],
                "noise": {k: sorted(list(v)) for k, v in categories.items()},
                "tfidf_signature": {},
                "tx_stats": {},
            }
            return [], [], {k: sorted(list(v)) for k, v in categories.items()}, classification

        task_series = (
            df_math["Descripcion"].astype(str).str.upper()
            if "Descripcion" in df_math.columns
            else df_math["TaskType"].astype(str).str.upper()
        )
        df_math["Weight"] = task_series.map(task_weights).fillna(0.5).astype(float)
        df_math["Weight"] = df_math["Weight"] * pd.to_numeric(df_math.get("Steps", 1.0), errors="coerce").fillna(1.0)

        user_tx = df_math.groupby(["User", "TCODE"], observed=True)["Weight"].sum().reset_index()
        if user_tx.empty:
            classification = {
                "core": [],
                "seasonal": [],
                "noise": {k: sorted(list(v)) for k, v in categories.items()},
                "tfidf_signature": {},
                "tx_stats": {},
            }
            return [], [], {k: sorted(list(v)) for k, v in categories.items()}, classification

        valid_tx_after_noise: Set[str] = set()
        for _, g in user_tx.groupby("User", observed=True):
            p05 = float(np.percentile(g["Weight"].values, noise_pct * 100.0))
            valid_tx_after_noise.update(g[g["Weight"] > p05]["TCODE"].tolist())

        all_txs = set(df_math["TCODE"].unique().tolist())
        categories["low_frequency_noise"].update(all_txs - valid_tx_after_noise)

        # TF-IDF
        user_totals = user_tx.groupby("User", observed=True)["Weight"].sum().rename("user_total")
        user_tx = user_tx.join(user_totals, on="User")
        user_tx["tf"] = user_tx["Weight"] / user_tx["user_total"].replace(0, 1)
        df_users = user_tx.groupby("TCODE", observed=True)["User"].nunique().rename("doc_freq")
        n_users = max(1, int(df_math["User"].nunique()))
        if idf_mode == "smooth":
            idf = np.log((1.0 + n_users) / (1.0 + df_users)) + 1.0
        else:
            idf = np.log(n_users / df_users.replace(0, 1)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        user_tx = user_tx.join(idf.rename("idf"), on="TCODE")
        user_tx["tfidf"] = user_tx["tf"] * user_tx["idf"]

        tfidf_signature: Dict[str, Dict[str, float]] = {}
        for user, g in user_tx.groupby("User", observed=True):
            top = g.sort_values("tfidf", ascending=False).head(10)
            tfidf_signature[str(user)] = {str(r.TCODE): float(r.tfidf) for r in top.itertuples(index=False)}

        agg = user_tx.groupby("TCODE", observed=True).agg(
            total_weight=("Weight", "sum"),
            mean_tfidf=("tfidf", "mean"),
            user_coverage=("User", "nunique"),
        )
        agg["user_coverage"] = agg["user_coverage"] / float(n_users)
        low_tfidf = float(agg["mean_tfidf"].quantile(0.10)) if not agg.empty else 0.0
        categories["ubiquitous_background"].update(
            agg.index[(agg["user_coverage"] >= ubiquitous_threshold) | (agg["mean_tfidf"] <= low_tfidf)].tolist()
        )

        entropy_map: Dict[str, float] = {}
        per_period = df_math.groupby(["TCODE", "Periodo"], observed=True)["Weight"].sum().reset_index()
        for tx, g in per_period.groupby("TCODE", observed=True):
            entropy_map[str(tx)] = self._normalized_entropy(g["Weight"].values.astype(float))

        seasonal = {
            tx
            for tx, h in entropy_map.items()
            if h < ent_thr and tx in valid_tx_after_noise and tx not in categories["ubiquitous_background"]
        }
        core = set(valid_tx_after_noise) - seasonal - categories["ubiquitous_background"] - set(exception_txs)

        noise_dict = {k: sorted(list(v)) for k, v in categories.items()}
        classification = {
            "core": sorted(list(core)),
            "seasonal": sorted(list(seasonal)),
            "noise": noise_dict,
            "tfidf_signature": tfidf_signature,
            "tx_stats": {
                tx: {
                    "entropy": float(entropy_map.get(tx, 0.0)),
                    "mean_tfidf": float(agg.loc[tx, "mean_tfidf"]) if tx in agg.index else 0.0,
                    "coverage": float(agg.loc[tx, "user_coverage"]) if tx in agg.index else 0.0,
                }
                for tx in sorted(all_txs)
            },
        }

        self.logger.info(
            "[F1][TIME-SERIES] core=%d seasonal=%d noise_low=%d ubiquitous=%d",
            len(core),
            len(seasonal),
            len(noise_dict["low_frequency_noise"]),
            len(noise_dict["ubiquitous_background"]),
        )
        return sorted(list(core)), sorted(list(seasonal)), noise_dict, classification
