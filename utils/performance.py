from __future__ import annotations

import atexit
import functools
import inspect
import json
import logging
import os
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


@dataclass
class RuntimeContext:
    run_id: str = "-"
    pipeline_release: str = "production"
    native_backend: str = "-"
    org_inference_backend: str = "-"
    blas_backend: str = "unknown"
    solver_backend: str = "-"
    equivalence_classes: int = 0
    grc_matrix_shapes: str = "-"


@dataclass
class FunctionMetrics:
    execution_times: List[float] = field(default_factory=list)
    errors: int = 0

    @property
    def count(self) -> int:
        return len(self.execution_times)

    @property
    def total(self) -> float:
        return float(sum(self.execution_times))

    @property
    def mean(self) -> float:
        return float(statistics.mean(self.execution_times)) if self.execution_times else 0.0

    @property
    def min(self) -> float:
        return float(min(self.execution_times)) if self.execution_times else 0.0

    @property
    def max(self) -> float:
        return float(max(self.execution_times)) if self.execution_times else 0.0

    @property
    def stdev(self) -> float:
        return float(statistics.stdev(self.execution_times)) if len(self.execution_times) > 1 else 0.0

    @property
    def p95(self) -> float:
        if not self.execution_times:
            return 0.0
        data = sorted(self.execution_times)
        idx = min(len(data) - 1, int(round(0.95 * (len(data) - 1))))
        return float(data[idx])

    @property
    def last(self) -> float:
        return float(self.execution_times[-1]) if self.execution_times else 0.0

    def add_execution(self, duration: float) -> None:
        self.execution_times.append(float(duration))


class ReportLevel(Enum):
    NONE = 0
    SHORT = 1
    PARTIAL = 2
    FULL = 3


class PerformanceRegistry:
    _registry: Dict[str, FunctionMetrics] = {}

    @classmethod
    def get_metrics(cls, func_name: str) -> FunctionMetrics:
        if func_name not in cls._registry:
            cls._registry[func_name] = FunctionMetrics()
        return cls._registry[func_name]

    @classmethod
    def get_all_metrics(cls) -> Dict[str, FunctionMetrics]:
        return dict(cls._registry)

    @classmethod
    def reset(cls) -> None:
        cls._registry = {}


class RuntimeContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _runtime_context.run_id
        record.pipeline_release = _runtime_context.pipeline_release
        record.native_backend = _runtime_context.native_backend
        record.org_inference_backend = _runtime_context.org_inference_backend
        record.blas_backend = _runtime_context.blas_backend
        record.solver_backend = _runtime_context.solver_backend
        record.equivalence_classes = _runtime_context.equivalence_classes
        record.grc_matrix_shapes = _runtime_context.grc_matrix_shapes
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "run_id": getattr(record, "run_id", _runtime_context.run_id),
            "pipeline_release": getattr(record, "pipeline_release", _runtime_context.pipeline_release),
            "native_backend": getattr(record, "native_backend", _runtime_context.native_backend),
            "org_inference_backend": getattr(record, "org_inference_backend", _runtime_context.org_inference_backend),
            "blas_backend": getattr(record, "blas_backend", _runtime_context.blas_backend),
            "solver_backend": getattr(record, "solver_backend", _runtime_context.solver_backend),
            "equivalence_classes": getattr(record, "equivalence_classes", _runtime_context.equivalence_classes),
            "grc_matrix_shapes": getattr(record, "grc_matrix_shapes", _runtime_context.grc_matrix_shapes),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


logger = logging.getLogger(__name__)
_runtime_context = RuntimeContext()
_logging_configured = False
_process_started_at = time.perf_counter()
_state_lock = threading.Lock()
_summary_registered = False
_summary_emitted = False
_summary_level = ReportLevel.NONE
_summary_logged_once = False


def _enabled() -> bool:
    value = os.getenv("SAP_PERF_ENABLED", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _resolve_level(level: Optional[ReportLevel]) -> ReportLevel:
    if level is not None:
        return level
    value = os.getenv("SAP_PERF_LEVEL", "PARTIAL").strip().upper()
    try:
        return ReportLevel[value]
    except KeyError:
        logger.warning("Invalid SAP_PERF_LEVEL '%s'. Falling back to PARTIAL.", value)
        return ReportLevel.PARTIAL


def _resolve_top_n(default: int = 20) -> int:
    value = os.getenv("SAP_PERF_TOP_N", str(default)).strip()
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except ValueError:
        logger.warning("Invalid SAP_PERF_TOP_N '%s'. Falling back to %d.", value, default)
        return default


def _resolve_slow_call_ms(default: float = 250.0) -> float:
    value = os.getenv("SAP_PERF_SLOW_CALL_MS", str(default)).strip()
    try:
        parsed = float(value)
        return parsed if parsed >= 0 else default
    except ValueError:
        logger.warning("Invalid SAP_PERF_SLOW_CALL_MS '%s'. Falling back to %.1f.", value, default)
        return default


def _resolve_log_level(level: str | int | None = None) -> int:
    if isinstance(level, int):
        return level
    value = str(level or os.getenv("SAP_LOG_LEVEL", "INFO")).strip().upper()
    return getattr(logging, value, logging.INFO)


def _resolve_log_format() -> str:
    value = os.getenv("SAP_LOG_FORMAT", "human").strip().lower()
    return value if value in {"human", "json"} else "human"


def _quiet_external_loggers() -> None:
    noisy_loggers = {
        "urllib3": logging.WARNING,
        "matplotlib": logging.WARNING,
        "numexpr": logging.WARNING,
    }
    for logger_name, level in noisy_loggers.items():
        logging.getLogger(logger_name).setLevel(level)


def detect_blas_backend() -> str:
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        return "unknown"

    config_module = getattr(np, "__config__", None)
    get_info = getattr(config_module, "get_info", None)
    if callable(get_info):
        known_backends = (
            ("openblas64__info", "openblas"),
            ("openblas_info", "openblas"),
            ("blas_opt_info", "blas"),
            ("lapack_opt_info", "lapack"),
        )
        for key, label in known_backends:
            try:
                info = get_info(key)
            except Exception:  # pragma: no cover
                info = {}
            if info:
                return label
    return "unknown"


def set_runtime_context(**values: Any) -> None:
    for key, value in values.items():
        if value is None or not hasattr(_runtime_context, key):
            continue
        if key == "equivalence_classes":
            try:
                setattr(_runtime_context, key, int(value))
            except Exception:  # pragma: no cover
                continue
            continue
        text = str(value).strip()
        if text:
            setattr(_runtime_context, key, text)


def configure_logging(
    run_id: str | None = None,
    pipeline_release: str | None = None,
    level: str | int | None = None,
) -> None:
    global _logging_configured
    global _process_started_at

    if run_id:
        _runtime_context.run_id = str(run_id)
    if pipeline_release:
        _runtime_context.pipeline_release = str(pipeline_release)
    if not _runtime_context.blas_backend or _runtime_context.blas_backend == "unknown":
        _runtime_context.blas_backend = detect_blas_backend()

    root = logging.getLogger()
    root.setLevel(_resolve_log_level(level))

    if not _logging_configured:
        handler = logging.StreamHandler()
        if _resolve_log_format() == "json":
            handler.setFormatter(JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter(
                    fmt=(
                        "%(asctime)s | %(levelname)s | run=%(run_id)s | release=%(pipeline_release)s "
                        "| native=%(native_backend)s | org=%(org_inference_backend)s | solver=%(solver_backend)s "
                        "| blas=%(blas_backend)s | %(name)s | %(message)s"
                    ),
                    datefmt="%Y-%m-%dT%H:%M:%S%z",
                )
            )
        handler.addFilter(RuntimeContextFilter())
        root.handlers = [handler]
        _quiet_external_loggers()
        _logging_configured = True
        _process_started_at = time.perf_counter()
        logger.info("Logging configured for production runtime.")
        return

    for handler in root.handlers:
        if not any(isinstance(flt, RuntimeContextFilter) for flt in getattr(handler, "filters", [])):
            handler.addFilter(RuntimeContextFilter())
    _quiet_external_loggers()


def log_phase_start(phase: str, description: str) -> None:
    logging.getLogger("pipeline").info("[%s] start | %s", str(phase).upper(), description)


def log_phase_end(phase: str, **metrics: Any) -> None:
    if metrics:
        payload = " ".join(f"{key}={value}" for key, value in sorted(metrics.items()))
        logging.getLogger("pipeline").info("[%s] done | %s", str(phase).upper(), payload)
        return
    logging.getLogger("pipeline").info("[%s] done", str(phase).upper())


def _ensure_summary_hook(level: ReportLevel) -> None:
    if level == ReportLevel.NONE:
        return
    global _summary_registered
    global _summary_level
    with _state_lock:
        if level.value > _summary_level.value:
            _summary_level = level
        if not _summary_registered:
            atexit.register(_emit_final_summary)
            _summary_registered = True


def _emit_final_summary() -> None:
    global _summary_emitted
    with _state_lock:
        if _summary_emitted or _summary_level == ReportLevel.NONE:
            return
        _summary_emitted = True
    log_full_summary(top_n=_resolve_top_n())


def measure_performance(level: Optional[ReportLevel] = None):
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if not _enabled():
            return func

        effective_level = _resolve_level(level)
        _ensure_summary_hook(effective_level)
        func_name = func.__qualname__

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs) -> Any:
                start = time.perf_counter()
                failed = False
                try:
                    return await func(*args, **kwargs)
                except Exception:
                    failed = True
                    raise
                finally:
                    _record(func_name, time.perf_counter() - start, failed, effective_level)

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> Any:
            start = time.perf_counter()
            failed = False
            try:
                return func(*args, **kwargs)
            except Exception:
                failed = True
                raise
            finally:
                _record(func_name, time.perf_counter() - start, failed, effective_level)

        return sync_wrapper

    return decorator


def _record(func_name: str, duration: float, failed: bool, level: ReportLevel) -> None:
    if level == ReportLevel.NONE:
        return
    metrics = PerformanceRegistry.get_metrics(func_name)
    metrics.add_execution(duration)
    if failed:
        metrics.errors += 1
    _log_reports(func_name, duration, metrics, level)


def _log_reports(func_name: str, duration: float, metrics: FunctionMetrics, level: ReportLevel) -> None:
    if level == ReportLevel.NONE:
        return
    slow_threshold_ms = _resolve_slow_call_ms()
    duration_ms = float(duration) * 1000.0
    if slow_threshold_ms > 0 and duration_ms >= slow_threshold_ms:
        logger.warning(
            "[PERF][slow_call] function=%s duration_ms=%.2f calls=%d mean_ms=%.2f errors=%d",
            func_name,
            duration_ms,
            metrics.count,
            metrics.mean * 1000.0,
            metrics.errors,
        )


def build_performance_report(top_n: int = 20) -> Dict[str, Any]:
    all_metrics = PerformanceRegistry.get_all_metrics()
    ranking = sorted(all_metrics.items(), key=lambda item: item[1].total, reverse=True)
    wall_clock = max(0.0, time.perf_counter() - _process_started_at)
    totals = {
        "wall_clock_s": round(float(wall_clock), 6),
        "instrumented_functions": int(len(all_metrics)),
        "instrumented_calls": int(sum(metric.count for metric in all_metrics.values())),
        "instrumented_total_s": round(float(sum(metric.total for metric in all_metrics.values())), 6),
        "errors": int(sum(metric.errors for metric in all_metrics.values())),
    }
    functions: List[Dict[str, Any]] = []
    for name, metric in ranking[: max(1, int(top_n))]:
        share = (metric.total / wall_clock) if wall_clock > 0 else 0.0
        functions.append(
            {
                "function": name,
                "calls": metric.count,
                "last_s": round(metric.last, 6),
                "avg_s": round(metric.mean, 6),
                "p95_s": round(metric.p95, 6),
                "min_s": round(metric.min, 6),
                "max_s": round(metric.max, 6),
                "std_s": round(metric.stdev, 6),
                "total_s": round(metric.total, 6),
                "wall_share_pct": round(share * 100.0, 3),
                "errors": metric.errors,
            }
        )
    return {
        "runtime": asdict(_runtime_context),
        "summary": totals,
        "functions": functions,
    }


def log_full_summary(top_n: int = 20) -> None:
    global _summary_emitted
    global _summary_logged_once
    with _state_lock:
        if _summary_logged_once:
            return
        _summary_logged_once = True
        _summary_emitted = True

    report = build_performance_report(top_n=top_n)
    functions = report["functions"]
    if not functions:
        logger.info("[PERF][summary] no metrics captured.")
        return

    summary = report["summary"]
    header = (
        f"[PERF][summary] wall_clock_s={summary['wall_clock_s']:.3f} "
        f"instrumented_calls={summary['instrumented_calls']} "
        f"functions={summary['instrumented_functions']} "
        f"errors={summary['errors']}"
    )
    lines = [
        "=" * 148,
        header,
        "%-46s | %6s | %9s | %9s | %9s | %9s | %9s | %9s | %8s | %6s"
        % ("Function", "Calls", "Last(s)", "Avg(s)", "P95(s)", "Min(s)", "Max(s)", "Total(s)", "Wall(%)", "Errs"),
        "-" * 148,
    ]
    for row in functions:
        lines.append(
            "%-46s | %6d | %9.4f | %9.4f | %9.4f | %9.4f | %9.4f | %9.4f | %8.3f | %6d"
            % (
                row["function"][:46],
                row["calls"],
                row["last_s"],
                row["avg_s"],
                row["p95_s"],
                row["min_s"],
                row["max_s"],
                row["total_s"],
                row["wall_share_pct"],
                row["errors"],
            )
        )
    lines.append("=" * 148)
    logger.info("\n%s", "\n".join(lines))
