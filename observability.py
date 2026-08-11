# """Observability utilities for enhanced Phoenix tracing and metrics."""

# from __future__ import annotations

# import time
# from contextlib import contextmanager
# from functools import wraps
# from typing import Any, Callable, Generator

# from opentelemetry import trace
# from opentelemetry.trace import Status, StatusCode

# tracer = trace.get_tracer(__name__)


# @contextmanager
# def trace_operation(
#     operation_name: str,
#     attributes: dict[str, Any] | None = None,
# ) -> Generator[trace.Span, None, None]:
#     """Context manager for tracing operations with custom attributes.
    
#     Args:
#         operation_name: Name of the operation being traced
#         attributes: Optional dictionary of attributes to add to the span
        
#     Yields:
#         The active span for adding additional attributes
        
#     Example:
#         with trace_operation("pdf_extraction", {"file": "doc.pdf"}) as span:
#             # Your code here
#             span.set_attribute("pages_extracted", 10)
#     """
#     with tracer.start_as_current_span(operation_name) as span:
#         if attributes:
#             for key, value in attributes.items():
#                 span.set_attribute(key, value)
#         try:
#             yield span
#         except Exception as exc:
#             span.set_status(Status(StatusCode.ERROR, str(exc)))
#             span.record_exception(exc)
#             raise


# def trace_function(operation_name: str | None = None):
#     """Decorator for tracing function calls with automatic error handling.
    
#     Args:
#         operation_name: Optional custom name for the operation (defaults to function name)
        
#     Example:
#         @trace_function("custom_operation")
#         def my_function(arg1, arg2):
#             return arg1 + arg2
#     """
#     def decorator(func: Callable) -> Callable:
#         @wraps(func)
#         def sync_wrapper(*args, **kwargs):
#             op_name = operation_name or f"{func.__module__}.{func.__name__}"
#             with trace_operation(op_name) as span:
#                 span.set_attribute("function.name", func.__name__)
#                 span.set_attribute("function.module", func.__module__)
#                 result = func(*args, **kwargs)
#                 return result
        
#         @wraps(func)
#         async def async_wrapper(*args, **kwargs):
#             op_name = operation_name or f"{func.__module__}.{func.__name__}"
#             with trace_operation(op_name) as span:
#                 span.set_attribute("function.name", func.__name__)
#                 span.set_attribute("function.module", func.__module__)
#                 result = await func(*args, **kwargs)
#                 return result
        
#         import asyncio
#         if asyncio.iscoroutinefunction(func):
#             return async_wrapper
#         return sync_wrapper
    
#     return decorator


# class MetricsCollector:
#     """Collects and tracks metrics for observability."""
    
#     def __init__(self):
#         self._metrics: dict[str, list[float]] = {}
    
#     def record_metric(self, name: str, value: float, attributes: dict[str, Any] | None = None):
#         """Record a metric value with optional attributes.
        
#         Args:
#             name: Metric name
#             value: Metric value
#             attributes: Optional attributes for the metric
#         """
#         if name not in self._metrics:
#             self._metrics[name] = []
#         self._metrics[name].append(value)
        
#         # Add to current span if available
#         span = trace.get_current_span()
#         if span and span.is_recording():
#             span.set_attribute(f"metric.{name}", value)
#             if attributes:
#                 for key, val in attributes.items():
#                     span.set_attribute(f"metric.{name}.{key}", val)
    
#     def get_metrics(self, name: str) -> list[float]:
#         """Get all recorded values for a metric."""
#         return self._metrics.get(name, [])
    
#     def get_average(self, name: str) -> float | None:
#         """Get average value for a metric."""
#         values = self._metrics.get(name, [])
#         return sum(values) / len(values) if values else None
    
#     def clear_metrics(self, name: str | None = None):
#         """Clear metrics (all or specific metric)."""
#         if name:
#             self._metrics.pop(name, None)
#         else:
#             self._metrics.clear()


# # Global metrics collector instance
# metrics = MetricsCollector()


# @contextmanager
# def measure_latency(operation_name: str) -> Generator[None, None, None]:
#     """Context manager to measure and record operation latency.
    
#     Args:
#         operation_name: Name of the operation being measured
        
#     Example:
#         with measure_latency("vector_search"):
#             # Your code here
#             results = search_vectors(query)
#     """
#     start_time = time.perf_counter()
#     span = trace.get_current_span()
    
#     try:
#         yield
#     finally:
#         latency_ms = (time.perf_counter() - start_time) * 1000
#         metrics.record_metric(f"{operation_name}.latency_ms", latency_ms)
        
#         if span and span.is_recording():
#             span.set_attribute(f"{operation_name}.latency_ms", latency_ms)


# def add_retrieval_metrics(
#     span: trace.Span,
#     query: str,
#     results_count: int,
#     top_score: float | None = None,
#     avg_score: float | None = None,
# ):
#     """Add retrieval-specific metrics to a span.
    
#     Args:
#         span: The span to add metrics to
#         query: The search query
#         results_count: Number of results returned
#         top_score: Highest similarity score
#         avg_score: Average similarity score
#     """
#     span.set_attribute("retrieval.query_length", len(query))
#     span.set_attribute("retrieval.results_count", results_count)
    
#     if top_score is not None:
#         span.set_attribute("retrieval.top_score", top_score)
#         metrics.record_metric("retrieval.top_score", top_score)
    
#     if avg_score is not None:
#         span.set_attribute("retrieval.avg_score", avg_score)
#         metrics.record_metric("retrieval.avg_score", avg_score)


# def add_llm_metrics(
#     span: trace.Span,
#     model: str,
#     prompt_tokens: int | None = None,
#     completion_tokens: int | None = None,
#     total_tokens: int | None = None,
# ):
#     """Add LLM-specific metrics to a span.
    
#     Args:
#         span: The span to add metrics to
#         model: Model name
#         prompt_tokens: Number of prompt tokens
#         completion_tokens: Number of completion tokens
#         total_tokens: Total tokens used
#     """
#     span.set_attribute("llm.model", model)
    
#     if prompt_tokens is not None:
#         span.set_attribute("llm.prompt_tokens", prompt_tokens)
#         metrics.record_metric("llm.prompt_tokens", prompt_tokens)
    
#     if completion_tokens is not None:
#         span.set_attribute("llm.completion_tokens", completion_tokens)
#         metrics.record_metric("llm.completion_tokens", completion_tokens)
    
#     if total_tokens is not None:
#         span.set_attribute("llm.total_tokens", total_tokens)
#         metrics.record_metric("llm.total_tokens", total_tokens)


# def add_ingestion_metrics(
#     span: trace.Span,
#     file_path: str,
#     pages_extracted: int,
#     chunks_created: int,
#     processing_time_ms: float,
# ):
#     """Add ingestion-specific metrics to a span.
    
#     Args:
#         span: The span to add metrics to
#         file_path: Path to the ingested file
#         pages_extracted: Number of pages extracted
#         chunks_created: Number of chunks created
#         processing_time_ms: Processing time in milliseconds
#     """
#     span.set_attribute("ingestion.file_path", file_path)
#     span.set_attribute("ingestion.pages_extracted", pages_extracted)
#     span.set_attribute("ingestion.chunks_created", chunks_created)
#     span.set_attribute("ingestion.processing_time_ms", processing_time_ms)
    
#     metrics.record_metric("ingestion.pages_extracted", pages_extracted)
#     metrics.record_metric("ingestion.chunks_created", chunks_created)
#     metrics.record_metric("ingestion.processing_time_ms", processing_time_ms)

# # Made with Bob
