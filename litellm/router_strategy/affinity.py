"""
Affinity Routing Strategy with Comprehensive Tracing and Logging.

This module provides affinity-based routing with detailed tracing capabilities
to help debug inconsistent routing on live systems.

Features:
- Unique request IDs for correlation across logs
- Detailed cache hit/miss logging with cache keys and values
- Parameter values (messages, input, model_group) in logs
- Decision flow tracing (cache lookup -> fallback -> deployment selection)
- Structured logging format for easy parsing
- Configuration option to enable/disable detailed affinity tracing
- Performance timing for cache operations
- Error handling and logging for Redis failures

Environment Variables:
- LITELLM_AFFINITY_DEBUG: Set to "true" to enable detailed affinity tracing
- LITELLM_AFFINITY_LOG_CACHE_VALUES: Set to "true" to log actual cache values
"""

from typing import Optional, Dict, Any, Union, List
import asyncio
import os
import time
import logging
import json
from datetime import datetime, timezone
from contextvars import ContextVar

from litellm.integrations.custom_logger import CustomLogger
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.lowest_latency import LowestLatencyLoggingHandler
from litellm.router_strategy.lowest_tpm_rpm import LowestTPMLoggingHandler
from litellm.router_strategy.lowest_cost import LowestCostLoggingHandler
from litellm.caching.caching import DualCache
from litellm.utils import hash_messages_minimal
from litellm._logging import verbose_router_logger
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm._uuid import uuid

# Context variable for request ID propagation
_request_id_context: ContextVar[Optional[str]] = ContextVar("request_id", default=None)

# Environment-based configuration
_AFFINITY_DEBUG_ENABLED = os.getenv("LITELLM_AFFINITY_DEBUG", "").lower() == "true"
_AFFINITY_LOG_CACHE_VALUES = os.getenv("LITELLM_AFFINITY_LOG_CACHE_VALUES", "").lower() == "true"


def get_request_id() -> str:
    """Get or create a request ID for the current context."""
    request_id = _request_id_context.get()
    if request_id is None:
        request_id = str(uuid.uuid4())[:8]  # Short UUID for readability
        _request_id_context.set(request_id)
    return request_id


def set_request_id(request_id: str) -> None:
    """Set the request ID for the current context."""
    _request_id_context.set(request_id)


class AffinityTraceEvent:
    """Constants for trace events in affinity routing."""
    CACHE_LOOKUP_START = "cache_lookup_start"
    CACHE_LOOKUP_END = "cache_lookup_end"
    LOCAL_CACHE_CHECK = "local_cache_check"
    REDIS_CACHE_CHECK = "redis_cache_check"
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"
    FALLBACK_START = "fallback_start"
    FALLBACK_END = "fallback_end"
    DEPLOYMENT_SELECTED = "deployment_selected"
    DEPLOYMENT_UPDATE_START = "deployment_update_start"
    DEPLOYMENT_UPDATE_END = "deployment_update_end"
    REDIS_ERROR = "redis_error"
    HEALTHY_DEPLOYMENTS_CHECK = "healthy_deployments_check"


class AffinityTracingLogger:
    """
    Structured logging helper for affinity routing.
    
    Provides methods for creating structured log entries that can be easily
    parsed and correlated across the routing decision flow.
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or verbose_router_logger
        self.debug_enabled = _AFFINITY_DEBUG_ENABLED
    
    def _format_message(self, message: str, request_id: str) -> str:
        """Format message with request ID prefix."""
        return f"[affinity][{request_id}] {message}"
    
    def _create_trace_entry(
        self,
        event: str,
        request_id: str,
        details: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        success: bool = True,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a structured trace entry."""
        entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "event": event,
            "request_id": request_id,
            "component": "affinity_router",
            "success": success,
        }
        
        if duration_ms is not None:
            entry["duration_ms"] = round(duration_ms, 3)
        
        if details:
            entry["details"] = details
        
        if error:
            entry["error"] = error
        
        return entry
    
    def log_trace(
        self,
        event: str,
        request_id: str,
        details: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        success: bool = True,
        error: Optional[str] = None,
        level: int = logging.DEBUG,
    ) -> Dict[str, Any]:
        """
        Log a trace event with structured data.
        
        Args:
            event: The trace event type (e.g., "cache_hit", "fallback_start")
            request_id: Unique request ID for correlation
            details: Additional details about the event
            duration_ms: Duration of the operation in milliseconds
            success: Whether the operation was successful
            error: Error message if operation failed
            level: Logging level
        
        Returns:
            The structured trace entry
        """
        entry = self._create_trace_entry(
            event=event,
            request_id=request_id,
            details=details,
            duration_ms=duration_ms,
            success=success,
            error=error,
        )
        
        # Format for console/log output
        if details and _AFFINITY_LOG_CACHE_VALUES:
            details_str = json.dumps(details, indent=2, default=str)
        elif details:
            # Mask sensitive values for regular logging
            sanitized = self._sanitize_details(details)
            details_str = json.dumps(sanitized, indent=2, default=str)
        else:
            details_str = ""
        
        msg = f"{event}"
        if details_str:
            msg += f": {details_str}"
        
        if error:
            msg += f" | ERROR: {error}"
        
        if duration_ms is not None:
            msg += f" | duration_ms={duration_ms:.3f}"
        
        self.logger.log(level, self._format_message(msg, request_id))
        
        return entry
    
    def _sanitize_details(self, details: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize details for logging (mask sensitive values)."""
        sanitized = {}
        for key, value in details.items():
            if key in ("api_key", "password", "secret", "token"):
                sanitized[key] = "***REDACTED***"
            elif isinstance(value, dict):
                sanitized[key] = self._sanitize_details(value)
            elif isinstance(value, list) and len(value) > 10:
                # Truncate long lists
                sanitized[key] = value[:10] + ["..."]
            else:
                sanitized[key] = value
        return sanitized


class AffinityLoggingHandler(CustomLogger):
    """
    Affinity-based routing strategy handler with comprehensive tracing.
    
    This handler maintains an affinity cache to route similar requests
    to the same deployment, with detailed logging for debugging.
    """
    
    # Class-level tracing logger
    _tracing_logger: Optional[AffinityTracingLogger] = None
    
    @classmethod
    def get_tracing_logger(cls) -> AffinityTracingLogger:
        """Get or create the tracing logger."""
        if cls._tracing_logger is None:
            cls._tracing_logger = AffinityTracingLogger()
        return cls._tracing_logger
    
    def __init__(
        self, router_cache: DualCache, routing_args: Optional[Dict[str, Any]] = None, model_group_alias: Optional[Dict[str, Any]] = None
    ):
        self.router_cache = router_cache
        self.routing_args = routing_args or {}
        self.model_group_alias = model_group_alias or {}
        self.ttl = self.routing_args.get("ttl", 3600)
        self.enable_drop_params = self.routing_args.get("enable_drop_params", False)
        # Limit concurrent tasks to prevent "Too many open files" issue
        self.max_concurrent_tasks = self.routing_args.get("max_concurrent_tasks", 100)
        self._task_semaphore = asyncio.Semaphore(self.max_concurrent_tasks)
        # Track pending tasks for cleanup
        self._pending_tasks: set = set()
        
        # Get tracing logger
        self._trace = self.get_tracing_logger()
        
        # Initialize counters for metrics
        self._cache_hits = 0
        self._cache_misses = 0
        self._redis_errors = 0
        self._fallback_count = 0

        # Initialize fallback strategy
        fallback_strategy = self.routing_args.get("fallback_strategy", "least-busy")
        
        verbose_router_logger.debug(f"AffinityLoggingHandler.__init__ called with routing_args: {self.routing_args}")
        verbose_router_logger.debug(f"AffinityLoggingHandler TTL set to: {self.ttl}")
        verbose_router_logger.debug(f"AffinityLoggingHandler fallback_strategy set to: {fallback_strategy}")
        
        if fallback_strategy == "least-busy":
            self.fallback_logger = LeastBusyLoggingHandler(router_cache=router_cache)
        elif fallback_strategy == "latency-based-routing":
            self.fallback_logger = LowestLatencyLoggingHandler(
                router_cache=router_cache, routing_args=self.routing_args
            )
        elif fallback_strategy == "usage-based-routing":
            self.fallback_logger = LowestTPMLoggingHandler(
                router_cache=router_cache, routing_args=self.routing_args
            )
        elif fallback_strategy == "cost-based-routing":
            self.fallback_logger = LowestCostLoggingHandler(
                router_cache=router_cache, routing_args=self.routing_args
            )
        else:
            # Default to least busy if unknown
            self.fallback_logger = LeastBusyLoggingHandler(router_cache=router_cache)

        # Local cache for synchronous reads (avoids race condition with async Redis writes)
        self._local_affinity_cache: Dict[str, str] = {}

        verbose_router_logger.debug(f"AffinityLoggingHandler fallback_logger initialized: {type(self.fallback_logger)}")

    def _convert_input_to_messages(self, input_value: Any) -> Optional[List[Dict]]:
        """
        Convert input to message format for hashing.
        
        Handles:
        - String input (text completions): converts to [{"role": "user", "content": input}]
        - List of strings: converts to [{"role": "user", "content": "..."}] 
        - List of message dicts: returns as-is
        - None/missing: returns None
        """
        if input_value is None:
            return None
        
        # If it's a string, convert to message format
        if isinstance(input_value, str):
            return [{"role": "user", "content": input_value}]
        
        # If it's a list of strings, join them into a single user message
        if isinstance(input_value, list) and len(input_value) > 0 and isinstance(input_value[0], str):
            return [{"role": "user", "content": "\n".join(input_value)}]
        
        # If it's already a list of dicts (messages), return as-is
        if isinstance(input_value, list) and len(input_value) > 0 and isinstance(input_value[0], dict):
            return input_value
        
        return None

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        """
        Sync version of log_success_event for sync completions.
        Handles affinity caching update synchronously.
        
        Includes tracing for:
        - Deployment ID extraction
        - Cache update initiation
        """
        request_id = get_request_id()
        verbose_router_logger.debug(f"AffinityLoggingHandler.log_success_event called")
        
        start_time_ns = time.perf_counter_ns()
        
        try:
            # Try to get input from kwargs (supports both chat and text completions)
            input_value = kwargs.get("input")
            
            # Fallback to messages if input not present (backward compatibility)
            if input_value is None:
                input_value = kwargs.get("messages")
            
            # Also check litellm_params for messages
            if input_value is None:
                litellm_params = kwargs.get("litellm_params", {})
                input_value = litellm_params.get("messages")
            
            messages = self._convert_input_to_messages(input_value)
            verbose_router_logger.debug(f"Messages present in kwargs: {messages is not None}")
            
            # Extract deployment ID. It's usually in model_info or litellm_params
            model_info = kwargs.get("model_info", {})
            deployment_id = model_info.get("id")
            verbose_router_logger.debug(f"Deployment ID from model_info: {deployment_id}")

            if not deployment_id:
                # Fallback check
                litellm_params = kwargs.get("litellm_params", {})
                model_info = litellm_params.get("model_info", {})
                deployment_id = model_info.get("id")
                verbose_router_logger.debug(f"Deployment ID from litellm_params.model_info: {deployment_id}")

            # Extract model_group
            model_group = kwargs.get("model")
            verbose_router_logger.debug(f"Model group from kwargs: {model_group}")

            if messages and deployment_id and model_group:
                duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
                self._trace.log_trace(
                    event=AffinityTraceEvent.DEPLOYMENT_UPDATE_START,
                    request_id=request_id,
                    details={
                        "deployment_id": deployment_id,
                        "messages_count": len(messages),
                        "model_info": model_info,
                    },
                    duration_ms=duration_ms,
                )
                
                verbose_router_logger.debug(f"Updating affinity cache synchronously with deployment_id: {deployment_id}")
                run_async_function(self._update_affinity, messages, deployment_id, model_group)
            else:
                verbose_router_logger.debug(f"Not updating affinity - messages: {messages is not None}, deployment_id: {deployment_id is not None}, model_group: {model_group is not None}")
        except Exception as e:
            duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
            self._trace.log_trace(
                event=AffinityTraceEvent.REDIS_ERROR,
                request_id=request_id,
                details={"operation": "log_success_event"},
                duration_ms=duration_ms,
                success=False,
                error=str(e),
            )
            # Don't let logging errors crash the app
            verbose_router_logger.debug(f"Exception in log_success_event: {e}")
            pass

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        request_id = get_request_id()
        verbose_router_logger.debug(f"AffinityLoggingHandler.async_log_success_event called")
        
        start_time_ns = time.perf_counter_ns()
        
        try:
            # Try to get input from kwargs (supports both chat and text completions)
            input_value = kwargs.get("input")

            # Fallback to messages if input not present (backward compatibility)
            if input_value is None:
                input_value = kwargs.get("messages")

            # Also check litellm_params for messages
            if input_value is None:
                litellm_params = kwargs.get("litellm_params", {})
                input_value = litellm_params.get("messages")

            messages = self._convert_input_to_messages(input_value)
            verbose_router_logger.debug(f"Messages present in kwargs: {messages is not None}")

            # Extract deployment ID. It's usually in model_info or litellm_params
            model_info = kwargs.get("model_info", {})
            deployment_id = model_info.get("id")
            verbose_router_logger.debug(f"Deployment ID from model_info: {deployment_id}")

            if not deployment_id:
                # Fallback check
                litellm_params = kwargs.get("litellm_params", {})
                model_info = litellm_params.get("model_info", {})
                deployment_id = model_info.get("id")
                verbose_router_logger.debug(f"Deployment ID from litellm_params.model_info: {deployment_id}")

            # Extract model_group
            model_group = kwargs.get("model")
            verbose_router_logger.debug(f"Model group from kwargs: {model_group}")

            if messages and deployment_id and model_group:
                duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
                self._trace.log_trace(
                    event=AffinityTraceEvent.DEPLOYMENT_UPDATE_START,
                    request_id=request_id,
                    details={
                        "deployment_id": deployment_id,
                        "messages_count": len(messages),
                        "model_info": model_info,
                    },
                    duration_ms=duration_ms,
                )
                
                verbose_router_logger.debug(f"Creating throttled async task for _update_affinity with deployment_id: {deployment_id}")
                # Use semaphore to limit concurrent tasks and prevent "Too many open files"
                task = asyncio.create_task(self._throttled_update_affinity(messages, deployment_id, model_group))
                self._pending_tasks.add(task)
                task.add_done_callback(self._pending_tasks.discard)
            else:
                verbose_router_logger.debug(f"Not creating async task - messages: {messages is not None}, deployment_id: {deployment_id is not None}, model_group: {model_group is not None}")
        except Exception as e:
            duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
            self._trace.log_trace(
                event=AffinityTraceEvent.REDIS_ERROR,
                request_id=request_id,
                details={"operation": "async_log_success_event"},
                duration_ms=duration_ms,
                success=False,
                error=str(e),
            )
            # Don't let logging errors crash the app
            verbose_router_logger.debug(f"Exception in async_log_success_event: {e}")
            pass

    async def _throttled_update_affinity(self, messages: list, deployment_id: str, model_group: str):
        """
        Wrapped version of _update_affinity with semaphore for throttling.
        Prevents "Too many open files" by limiting concurrent Redis operations.
        """
        async with self._task_semaphore:
            await self._update_affinity(messages, deployment_id, model_group)

    async def disconnect(self):
        """
        Clean up connections and pending tasks.
        Call this during shutdown to properly close all Redis connections.
        """
        request_id = get_request_id()
        self._trace.log_trace(
            event="disconnect_start",
            request_id=request_id,
            details={"pending_tasks_count": len(self._pending_tasks)},
        )
        
        verbose_router_logger.debug("AffinityLoggingHandler.disconnect called - cleaning up pending tasks and connections")
        # Cancel pending tasks
        if self._pending_tasks:
            verbose_router_logger.debug(f"Cancelling {len(self._pending_tasks)} pending tasks")
            for task in self._pending_tasks:
                if not task.done():
                    task.cancel()
            # Wait for tasks to complete/cancel
            if self._pending_tasks:
                await asyncio.gather(*self._pending_tasks, return_exceptions=True)
            self._pending_tasks.clear()

        # Close Redis connections if available
        try:
            redis_client = self.router_cache.get_async_client()
            if redis_client:
                verbose_router_logger.debug("Closing async Redis client connection")
                await redis_client.close()
        except Exception as e:
            self._trace.log_trace(
                event="redis_close_error",
                request_id=request_id,
                error=str(e),
            )
            verbose_router_logger.debug(f"Error closing async Redis client: {e}")

        try:
            sync_redis_client = self.router_cache.get_cache_client()
            if sync_redis_client:
                verbose_router_logger.debug("Closing sync Redis client connection")
                sync_redis_client.close()
        except Exception as e:
            self._trace.log_trace(
                event="redis_close_error",
                request_id=request_id,
                error=str(e),
            )
            verbose_router_logger.debug(f"Error closing sync Redis client: {e}")

        verbose_router_logger.debug("AffinityLoggingHandler.disconnect completed")
        self._trace.log_trace(
            event="disconnect_complete",
            request_id=request_id,
            details={"pending_tasks_cleared": True},
        )

    async def _update_affinity(self, messages: list, deployment_id: str, model_group: str):
        """
        Update affinity cache with ALL message prefix hashes to match cache READ behavior.
        
        Cache READ (get_available_deployments) looks up all prefix hashes:
        - messages[:1], messages[:2], ..., messages[:N]
        
        So we must WRITE all prefix hashes to ensure cache hits work correctly.
        Uses pipeline for efficient batch writes.
        
        Includes tracing for:
        - Key generation
        - Local cache update
        - Redis pipeline execution
        - Error handling
        """
        request_id = get_request_id()
        start_time_ns = time.perf_counter_ns()
        
        self._trace.log_trace(
            event=AffinityTraceEvent.DEPLOYMENT_UPDATE_START,
            request_id=request_id,
            details={
                "deployment_id": deployment_id,
                "messages_count": len(messages),
                "ttl": self.ttl,
            },
        )
        
        try:
            verbose_router_logger.debug(f"AffinityLoggingHandler._update_affinity called with deployment_id: {deployment_id}, messages count: {len(messages)}")

            # Generate ALL prefix hashes (same as READ does)
            keys_and_values = []
            keys_generated = []
            for i in range(len(messages)):
                # Prefix includes messages 0 to i
                prefix = messages[: i + 1]
                msg_hash = hash_messages_minimal(prefix)
                key = f"{model_group}:{msg_hash}"
                keys_and_values.append((key, deployment_id))
                keys_generated.append(key)
                verbose_router_logger.debug(f"Generated prefix hash {i+1}/{len(messages)}: {key}")

            # Immediately update local cache synchronously (before async Redis write)
            # This prevents race condition where Redis write hasn't completed yet
            for key, value in keys_and_values:
                self._local_affinity_cache[key] = deployment_id
            verbose_router_logger.debug(f"Updated local affinity cache with {len(keys_and_values)} entries")
            
            duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
            self._trace.log_trace(
                event="local_cache_updated",
                request_id=request_id,
                details={
                    "keys_count": len(keys_and_values),
                    "keys": keys_generated[:5] if not _AFFINITY_LOG_CACHE_VALUES else keys_generated,  # Limit keys in logs
                    "deployment_id": deployment_id,
                },
                duration_ms=duration_ms,
            )

            verbose_router_logger.debug(f"Setting {len(keys_and_values)} cache entries with TTL: {self.ttl}")

            # Use Redis pipeline for efficient batch write
            redis_client = self.router_cache.get_async_client()
            
            redis_start_ns = time.perf_counter_ns()
            
            if redis_client:
                try:
                    async with redis_client.pipeline(transaction=False) as pipe:
                        for key, value in keys_and_values:
                            pipe.set(key, value, ex=self.ttl)
                        results = await pipe.execute()
                        
                        redis_duration_ms = (time.perf_counter_ns() - redis_start_ns) / 1_000_000
                        
                        verbose_router_logger.debug(f"Cache pipeline execution completed, results: {results}")
                        
                        duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
                        self._trace.log_trace(
                            event=AffinityTraceEvent.DEPLOYMENT_UPDATE_END,
                            request_id=request_id,
                            details={
                                "keys_count": len(keys_and_values),
                                "redis_results": results,
                                "redis_duration_ms": round(redis_duration_ms, 3),
                            },
                            duration_ms=duration_ms,
                        )
                except Exception as redis_error:
                    self._redis_errors += 1
                    redis_duration_ms = (time.perf_counter_ns() - redis_start_ns) / 1_000_000
                    
                    self._trace.log_trace(
                        event=AffinityTraceEvent.REDIS_ERROR,
                        request_id=request_id,
                        details={
                            "operation": "redis_pipeline_execute",
                            "keys_count": len(keys_and_values),
                        },
                        duration_ms=redis_duration_ms,
                        success=False,
                        error=str(redis_error),
                    )
                    verbose_router_logger.debug(f"Redis error in _update_affinity: {redis_error}")
                    # Continue with local cache only
            else:
                # Fallback to individual set_cache calls (less efficient)
                verbose_router_logger.debug("No async Redis client available, using individual set_cache calls")
                
                set_results = []
                for key, value in keys_and_values:
                    result = self.router_cache.set_cache(key=key, value=value, ttl=self.ttl)
                    set_results.append({"key": key, "result": result})
                
                duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
                self._trace.log_trace(
                    event=AffinityTraceEvent.DEPLOYMENT_UPDATE_END,
                    request_id=request_id,
                    details={
                        "keys_count": len(keys_and_values),
                        "set_results": set_results,
                        "fallback": "individual_set_cache",
                    },
                    duration_ms=duration_ms,
                )
                verbose_router_logger.debug(f"Cache set results: {set_results}")

        except Exception as e:
            duration_ms = (time.perf_counter_ns() - start_time_ns) / 1_000_000
            self._trace.log_trace(
                event=AffinityTraceEvent.REDIS_ERROR,
                request_id=request_id,
                details={"operation": "_update_affinity"},
                duration_ms=duration_ms,
                success=False,
                error=str(e),
            )
            verbose_router_logger.debug(f"Exception in _update_affinity: {e}")
            pass

    def check_redis_status(self):
        """
        Helper method to check Redis status and log connection information
        """
        request_id = get_request_id()
        
        self._trace.log_trace(
            event="check_redis_status",
            request_id=request_id,
        )
        
        try:
            verbose_router_logger.debug("Checking Redis status...")
            redis_client = self.router_cache.get_async_client()
            sync_redis_client = self.router_cache.get_cache_client()
            
            async_client_available = redis_client is not None
            sync_client_available = sync_redis_client is not None
            
            verbose_router_logger.debug(f"Async Redis client available: {async_client_available}")
            verbose_router_logger.debug(f"Sync Redis client available: {sync_client_available}")
            
            self._trace.log_trace(
                event="redis_status_checked",
                request_id=request_id,
                details={
                    "async_client_available": async_client_available,
                    "sync_client_available": sync_client_available,
                },
            )
            
            if redis_client:
                # Try to get Redis info
                try:
                    # This might not work depending on the Redis client implementation
                    # but let's try to get some basic info
                    verbose_router_logger.debug("Redis client connection appears to be available")
                except Exception as e:
                    verbose_router_logger.debug(f"Could not get Redis info: {e}")
            
            return async_client_available or sync_client_available
        except Exception as e:
            self._trace.log_trace(
                event=AffinityTraceEvent.REDIS_ERROR,
                request_id=request_id,
                error=str(e),
            )
            verbose_router_logger.debug(f"Exception in check_redis_status: {e}")
            return False

    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: list,
        messages: Optional[list] = None,
        input: Optional[Union[str, List]] = None,
        request_id: Optional[str] = None,
    ):
        """
        Async version of get_available_deployments (to match existing tests)

        Args:
            model_group: The model group to get deployments for
            healthy_deployments: List of healthy deployments
            messages: Optional list of messages (used for chat completions)
            input: Optional input (used for embeddings, text completions, etc.)
            request_id: Optional request ID for tracing (auto-generated if not provided)
        
        Returns:
            The selected deployment or None
        """
        # Use provided request_id or generate one
        if request_id is None:
            request_id = get_request_id()



        overall_start_ns = time.perf_counter_ns()
        
        self._trace.log_trace(
            event=AffinityTraceEvent.CACHE_LOOKUP_START,
            request_id=request_id,
            details={
                "model_group": model_group,
                "healthy_deployments_count": len(healthy_deployments),
                "messages_count": len(messages) if messages else 0,
                "input_provided": input is not None,
            },
        )

        verbose_router_logger.debug(f"AffinityLoggingHandler.get_available_deployments called for model_group: {model_group}")
        verbose_router_logger.debug(f"Messages provided: {messages is not None}")
        verbose_router_logger.debug(f"Input provided: {input is not None}")

        # Convert input to messages if messages not provided
        if messages is None and input is not None:
            messages = self._convert_input_to_messages(input)
            verbose_router_logger.debug(f"Converted input to messages: {messages is not None}")

        if not messages:
            verbose_router_logger.debug("No messages provided, falling back to fallback strategy")

            self._trace.log_trace(
                event=AffinityTraceEvent.CACHE_MISS,
                request_id=request_id,
                details={"reason": "no_messages"},
            )

            fallback_start_ns = time.perf_counter_ns()

            if hasattr(self.fallback_logger, "async_get_available_deployments"):
                result = await self.fallback_logger.async_get_available_deployments(
                    model_group, healthy_deployments
                )
            else:
                result = self.fallback_logger.get_available_deployments(
                    model_group, healthy_deployments
                )

            fallback_duration_ms = (time.perf_counter_ns() - fallback_start_ns) / 1_000_000

            self._trace.log_trace(
                event=AffinityTraceEvent.FALLBACK_END,
                request_id=request_id,
                details={
                    "reason": "no_messages",
                    "fallback_strategy": type(self.fallback_logger).__name__,
                },
                duration_ms=fallback_duration_ms,
            )

            verbose_router_logger.debug(f"Fallback strategy returned deployment: {result}")
            return result

        # Single deployment optimization: if only one healthy deployment, return it directly
        if len(healthy_deployments) == 1:
            verbose_router_logger.debug("Only one healthy deployment, returning it directly")
            self._trace.log_trace(
                event=AffinityTraceEvent.DEPLOYMENT_SELECTED,
                request_id=request_id,
                details={
                    "deployment_id": healthy_deployments[0].get("model_info", {}).get("id"),
                    "selection_reason": "single_deployment",
                    "model_group": model_group,
                },
                duration_ms=0,
            )
            return healthy_deployments[0]

        verbose_router_logger.debug(f"Processing {len(messages)} messages for affinity lookup")
        verbose_router_logger.debug(f"Healthy deployments count: {len(healthy_deployments)}")
        deployment_ids = [d.get("model_info", {}).get("id") or d.get("litellm_params", {}).get("model_info", {}).get("id") for d in healthy_deployments]
        verbose_router_logger.debug(f"Healthy deployment IDs: {deployment_ids}")

        try:
            # 1. Generate keys for all prefixes
            keys = []
            key_details = []
            for i in range(len(messages)):
                # Prefix includes messages 0 to i
                prefix = messages[: i + 1]
                msg_hash = hash_messages_minimal(prefix)
                key = f"{model_group}:{msg_hash}"
                keys.append(key)
                key_details.append({
                    "prefix_length": i + 1,
                    "hash": msg_hash,
                    "key": key,
                })
                verbose_router_logger.debug(f"Generated key for prefix {i+1}: {keys[-1]}")

            duration_ms = (time.perf_counter_ns() - overall_start_ns) / 1_000_000
            self._trace.log_trace(
                event="keys_generated",
                request_id=request_id,
                details={
                    "total_prefixes": len(keys),
                    "model_group": model_group,
                },
                duration_ms=duration_ms,
            )

            # 1.5 Check local cache FIRST before Redis (avoids race condition)
            # Check in reverse for Longest Prefix Match
            local_cache_start_ns = time.perf_counter_ns()
            local_cache_hits = []
            
            self._trace.log_trace(
                event=AffinityTraceEvent.LOCAL_CACHE_CHECK,
                request_id=request_id,
                details={"checking_keys": len(keys)},
            )
            
            for i in range(len(keys) - 1, -1, -1):
                key = keys[i]
                if key in self._local_affinity_cache:
                    deployment_id = self._local_affinity_cache[key]
                    local_cache_hits.append({
                        "key": key,
                        "prefix_length": i + 1,
                        "deployment_id": deployment_id,
                    })
                    verbose_router_logger.debug(f"Local cache hit for key: {key}, deployment_id: {deployment_id}")
                    
                    # Validate health
                    deployment_found = False
                    for deployment in healthy_deployments:
                        d_id = deployment.get("model_info", {}).get(
                            "id"
                        ) or deployment.get("litellm_params", {}).get(
                            "model_info", {}
                        ).get(
                            "id"
                        )
                        if d_id == deployment_id:
                            deployment_found = True
                            local_cache_duration_ms = (time.perf_counter_ns() - local_cache_start_ns) / 1_000_000
                            overall_duration_ms = (time.perf_counter_ns() - overall_start_ns) / 1_000_000

                            self._cache_hits += 1

                            self._trace.log_trace(
                                event=AffinityTraceEvent.CACHE_HIT,
                                request_id=request_id,
                                details={
                                    "cache_type": "local",
                                    "key": key,
                                    "prefix_length": i + 1,
                                    "deployment_id": deployment_id,
                                    "local_cache_hits_found": local_cache_hits,
                                },
                                duration_ms=local_cache_duration_ms,
                            )
                            verbose_router_logger.debug(f"Local cache hit validated for deployment_id: {deployment_id}")

                            self._trace.log_trace(
                                event=AffinityTraceEvent.DEPLOYMENT_SELECTED,
                                request_id=request_id,
                                details={
                                    "deployment_id": deployment_id,
                                    "selection_reason": "local_cache_hit",
                                    "model_group": model_group,
                                },
                                duration_ms=overall_duration_ms,
                            )
                            return deployment
                    # If deployment not found in healthy deployments, invalidate cache
                    if not deployment_found:
                        verbose_router_logger.debug(f"Invalidating unhealthy deployment {deployment_id} from local cache for key: {key}")
                        del self._local_affinity_cache[key]
            
            local_cache_duration_ms = (time.perf_counter_ns() - local_cache_start_ns) / 1_000_000
            self._trace.log_trace(
                event="local_cache_check_complete",
                request_id=request_id,
                details={
                    "hits_found": len(local_cache_hits),
                    "all_hits": local_cache_hits if _AFFINITY_LOG_CACHE_VALUES else len(local_cache_hits),
                },
                duration_ms=local_cache_duration_ms,
            )
            verbose_router_logger.debug(f"Deployment {local_cache_hits[-1]['deployment_id'] if local_cache_hits else 'none'} from local cache not in healthy deployments")

            # 3. Fetch from Redis
            redis_client = self.router_cache.get_async_client()
            verbose_router_logger.debug(f"Redis client available: {redis_client is not None}")

            if not redis_client:
                verbose_router_logger.debug("No Redis client available, falling back to fallback strategy")
                
                self._trace.log_trace(
                    event=AffinityTraceEvent.CACHE_MISS,
                    request_id=request_id,
                    details={"reason": "no_redis_client"},
                )
                
                fallback_start_ns = time.perf_counter_ns()
                
                if hasattr(self.fallback_logger, "async_get_available_deployments"):
                    result = await self.fallback_logger.async_get_available_deployments(
                        model_group, healthy_deployments
                    )
                else:
                    result = self.fallback_logger.get_available_deployments(
                        model_group, healthy_deployments
                    )
                
                fallback_duration_ms = (time.perf_counter_ns() - fallback_start_ns) / 1_000_000
                self._fallback_count += 1
                
                self._trace.log_trace(
                    event=AffinityTraceEvent.FALLBACK_END,
                    request_id=request_id,
                    details={
                        "reason": "no_redis_client",
                        "fallback_strategy": type(self.fallback_logger).__name__,
                    },
                    duration_ms=fallback_duration_ms,
                )
                verbose_router_logger.debug(f"Fallback strategy returned deployment: {result}")
                return result

            verbose_router_logger.debug(f"Executing Redis pipeline for {len(keys)} keys")
            
            redis_start_ns = time.perf_counter_ns()
            
            try:
                async with redis_client.pipeline(transaction=False) as pipe:
                    for key in keys:
                        pipe.get(key)
                    results = await pipe.execute()
                    
                    redis_duration_ms = (time.perf_counter_ns() - redis_start_ns) / 1_000_000
                    verbose_router_logger.debug(f"Redis pipeline execution completed, results: {results}")

                    # 4. Check results in reverse (Longest Prefix Match)
                    # results corresponds to keys [0..N]
                    # We want to check N, N-1, ... 0
                    verbose_router_logger.debug(f"Checking cache results for {len(results)} prefixes")
                    
                    cache_results = []
                    for i in range(len(results) - 1, -1, -1):
                        deployment_id = results[i]
                        cache_results.append({
                            "key_index": i,
                            "key": keys[i],
                            "result": deployment_id.decode("utf-8") if isinstance(deployment_id, bytes) else deployment_id,
                        })
                        verbose_router_logger.debug(f"Checking prefix {i+1}, cache result: {deployment_id}")
                        
                        if deployment_id:
                            # 4. Validate health
                            # deployment_id is bytes or str depending on client
                            if isinstance(deployment_id, bytes):
                                deployment_id_str = deployment_id.decode("utf-8")
                            else:
                                deployment_id_str = deployment_id

                            deployment_found = False
                            for deployment in healthy_deployments:
                                d_id = deployment.get("model_info", {}).get(
                                    "id"
                                ) or deployment.get("litellm_params", {}).get(
                                    "model_info", {}
                                ).get(
                                    "id"
                                )
                                if d_id == deployment_id_str:
                                    deployment_found = True
                                    self._cache_hits += 1

                                    self._trace.log_trace(
                                        event=AffinityTraceEvent.CACHE_HIT,
                                        request_id=request_id,
                                        details={
                                            "cache_type": "redis",
                                            "key": keys[i],
                                            "prefix_length": i + 1,
                                            "deployment_id": deployment_id_str,
                                            "all_cache_results": cache_results if _AFFINITY_LOG_CACHE_VALUES else None,
                                        },
                                        duration_ms=redis_duration_ms,
                                    )
                                    verbose_router_logger.debug(f"Cache hit found for deployment_id: {deployment_id_str}")

                                    overall_duration_ms = (time.perf_counter_ns() - overall_start_ns) / 1_000_000

                                    self._trace.log_trace(
                                        event=AffinityTraceEvent.DEPLOYMENT_SELECTED,
                                        request_id=request_id,
                                        details={
                                            "deployment_id": deployment_id_str,
                                            "selection_reason": "redis_cache_hit",
                                            "model_group": model_group,
                                            "prefix_length": i + 1,
                                        },
                                        duration_ms=overall_duration_ms,
                                    )
                                    return deployment
                            # If deployment not found in healthy deployments, invalidate Redis cache
                            if not deployment_found:
                                verbose_router_logger.debug(f"Invalidating unhealthy deployment {deployment_id_str} from Redis cache for key: {keys[i]}")
                                await redis_client.delete(keys[i])
                            verbose_router_logger.debug(f"Deployment {deployment_id_str} not found in healthy deployments")
                
                self._trace.log_trace(
                    event="redis_cache_check_complete",
                    request_id=request_id,
                    details={
                        "cache_hits_found": len(cache_results),
                        "all_results": cache_results if _AFFINITY_LOG_CACHE_VALUES else None,
                    },
                    duration_ms=redis_duration_ms,
                )
                
            except Exception as redis_error:
                self._redis_errors += 1
                redis_duration_ms = (time.perf_counter_ns() - redis_start_ns) / 1_000_000
                
                self._trace.log_trace(
                    event=AffinityTraceEvent.REDIS_ERROR,
                    request_id=request_id,
                    details={
                        "operation": "redis_pipeline_execute",
                        "keys_count": len(keys),
                    },
                    duration_ms=redis_duration_ms,
                    success=False,
                    error=str(redis_error),
                )
                
                # Fall through to fallback on Redis error
                self._cache_misses += 1
                verbose_router_logger.debug(f"Redis error in get_available_deployments: {redis_error}")
                
        except Exception as e:
            duration_ms = (time.perf_counter_ns() - overall_start_ns) / 1_000_000
            self._trace.log_trace(
                event=AffinityTraceEvent.REDIS_ERROR,
                request_id=request_id,
                details={"operation": "get_available_deployments"},
                duration_ms=duration_ms,
                success=False,
                error=str(e),
            )
            verbose_router_logger.debug(f"Exception in affinity lookup: {e}")
            pass

        # 5. Fallback to the configured strategy
        self._cache_misses += 1
        self._fallback_count += 1
        
        verbose_router_logger.debug("No cache hit found, falling back to fallback strategy")
        
        fallback_start_ns = time.perf_counter_ns()
        
        if hasattr(self.fallback_logger, "async_get_available_deployments"):
            result = await self.fallback_logger.async_get_available_deployments(
                model_group, healthy_deployments
            )
        else:
            result = self.fallback_logger.get_available_deployments(
                model_group, healthy_deployments
            )
        
        fallback_duration_ms = (time.perf_counter_ns() - fallback_start_ns) / 1_000_000
        overall_duration_ms = (time.perf_counter_ns() - overall_start_ns) / 1_000_000
        
        self._trace.log_trace(
            event=AffinityTraceEvent.FALLBACK_END,
            request_id=request_id,
            details={
                "reason": "cache_miss",
                "fallback_strategy": type(self.fallback_logger).__name__,
            },
            duration_ms=fallback_duration_ms,
        )
        
        self._trace.log_trace(
            event=AffinityTraceEvent.DEPLOYMENT_SELECTED,
            request_id=request_id,
            details={
                "deployment_id": (
                    result.get("model_info", {}).get("id") 
                    if result and isinstance(result, dict) else str(result)
                ),
                "selection_reason": "fallback",
                "model_group": model_group,
            },
            duration_ms=overall_duration_ms,
        )
        
        verbose_router_logger.debug(f"Fallback strategy returned deployment: {result}")
        return result

    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: list,
        messages: Optional[list] = None,
        input: Optional[Union[str, List]] = None,
        request_id: Optional[str] = None,
    ):
        """
        Async version of get_available_deployments (for consistency with other strategies)

        Args:
            model_group: The model group to get deployments for
            healthy_deployments: List of healthy deployments
            messages: Optional list of messages (used for chat completions)
            input: Optional input (used for embeddings, text completions, etc.)
            request_id: Optional request ID for tracing (auto-generated if not provided)
        
        Returns:
            The selected deployment or None
        """
        return await self.async_get_available_deployments(
            model_group=model_group,
            healthy_deployments=healthy_deployments,
            messages=messages,
            input=input,
            request_id=request_id,
        )

    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: list,
        messages: Optional[list] = None,
        input: Optional[Union[str, List]] = None,
        request_id: Optional[str] = None,
    ):
        """
        Sync version of get_available_deployments that uses run_async_function to call the async version

        Args:
            model_group: The model group to get deployments for
            healthy_deployments: List of healthy deployments
            messages: Optional list of messages (used for chat completions)
            input: Optional input (used for embeddings, text completions, etc.)
            request_id: Optional request ID for tracing (auto-generated if not provided)
        
        Returns:
            The selected deployment or None
        """
        # Use provided request_id or generate one
        if request_id is None:
            request_id = get_request_id()



        verbose_router_logger.debug(f"AffinityLoggingHandler.sync_get_available_deployments called for model_group: {model_group}")
        verbose_router_logger.debug(f"Messages provided: {messages is not None}")
        verbose_router_logger.debug(f"Input provided: {input is not None}")

        # Convert input to messages if messages not provided
        if messages is None and input is not None:
            messages = self._convert_input_to_messages(input)
            verbose_router_logger.debug(f"Converted input to messages: {messages is not None}")

        if not messages:
            verbose_router_logger.debug("No messages provided, falling back to fallback strategy")
            result = self.fallback_logger.get_available_deployments(
                model_group, healthy_deployments
            )
            verbose_router_logger.debug(f"Fallback strategy returned deployment: {result}")
            return result

        # Single deployment optimization: if only one healthy deployment, return it directly
        if len(healthy_deployments) == 1:
            verbose_router_logger.debug("Only one healthy deployment, returning it directly")
            return healthy_deployments[0]

        try:
            verbose_router_logger.debug(f"Calling run_async_function for sync affinity lookup")
            result = run_async_function(
                self.async_get_available_deployments,
                model_group=model_group,
                healthy_deployments=healthy_deployments,
                messages=messages,
                input=input,
                request_id=request_id,
            )
            verbose_router_logger.debug(f"run_async_function returned deployment: {result}")
            return result
        except Exception as e:
            verbose_router_logger.debug(f"Exception in sync affinity lookup: {e}")
            # Fallback to the configured strategy
            verbose_router_logger.debug("Exception occurred, falling back to fallback strategy")
            result = self.fallback_logger.get_available_deployments(
                model_group, healthy_deployments
            )
            verbose_router_logger.debug(f"Fallback strategy returned deployment: {result}")
            return result

    def get_metrics(self) -> Dict[str, int]:
        """
        Get affinity routing metrics.
        
        Returns:
            Dict containing cache_hits, cache_misses, redis_errors, and fallback_count
        """
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "redis_errors": self._redis_errors,
            "fallback_count": self._fallback_count,
        }

    def reset_metrics(self) -> None:
        """Reset all metrics counters."""
        self._cache_hits = 0
        self._cache_misses = 0
        self._redis_errors = 0
        self._fallback_count = 0


# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you ! We ❤️ you! - Krrish & Ishaan
