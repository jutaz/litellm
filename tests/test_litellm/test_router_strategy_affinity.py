import asyncio
import os
import sys
import time
from unittest.mock import MagicMock, patch, AsyncMock, ANY

import pytest

sys.path.insert(
    0, os.path.abspath("../..")
)  # Adds the parent directory to the system path

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.router_strategy.affinity import AffinityLoggingHandler
from litellm.types.router import RoutingStrategy


class TestAffinityRouting:
    """Test suite for affinity-based routing strategy."""

    def setup_method(self):
        """Set up test fixtures."""
        self.test_cache = DualCache()
        self.routing_args = {"ttl": 3600, "fallback_strategy": "least-busy"}

    def test_affinity_handler_initialization(self):
        """Test that AffinityLoggingHandler initializes correctly."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args,
            model_group_alias={}
        )
        assert handler.router_cache == self.test_cache
        assert handler.routing_args == self.routing_args
        assert handler.model_group_alias == {}
        assert handler.ttl == 3600

    def test_affinity_handler_initialization_with_alias(self):
        """Test that AffinityLoggingHandler initializes with model group alias."""
        model_group_alias = {"planner": ["deployment1", "deployment2"]}
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args,
            model_group_alias=model_group_alias
        )
        assert handler.model_group_alias == model_group_alias

    def test_convert_input_to_messages_text(self):
        """Test converting string input to messages format."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )
        messages = handler._convert_input_to_messages("Hello world")
        expected = [{"role": "user", "content": "Hello world"}]
        assert messages == expected

    def test_convert_input_to_messages_list_strings(self):
        """Test converting list of strings to messages format."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )
        messages = handler._convert_input_to_messages(["Hello", "world"])
        expected = [{"role": "user", "content": "Hello\nworld"}]
        assert messages == expected

    def test_convert_input_to_messages_list_dicts(self):
        """Test that list of dicts is returned as-is."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )
        input_messages = [{"role": "user", "content": "Hello"}]
        messages = handler._convert_input_to_messages(input_messages)
        assert messages == input_messages

    def test_convert_input_to_messages_none(self):
        """Test that None input returns None."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )
        messages = handler._convert_input_to_messages(None)
        assert messages is None

    @pytest.mark.asyncio
    async def test_basic_affinity_routing_same_deployment(self):
        """Test that requests with same messages route to same deployment."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )

        messages = [{"role": "user", "content": "Hello world"}]
        healthy_deployments = [
            {"model_info": {"id": "dep1"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
            {"model_info": {"id": "dep2"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
        ]

        # First request - should fall back to least-busy
        deployment1 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        # Simulate successful completion to cache the affinity
        kwargs = {
            "model": "test-model",
            "messages": messages,
            "model_info": {"id": deployment1["model_info"]["id"]},
            "litellm_params": {"model_info": {"id": deployment1["model_info"]["id"]}}
        }
        await handler.async_log_success_event(kwargs, None, time.time(), time.time())

        # Second request with same messages - should get cached deployment
        deployment2 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        assert deployment1["model_info"]["id"] == deployment2["model_info"]["id"]

    def test_single_deployment_optimization(self):
        """Test that affinity routing returns None quickly for single deployment."""
        from litellm.router_strategy.affinity import AffinityLoggingHandler
        from litellm.caching.caching import DualCache

        cache = DualCache()
        cache.get_async_client = MagicMock(return_value=None)
        handler = AffinityLoggingHandler(
            router_cache=cache,
            routing_args={"ttl": 3600, "fallback_strategy": "least-busy"},
            model_group_alias={}
        )

        # Mock fallback logger
        handler.fallback_logger = MagicMock()

        # Single deployment
        healthy_deployments = [
            {
                "model_info": {"id": "dep1"},
                "litellm_params": {"model": "gpt-3.5-turbo"}
            }
        ]

        messages = [{"role": "user", "content": "Hello"}]

        result = handler.get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        # Should return the single deployment directly
        assert result == healthy_deployments[0]
        # Fallback should not be called
        handler.fallback_logger.get_available_deployments.assert_not_called()

    def test_unhealthy_preferred_deployment_fallback(self):
        """Test fallback when preferred deployment becomes unhealthy."""
        from litellm.router_strategy.affinity import AffinityLoggingHandler
        from litellm.caching.caching import DualCache

        cache = DualCache()
        handler = AffinityLoggingHandler(
            router_cache=cache,
            routing_args={"ttl": 3600, "fallback_strategy": "least-busy"},
            model_group_alias={}
        )

        # Mock fallback logger
        handler.fallback_logger = MagicMock()
        del handler.fallback_logger.async_get_available_deployments
        handler.fallback_logger.get_available_deployments = MagicMock(return_value={"model_info": {"id": "fallback_dep"}})

        # Setup cache with preferred deployment
        model_group = "test-model"
        messages = [{"role": "user", "content": "Hello"}]
        prefix = messages[:1]
        from litellm.utils import hash_messages_minimal
        msg_hash = hash_messages_minimal(prefix)
        key = f"{model_group}:{msg_hash}"
        handler._local_affinity_cache[key] = "unhealthy_dep"  # This deployment is not in healthy list

        # Healthy deployments without the cached one
        healthy_deployments = [
            {
                "model_info": {"id": "healthy_dep"},
                "litellm_params": {"model": "gpt-3.5-turbo"}
            },
            {
                "model_info": {"id": "another_dep"},
                "litellm_params": {"model": "gpt-3.5-turbo"}
            }
        ]

        result = handler.get_available_deployments(
            model_group=model_group,
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        # Should fallback since cached deployment is unhealthy
        assert result == {"model_info": {"id": "fallback_dep"}}

    def test_redis_connection_errors_graceful_fallback(self):
        """Test graceful fallback on Redis connection errors."""
        from litellm.router_strategy.affinity import AffinityLoggingHandler
        from litellm.caching.caching import DualCache

        cache = DualCache()
        handler = AffinityLoggingHandler(
            router_cache=cache,
            routing_args={"ttl": 3600, "fallback_strategy": "least-busy"},
            model_group_alias={}
        )

        # Mock Redis client to raise error
        mock_client = MagicMock()
        mock_client.pipeline.side_effect = Exception("Redis connection error")
        cache.get_async_client = MagicMock(return_value=mock_client)

        # Mock fallback logger
        handler.fallback_logger = MagicMock()
        del handler.fallback_logger.async_get_available_deployments
        handler.fallback_logger.get_available_deployments = MagicMock(return_value={"model_info": {"id": "fallback_dep"}})

        healthy_deployments = [
            {
                "model_info": {"id": "dep1"},
                "litellm_params": {"model": "gpt-3.5-turbo"}
            },
            {
                "model_info": {"id": "dep2"},
                "litellm_params": {"model": "gpt-3.5-turbo"}
            }
        ]

        messages = [{"role": "user", "content": "Hello"}]

        result = handler.get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        # Should fallback on Redis error
        assert result == {"model_info": {"id": "fallback_dep"}}

    def test_message_hashing_consistency(self):
        """Test that message hashing ignores irrelevant fields."""
        from litellm.utils import hash_messages_minimal

        # Base message
        msg1 = {"role": "user", "content": "Hello"}

        # Message with extra fields
        msg2 = {"role": "user", "content": "Hello", "timestamp": "2023-01-01", "tool_calls": []}

        # Different content
        msg3 = {"role": "user", "content": "Goodbye"}

        hash1 = hash_messages_minimal([msg1])
        hash2 = hash_messages_minimal([msg2])
        hash3 = hash_messages_minimal([msg3])

        # Same role/content should hash the same
        assert hash1 == hash2
        # Different content should hash differently
        assert hash1 != hash3

    @pytest.mark.asyncio
    async def test_prefix_matching_longer_conversation(self):
        """Test that subset messages match longer conversation prefix."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )

        # Long conversation
        long_messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"}
        ]

        # Short conversation (prefix of long)
        short_messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"}
        ]

        healthy_deployments = [
            {"model_info": {"id": "dep1"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
            {"model_info": {"id": "dep2"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
        ]

        # First, cache the long conversation
        deployment1 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=long_messages
        )

        # Simulate success
        kwargs = {
            "model": "test-model",
            "messages": long_messages,
            "model_info": {"id": deployment1["model_info"]["id"]},
            "litellm_params": {"model_info": {"id": deployment1["model_info"]["id"]}}
        }
        await handler.async_log_success_event(kwargs, None, time.time(), time.time())

        # Now request with shorter prefix - should match
        deployment2 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=short_messages
        )

        assert deployment1["model_info"]["id"] == deployment2["model_info"]["id"]

    @pytest.mark.asyncio
    async def test_fallback_when_no_cache_hit(self):
        """Test that fallback strategy is used when no cache hit."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )

        messages = [{"role": "user", "content": "Unique message"}]
        healthy_deployments = [
            {"model_info": {"id": "dep1"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
            {"model_info": {"id": "dep2"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
        ]

        # Mock the fallback logger
        handler.fallback_logger = MagicMock()
        handler.fallback_logger.async_get_available_deployments = AsyncMock(return_value=healthy_deployments[0])

        deployment = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        # Should call fallback since no cache hit
        handler.fallback_logger.async_get_available_deployments.assert_called_once()

    @pytest.mark.asyncio
    async def test_multi_deployment_consistency(self):
        """Test affinity routing with multiple deployments for same model."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )

        messages = [{"role": "user", "content": "Test message"}]
        healthy_deployments = [
            {"model_info": {"id": "dep1"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
            {"model_info": {"id": "dep2"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
            {"model_info": {"id": "dep3"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
        ]

        # First request
        deployment1 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        # Cache it
        kwargs = {
            "model": "test-model",
            "messages": messages,
            "model_info": {"id": deployment1["model_info"]["id"]},
            "litellm_params": {"model_info": {"id": deployment1["model_info"]["id"]}}
        }
        await handler.async_log_success_event(kwargs, None, time.time(), time.time())

        # Second request - should get same deployment
        deployment2 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=messages
        )

        assert deployment1["model_info"]["id"] == deployment2["model_info"]["id"]

        # Third request with different messages - should fall back
        new_messages = [{"role": "user", "content": "Different message"}]
        handler.fallback_logger = MagicMock()
        handler.fallback_logger.async_get_available_deployments = AsyncMock(return_value=healthy_deployments[1])

        deployment3 = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=new_messages
        )

        handler.fallback_logger.async_get_available_deployments.assert_called_once()

    @pytest.mark.asyncio
    async def test_empty_messages_fallback(self):
        """Test that empty messages trigger fallback."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )

        healthy_deployments = [
            {"model_info": {"id": "dep1"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
        ]

        # Mock fallback
        handler.fallback_logger = MagicMock()
        handler.fallback_logger.async_get_available_deployments = AsyncMock(return_value=healthy_deployments[0])

        deployment = await handler.async_get_available_deployments(
            model_group="test-model",
            healthy_deployments=healthy_deployments,
            messages=None
        )

        handler.fallback_logger.async_get_available_deployments.assert_called_once()

    def test_get_available_deployments(self):
        """Test sync version delegates to async."""
        handler = AffinityLoggingHandler(
            router_cache=self.test_cache,
            routing_args=self.routing_args
        )

        messages = [{"role": "user", "content": "Test"}]
        healthy_deployments = [
            {"model_info": {"id": "dep1"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
            {"model_info": {"id": "dep2"}, "litellm_params": {"model": "gpt-3.5-turbo"}},
        ]

        # Mock the async method
        with patch.object(handler, 'async_get_available_deployments', new_callable=AsyncMock) as mock_async:
            mock_async.return_value = healthy_deployments[0]

            result = handler.get_available_deployments(
                model_group="test-model",
                healthy_deployments=healthy_deployments,
                messages=messages
            )

            mock_async.assert_called_once_with(
                model_group="test-model",
                healthy_deployments=healthy_deployments,
                messages=messages,
                input=None,
                request_id=ANY
            )


class TestRouterIntegration:
    """Test affinity routing integration with Router class."""

    @pytest.mark.asyncio
    async def test_router_with_affinity_strategy(self):
        """Test that Router initializes and uses affinity strategy."""
        model_list = [
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "fake-key",
                },
                "model_info": {"id": "dep1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "fake-key",
                },
                "model_info": {"id": "dep2"},
            },
        ]

        router = Router(
            model_list=model_list,
            routing_strategy="affinity",
            set_verbose=False,
        )

        assert router.routing_strategy == "affinity"
        assert router.affinity_logger is not None
        assert isinstance(router.affinity_logger, AffinityLoggingHandler)

    @pytest.mark.asyncio
    async def test_router_affinity_enum(self):
        """Test that Router accepts RoutingStrategy.AFFINITY enum."""
        model_list = [
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "fake-key",
                },
                "model_info": {"id": "dep1"},
            },
        ]

        router = Router(
            model_list=model_list,
            routing_strategy=RoutingStrategy.AFFINITY,
            set_verbose=False,
        )

        assert router.routing_strategy == "affinity"
        assert router.affinity_logger is not None

    @pytest.mark.asyncio
    async def test_router_affinity_deployment_selection(self):
        """Test end-to-end affinity routing through Router."""
        model_list = [
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "fake-key",
                },
                "model_info": {"id": "dep1"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "fake-key",
                },
                "model_info": {"id": "dep2"},
            },
        ]

        router = Router(
            model_list=model_list,
            routing_strategy="affinity",
            set_verbose=False,
        )

        messages = [{"role": "user", "content": "Test message"}]

        # First deployment selection
        deployment1 = await router.async_get_available_deployment(
            model="test-model",
            messages=messages,
            request_kwargs={}
        )

        # Simulate completion to cache affinity
        # Note: In real usage, this would be done by the completion callback
        await router.affinity_logger.async_log_success_event(
            kwargs={
                "model": "test-model",
                "messages": messages,
                "model_info": {"id": deployment1["model_info"]["id"]},
                "litellm_params": {"model_info": {"id": deployment1["model_info"]["id"]}}
            },
            response_obj=None,
            start_time=time.time(),
            end_time=time.time()
        )

        # Second deployment selection with same messages
        deployment2 = await router.async_get_available_deployment(
            model="test-model",
            messages=messages,
            request_kwargs={}
        )

        assert deployment1["model_info"]["id"] == deployment2["model_info"]["id"]