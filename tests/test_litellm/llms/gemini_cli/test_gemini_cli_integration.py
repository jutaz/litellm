"""Integration tests for Gemini CLI provider.

Tests the complete integration flow with mock servers and real scenarios:
- Handler initialization and configuration
- Complete request/response cycles
- Error scenarios with mock responses
- OAuth2 flow with mock credentials
- Streaming with mock responses
"""

import asyncio
import json
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import httpx

from litellm.llms.gemini_cli.chat.handler import (

import pytest
    GeminiCLIChatHandler,
    _GeminiCLIStreamResponseIterator,
)
from litellm.llms.gemini_cli.chat.transformation import (
    GeminiCLIConfig,
    GeminiCLITransformation,
)
from litellm.llms.gemini_cli.types import GeminiCLIAuthenticationError


class TestGeminiCLIIntegrationBasic:
    """Basic integration tests for Gemini CLI."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    @pytest.fixture
    def sample_messages(self):
        """Sample messages for testing."""
        return [
            {"role": "user", "content": "Hello, Gemini!"}
        ]

    def test_handler_initialization(self, handler):
        """Test handler initializes with correct defaults."""
        assert handler.DEFAULT_API_BASE == "http://localhost:8080"
        assert handler.async_handler is None
        assert handler.sync_handler is None

    def test_config_initialization(self):
        """Test config initialization with parameters."""
        config = GeminiCLIConfig(
            temperature=0.7,
            max_output_tokens=1024,
            top_p=0.95,
            top_k=40
        )

        assert config.temperature == 0.7
        assert config.max_output_tokens == 1024
        assert config.top_p == 0.95
        assert config.top_k == 40

    def test_transformation_convert_messages(self, sample_messages):
        """Test message conversion flow."""
        cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(
            sample_messages
        )

        assert len(cloud_code_messages) == 1
        assert cloud_code_messages[0]["role"] == "user"
        assert cloud_code_messages[0]["content"][0]["text"] == "Hello, Gemini!"

    def test_transformation_build_request(self, sample_messages):
        """Test request building flow."""
        cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(
            sample_messages
        )

        request_body = GeminiCLITransformation.build_request_body(
            model="gemini-2.0-flash-exp",
            messages=cloud_code_messages,
            optional_params={"temperature": 0.7},
            litellm_params={}
        )

        assert request_body["model"] == "gemini-2.0-flash-exp"
        assert "generation_config" in request_body
        assert request_body["generation_config"]["temperature"] == 0.7

    def test_transformation_response_full(self):
        """Test full response transformation."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello, user!"}]
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 10,
                "candidates_token_count": 5,
                "total_token_count": 15
            }
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert result.object == "chat.completion"
        assert len(result.choices) == 1
        assert result.choices[0].message.content == "Hello, user!"
        assert result.usage.prompt_tokens == 10
        assert result.usage.completion_tokens == 5


class TestGeminiCLIIntegrationRequestFlow:
    """Integration tests for complete request flow."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_build_request_url_non_streaming(self, handler):
        """Test building request URL for non-streaming requests."""
        url = handler._build_request_url(model="gemini-2.0-flash-exp", stream=False)

        assert url == "http://localhost:8080/v1alpha1/models/gemini-2.0-flash-exp:generateContent"

    def test_build_request_url_streaming(self, handler):
        """Test building request URL for streaming requests."""
        url = handler._build_request_url(model="gemini-2.0-flash-exp", stream=True)

        assert url == "http://localhost:8080/v1alpha1/models/gemini-2.0-flash-exp:streamGenerateContent?alt=sse"

    def test_build_request_url_custom_api_base(self, handler):
        """Test building request URL with custom API base."""
        url = handler._build_request_url(
            model="gemini-2.0-flash-exp",
            stream=False,
            api_base="http://custom:9000"
        )

        assert url == "http://custom:9000/v1alpha1/models/gemini-2.0-flash-exp:generateContent"


class TestGeminiCLIIntegrationStreaming:
    """Integration tests for streaming functionality."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_stream_iterator_initial_state(self):
        """Test stream iterator initial state."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        assert iterator._buffer == ""
        assert iterator._done is False
        assert len(iterator._pending_events) == 0

    def test_stream_iterator_close(self):
        """Test stream iterator close method."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        iterator._buffer = "test buffer"
        iterator._pending_events = [{"test": "event"}]
        iterator._done = False

        iterator.close()

        assert iterator._done is True
        assert iterator._buffer == ""
        assert len(iterator._pending_events) == 0


class TestGeminiCLIIntegrationOAuth:
    """Integration tests for OAuth2 authentication flow."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_credentials_extraction_from_params(self, handler):
        """Test extracting credentials from litellm_params."""
        litellm_params = {
            "vertex_credentials": {"refresh_token": "test-token"},
            "vertex_project": "test-project",
            "vertex_location": "us-central1"
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        assert credentials["refresh_token"] == "test-token"
        assert project == "test-project"
        assert location == "us-central1"

    def test_credentials_fallback_to_file(self, handler):
        """Test credentials fall back to file when not provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {"refresh_token": "file-token"}
            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            with patch("os.path.expanduser", return_value=tmpdir):
                credentials, project, location = handler._get_credentials({})

                assert credentials is not None
                assert credentials["refresh_token"] == "file-token"


class TestGeminiCLIIntegrationMultiTurn:
    """Integration tests for multi-turn conversations."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_multi_turn_conversation_transform(self):
        """Test transformation of multi-turn conversation."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "Tell me a joke."},
            {"role": "assistant", "content": "Why did the chicken cross the road?"},
            {"role": "user", "content": "I don't know, why?"},
            {"role": "assistant", "content": "To get to the other side!"}
        ]

        # Transform to Cloud Code format
        cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(
            messages
        )

        # Verify structure
        assert len(cloud_code_messages) == 7

        # System message should be separate
        system_messages = [m for m in cloud_code_messages if m["role"] == "system"]
        assert len(system_messages) == 1

        # User and assistant messages
        user_messages = [m for m in cloud_code_messages if m["role"] == "user"]
        model_messages = [m for m in cloud_code_messages if m["role"] == "model"]
        assert len(user_messages) == 3
        assert len(model_messages) == 3


class TestGeminiCLIIntegrationTools:
    """Integration tests for tool calling."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_tool_call_request_transform(self):
        """Test transformation of tool call request."""
        messages = [
            {"role": "user", "content": "What's the weather?"}
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    }
                }
            }
        ]

        request = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"tools": tools},
            litellm_params={},
            headers={}
        )

        assert "tools" in request
        assert request["tools"][0]["function"]["name"] == "get_weather"

    def test_tool_call_response_transform(self):
        """Test transformation of tool call response."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "type": "code",
                                "code": json.dumps({
                                    "name": "get_weather",
                                    "arguments": '{"location": "San Francisco"}'
                                })
                            }
                        ]
                    },
                    "finish_reason": "stop"
                }
            ]
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert len(result.choices[0].message.tool_calls) == 1
        assert result.choices[0].message.tool_calls[0].function.name == "get_weather"

    def test_tool_response_transform(self):
        """Test transformation of tool response."""
        messages = [
            {
                "role": "tool",
                "tool_call_id": "call_123",
                "content": '{"temperature": 72, "condition": "sunny"}'
            }
        ]

        cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(
            messages
        )

        # Verify tool response is converted correctly
        assert cloud_code_messages[0]["role"] == "user"
        assert cloud_code_messages[0]["content"][0]["type"] == "code"

        code_content = json.loads(cloud_code_messages[0]["content"][0]["code"])
        assert code_content["tool_call_id"] == "call_123"
        assert "temperature" in code_content["content"]


class TestGeminiCLIIntegrationErrorScenarios:
    """Integration tests for error scenarios."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_error_code_mapping(self, handler):
        """Test that error codes are correctly defined."""
        from litellm.llms.gemini_cli.types import GeminiCLIErrorCode

        # Verify all expected error codes exist
        assert GeminiCLIErrorCode.AUTHENTICATION_ERROR == "authentication_error"
        assert GeminiCLIErrorCode.AUTHORIZATION_ERROR == "authorization_error"
        assert GeminiCLIErrorCode.RATE_LIMITED == "rate_limited"
        assert GeminiCLIErrorCode.INTERNAL_ERROR == "internal_error"

    def test_error_details_preserved(self, handler):
        """Test that error details are preserved."""
        from litellm.llms.gemini_cli.types import GeminiCLIError

        original_details = {
            "status_code": 500,
            "response_text": "Internal error"
        }

        error = GeminiCLIError(
            "Test error",
            details=original_details
        )

        assert error.details == original_details


class TestGeminiCLIIntegrationConfiguration:
    """Integration tests for configuration options."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_custom_api_base(self, handler):
        """Test request URL with custom API base."""
        url = handler._build_request_url(
            model="gemini-2.0-flash-exp",
            stream=False,
            api_base="http://custom-server:9000"
        )

        assert url == "http://custom-server:9000/v1alpha1/models/gemini-2.0-flash-exp:generateContent"

    def test_custom_api_base_streaming(self, handler):
        """Test streaming request URL with custom API base."""
        url = handler._build_request_url(
            model="gemini-2.0-flash-exp",
            stream=True,
            api_base="http://custom-server:9000"
        )

        assert url == "http://custom-server:9000/v1alpha1/models/gemini-2.0-flash-exp:streamGenerateContent?alt=sse"

    def test_custom_headers_env(self, handler):
        """Test custom headers from environment."""
        with patch.dict(os.environ, {"GEMINI_CLI_CUSTOM_HEADERS": "X-Test-Header:test-value,X-Another:another-value"}):
            headers = handler._parse_custom_headers()

            assert headers["X-Test-Header"] == "test-value"
            assert headers["X-Another"] == "another-value"

    def test_user_agent_format(self, handler):
        """Test User-Agent string format."""
        with patch.dict(os.environ, {"CLOUDSDK_VERSION": "500.0.0"}):
            user_agent = handler._build_user_agent()

            assert user_agent.startswith("google-cloud-sdk-gcloud/500.0.0")
            assert "litellm/" in user_agent


class TestGeminiCLIIntegrationVPCSC:
    """Integration tests for VPC Service Controls."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_vpc_sc_detection_from_error(self, handler):
        """Test VPC-SC detection from error response."""
        response = {
            "error": {
                "code": "SECURITY_POLICY_VIOLATED",
                "message": "Access denied by VPC Service Controls"
            }
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is True

    def test_vpc_sc_explicit_override(self, handler):
        """Test VPC-SC explicit override via litellm_params."""
        litellm_params = {"_vpc_sc_affected": True}

        result = handler._is_vpc_sc_affected_user(litellm_params=litellm_params)

        assert result is True

    def test_vpc_sc_not_affected(self, handler):
        """Test normal response not affected by VPC-SC."""
        response = {
            "candidates": [
                {
                    "content": {"parts": [{"text": "Hello"}]},
                    "finish_reason": "stop"
                }
            ]
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is False


class TestGeminiCLIIntegrationInstallationID:
    """Integration tests for installation ID handling."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_installation_id_persistence(self, handler):
        """Test installation ID is persisted across calls."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("os.path.expanduser", return_value=tmpdir):
                # First call should create ID
                id1 = handler._get_or_create_installation_id()

                # Second call should return same ID
                id2 = handler._get_or_create_installation_id()

                assert id1 == id2
                assert len(id1) == 36  # UUID format

    def test_installation_id_file_location(self, handler):
        """Test installation ID file is created at correct location."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_dir = os.path.join(tmpdir, ".config", "gemini-cli")
            os.makedirs(config_dir, exist_ok=True)

            expected_path = os.path.join(config_dir, "installation_id")

            with patch("os.path.expanduser", return_value=tmpdir):
                handler._get_or_create_installation_id()

                # File should exist
                assert os.path.exists(expected_path)

                # File should contain a UUID
                with open(expected_path, "r") as f:
                    content = f.read().strip()
                    assert len(content) == 36
