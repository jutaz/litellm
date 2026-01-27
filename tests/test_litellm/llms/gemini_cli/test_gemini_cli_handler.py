"""Tests for Gemini CLI handler functionality.

Tests the GeminiCLIChatHandler class including:
- Request URL building
- Request body construction
- Authentication headers
- OAuth credential handling
- HTTP client management
"""

import json
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import Timeout

import pytest
from litellm.llms.gemini_cli.chat.handler import (
    GeminiCLIChatHandler,
    _GeminiCLIStreamResponseIterator,
)
from litellm.llms.gemini_cli.types import GeminiCLIAuthenticationError


class TestGeminiCLIChatHandler:
    """Test cases for GeminiCLIChatHandler class."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    @pytest.fixture
    def sample_request(self):
        """Sample request data for testing."""
        return {
            "model": "gemini-2.0-flash-exp",
            "messages": [
                {"role": "user", "content": "Hello, Gemini!"}
            ],
            "temperature": 0.7,
            "max_tokens": 100,
        }

    def test_handler_initialization(self, handler):
        """Test handler initializes correctly."""
        assert handler.async_handler is None
        assert handler.sync_handler is None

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

    def test_build_request_body_basic(self, handler):
        """Test building request body with basic parameters."""
        request = {
            "contents": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello, Gemini!"}]
                }
            ]
        }
        body = handler._build_request_body(
            model="gemini-2.0-flash-exp",
            request=request,
        )

        assert body["model"] == "gemini-2.0-flash-exp"
        assert "contents" in body
        assert len(body["contents"]) > 0

    def test_build_request_body_with_generation_config(self, handler):
        """Test building request body with generation config."""
        request = {
            "contents": [
                {"role": "user", "content": [{"type": "text", "text": "Hello, Gemini!"}]}
            ],
            "generation_config": {
                "temperature": 0.7,
                "max_output_tokens": 100
            }
        }
        body = handler._build_request_body(
            model="gemini-2.0-flash-exp",
            request=request,
        )

        assert "generation_config" in body
        # Note: max_tokens is mapped to max_output_tokens

    def test_build_request_body_with_system_instruction(self, handler):
        """Test building request body with system instruction."""
        request = {
            "contents": [
                {"role": "user", "content": [{"type": "text", "text": "Hello!"}]}
            ],
            "system_instruction": {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant."}]
            }
        }

        body = handler._build_request_body(
            model="gemini-2.0-flash-exp",
            request=request,
        )

        assert "system_instruction" in body

    def test_unwrap_response_basic(self, handler):
        """Test unwrapping a basic response."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello!"}]
                    }
                }
            ],
            "traceId": "test-trace-id"
        }

        unwrapped = handler._unwrap_response(response)

        assert "candidates" in unwrapped
        assert unwrapped["response_id"] == "test-trace-id"

    def test_unwrap_response_with_usage_metadata(self, handler):
        """Test unwrapping response with usage metadata."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello!"}]
                    }
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 10,
                "candidates_token_count": 20,
                "total_token_count": 30
            }
        }

        unwrapped = handler._unwrap_response(response)

        assert "usage_metadata" in unwrapped
        assert unwrapped["usage_metadata"]["prompt_token_count"] == 10

    def test_build_user_agent(self, handler):
        """Test User-Agent string generation."""
        with patch.dict(os.environ, {"CLOUDSDK_VERSION": "500.0.0"}):
            user_agent = handler._build_user_agent()

            assert "google-cloud-sdk-gcloud/500.0.0" in user_agent
            assert "litellm/" in user_agent

    def test_build_user_agent_unknown_version(self, handler):
        """Test User-Agent with unknown gcloud version."""
        # Clear the environment variable entirely
        env_backup = os.environ.get("CLOUDSDK_VERSION")
        try:
            if "CLOUDSDK_VERSION" in os.environ:
                del os.environ["CLOUDSDK_VERSION"]
            with patch("importlib.metadata.version") as mock_version:
                mock_version.side_effect = Exception("Package not found")
                user_agent = handler._build_user_agent()

                # When CLOUDSDK_VERSION is not set or empty, it defaults to "unknown"
                assert "google-cloud-sdk-gcloud/unknown" in user_agent
                assert "litellm/unknown" in user_agent
        finally:
            if env_backup is not None:
                os.environ["CLOUDSDK_VERSION"] = env_backup

    def test_parse_custom_headers_empty(self, handler):
        """Test parsing custom headers when none are set."""
        with patch.dict(os.environ, {}, clear=True):
            if "GEMINI_CLI_CUSTOM_HEADERS" in os.environ:
                del os.environ["GEMINI_CLI_CUSTOM_HEADERS"]

            headers = handler._parse_custom_headers()

            assert headers == {}

    def test_parse_custom_headers_valid(self, handler):
        """Test parsing valid custom headers."""
        with patch.dict(os.environ, {"GEMINI_CLI_CUSTOM_HEADERS": "X-Custom-Header:value1,X-Another:value2"}):
            headers = handler._parse_custom_headers()

            assert "X-Custom-Header" in headers
            assert headers["X-Custom-Header"] == "value1"
            assert "X-Another" in headers
            assert headers["X-Another"] == "value2"

    def test_parse_custom_headers_with_colons_in_value(self, handler):
        """Test parsing custom headers with colons in values."""
        with patch.dict(os.environ, {"GEMINI_CLI_CUSTOM_HEADERS": "X-Header:val:ue"}):
            headers = handler._parse_custom_headers()

            assert headers["X-Header"] == "val:ue"

    def test_get_or_create_installation_id_new(self, handler):
        """Test getting installation ID when none exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("os.path.expanduser", return_value=tmpdir):
                installation_id = handler._get_or_create_installation_id()

                assert installation_id is not None
                assert len(installation_id) == 36  # UUID format

    def test_get_or_create_installation_id_existing(self, handler):
        """Test getting existing installation ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create the config directory
            config_dir = os.path.join(tmpdir, ".config", "gemini-cli")
            os.makedirs(config_dir, exist_ok=True)

            # Write a known installation ID
            install_id_path = os.path.join(config_dir, "installation_id")
            with open(install_id_path, "w") as f:
                f.write("existing-uuid-12345")

            with patch("os.path.expanduser", return_value=tmpdir):
                installation_id = handler._get_or_create_installation_id()

                assert installation_id == "existing-uuid-12345"

    def test_is_vpc_sc_affected_user_default(self, handler):
        """Test VPC-SC check with default parameters."""
        result = handler._is_vpc_sc_affected_user()

        assert result is False

    def test_is_vpc_sc_affected_user_explicit(self, handler):
        """Test VPC-SC check with explicit override."""
        litellm_params = {"_vpc_sc_affected": True}

        result = handler._is_vpc_sc_affected_user(litellm_params=litellm_params)

        assert result is True

    def test_is_vpc_sc_affected_user_security_policy_violated(self, handler):
        """Test VPC-SC check with SECURITY_POLICY_VIOLATED error."""
        response = {
            "error": {
                "code": "SECURITY_POLICY_VIOLATED",
                "message": "Access blocked by VPC Service Controls"
            }
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is True

    def test_is_vpc_sc_affected_user_safety_blocked(self, handler):
        """Test VPC-SC check with safety ratings showing blocked."""
        response = {
            "candidates": [
                {
                    "finish_reason": "SAFETY",
                    "safety_ratings": [
                        {"probability": "BLOCKED"}
                    ]
                }
            ]
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is True

    def test_load_oauth_credentials_from_file_not_found(self, handler):
        """Test loading OAuth credentials when file doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("os.path.expanduser", return_value=tmpdir):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_load_oauth_credentials_from_file_valid(self, handler):
        """Test loading valid OAuth credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "client_id": "test-client-id",
                "client_secret": "test-secret",
                "refresh_token": "test-refresh-token"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["refresh_token"] == "test-refresh-token"

    def test_load_oauth_credentials_authorized_user_format(self, handler):
        """Test loading Google authorized user format credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "authorized_user",
                "refresh_token": "test-refresh-token"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["type"] == "authorized_user"

    def test_load_oauth_credentials_service_account(self, handler):
        """Test loading service account credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "service_account",
                "client_email": "test@example.com",
                "private_key": "-----BEGIN PRIVATE KEY-----\ntest\n-----END PRIVATE KEY-----"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["type"] == "service_account"

    def test_load_oauth_credentials_missing_refresh_token(self, handler):
        """Test loading credentials missing refresh token."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "client_id": "test-client-id",
                "client_secret": "test-secret"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_load_oauth_credentials_invalid_json(self, handler):
        """Test loading credentials with invalid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            with open(creds_path, "w") as f:
                f.write("not valid json")

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_get_credentials_explicit(self, handler):
        """Test getting credentials from explicit parameters."""
        litellm_params = {
            "vertex_credentials": {"refresh_token": "explicit-token"}
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        assert credentials["refresh_token"] == "explicit-token"

    def test_get_credentials_from_file(self, handler):
        """Test getting credentials from file when not provided explicitly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {"refresh_token": "file-token"}

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            litellm_params = {}

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials, project, location = handler._get_credentials(litellm_params)

                assert credentials is not None
                assert credentials["refresh_token"] == "file-token"

    def test_get_credentials_json_string(self, handler):
        """Test getting credentials from JSON string."""
        creds_dict = {
            "type": "authorized_user",
            "client_id": "test-client-id.apps.googleusercontent.com",
            "client_secret": "test-secret",
            "refresh_token": "json-string-token"
        }
        creds_json = json.dumps(creds_dict)

        litellm_params = {
            "vertex_credentials": creds_json
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        assert isinstance(credentials, str)
        assert credentials == creds_json

    def test_get_credentials_json_string_with_project_extraction(self, handler):
        """Test extracting project_id from JSON string credentials."""
        creds_dict = {
            "type": "service_account",
            "project_id": "json-project-id",
            "client_email": "test@test.iam.gserviceaccount.com"
        }
        creds_json = json.dumps(creds_dict)

        litellm_params = {
            "vertex_credentials": creds_json
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        assert project == "json-project-id"

    def test_get_credentials_inline_dict_service_account(self, handler):
        """Test inline dict credentials with service account format."""
        creds_dict = {
            "type": "service_account",
            "project_id": "inline-project",
            "client_email": "test@test.iam.gserviceaccount.com",
            "private_key": "-----BEGIN PRIVATE KEY-----\ntest\n-----END PRIVATE KEY-----"
        }

        litellm_params = {
            "vertex_credentials": creds_dict
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        assert isinstance(credentials, dict)
        assert credentials["project_id"] == "inline-project"
        assert credentials["client_email"] == "test@test.iam.gserviceaccount.com"

    def test_get_credentials_inline_dict_with_location(self, handler):
        """Test inline credentials with explicit location."""
        creds_dict = {
            "refresh_token": "test-token",
            "type": "authorized_user"
        }

        litellm_params = {
            "vertex_credentials": creds_dict,
            "vertex_location": "us-central1"
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        assert location == "us-central1"

    def test_get_credentials_json_string_with_quota_project(self, handler):
        """Test extracting quota_project_id from JSON string credentials."""
        creds_dict = {
            "type": "authorized_user",
            "quota_project_id": "quota-project-id",
            "client_id": "test-client",
            "client_secret": "test-secret",
            "refresh_token": "test-token"
        }
        creds_json = json.dumps(creds_dict)

        litellm_params = {
            "vertex_credentials": creds_json
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert credentials is not None
        # quota_project_id should be extracted as project_id for authorized_user
        assert project == "quota-project-id"

    def test_get_credentials_invalid_json_string(self, handler):
        """Test handling of invalid JSON string credentials."""
        litellm_params = {
            "vertex_credentials": "not valid json"
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        # Invalid JSON string should be returned as-is (handled by load_auth later)
        assert credentials == "not valid json"
        assert project is None
        assert location is None

    def test_get_auth_headers_basic(self, handler):
        """Test building basic authentication headers without credentials."""
        headers = handler._get_auth_headers(
            credentials=None,
            project_id=None
        )

        assert "Content-Type" in headers
        assert headers["Content-Type"] == "application/json"
        assert "User-Agent" in headers
        assert "X-Installation-ID" in headers

    def test_get_auth_headers_with_credentials(self, handler):
        """Test building headers with OAuth credentials."""
        credentials = {"refresh_token": "test-token"}

        with patch.object(handler, 'get_access_token') as mock_get_token:
            mock_get_token.return_value = ("test-access-token", None)

            headers = handler._get_auth_headers(
                credentials=credentials,
                project_id="test-project"
            )

            assert "Authorization" in headers
            assert headers["Authorization"] == "Bearer test-access-token"

    def test_get_auth_headers_auth_failure(self, handler):
        """Test handling auth failure when getting headers."""
        credentials = {"refresh_token": "test-token"}

        with patch.object(handler, 'get_access_token') as mock_get_token:
            mock_get_token.side_effect = Exception("Auth failed")

            with pytest.raises(GeminiCLIAuthenticationError):
                handler._get_auth_headers(
                    credentials=credentials,
                    project_id="test-project"
                )


class TestGeminiCLIStreamResponseIteratorUnit:
    """Unit tests for _GeminiCLIStreamResponseIterator class."""

    @pytest.fixture
    def iterator(self):
        """Create an iterator instance for testing."""
        mock_response = MagicMock()
        return _GeminiCLIStreamResponseIterator(mock_response)

    def test_parse_sse_event_valid(self, iterator):
        """Test parsing valid SSE event."""
        event = iterator._parse_sse_event('data: {"key": "value"}')

        assert event == {"key": "value"}

    def test_parse_sse_event_empty_line(self, iterator):
        """Test parsing empty line returns None."""
        event = iterator._parse_sse_event('')

        assert event is None

    def test_parse_sse_event_whitespace_only(self, iterator):
        """Test parsing whitespace-only line returns None."""
        event = iterator._parse_sse_event('   ')

        assert event is None

    def test_parse_sse_event_no_data_prefix(self, iterator):
        """Test parsing line without data: prefix returns None."""
        event = iterator._parse_sse_event('{"key": "value"}')

        assert event is None

    def test_parse_sse_event_invalid_json(self, iterator):
        """Test parsing invalid JSON returns None."""
        event = iterator._parse_sse_event('data: not valid json')

        assert event is None

    def test_parse_chunk_single_event(self, iterator):
        """Test parsing chunk with single event."""
        events = iterator._parse_chunk('data: {"event": "test"}\n')

        assert len(events) == 1
        assert events[0] == {"event": "test"}

    def test_parse_chunk_multiple_events(self, iterator):
        """Test parsing chunk with multiple events."""
        events = iterator._parse_chunk('data: {"event": "1"}\ndata: {"event": "2"}\n')

        assert len(events) == 2
        assert events[0] == {"event": "1"}
        assert events[1] == {"event": "2"}

    def test_parse_chunk_incomplete_event(self, iterator):
        """Test parsing chunk with incomplete event is buffered."""
        events = iterator._parse_chunk('data: {"incomplete')

        assert len(events) == 0
        assert iterator._buffer == 'data: {"incomplete'

    def test_parse_chunk_complete_buffered_event(self, iterator):
        """Test completing a buffered incomplete event."""
        # Start with an incomplete JSON in the buffer (missing closing brace)
        iterator._buffer = 'data: {"key": "val'

        # Complete the JSON with more data
        events = iterator._parse_chunk('ue"}\n')

        # Should parse the complete event
        assert len(events) == 1
        assert events[0] == {"key": "value"}
        # Buffer should contain the last empty line
        assert iterator._buffer == ""

    def test_close(self, iterator):
        """Test iterator close method."""
        iterator._buffer = "test buffer"
        iterator._pending_events = [{"test": "event"}]
        iterator._done = False

        iterator.close()

        assert iterator._done is True
        assert iterator._buffer == ""
        assert len(iterator._pending_events) == 0

    def test_close_multiple_times(self, iterator):
        """Test calling close multiple times is safe."""
        iterator._done = False

        iterator.close()
        iterator.close()

        assert iterator._done is True


class TestGeminiCLIChatHandlerAsync:
    """Async tests for GeminiCLIChatHandler."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_handler_initialization(self, handler):
        """Test handler initializes correctly."""
        assert handler.async_handler is None
        assert handler.sync_handler is None


class TestGeminiCLIChatHandlerSync:
    """Sync tests for GeminiCLIChatHandler."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_handler_has_default_api_base(self, handler):
        """Test handler has correct default API base."""
        assert handler.DEFAULT_API_BASE == "http://localhost:8080"
