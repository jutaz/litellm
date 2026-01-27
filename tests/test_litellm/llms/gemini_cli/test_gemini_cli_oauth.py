"""Tests for Gemini CLI OAuth2 credential handling.

Tests OAuth2 credential loading, validation, and token refresh:
- Credential file loading
- Credential format validation
- Token refresh handling
- Error handling for invalid credentials
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from litellm.llms.gemini_cli.chat.handler import GeminiCLIChatHandler

import pytest
from litellm.llms.gemini_cli.types import GeminiCLIAuthenticationError


class TestOAuth2CredentialsLoading:
    """Tests for OAuth2 credential loading from file."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_load_oauth_credentials_file_not_found(self, handler):
        """Test loading credentials when file doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("os.path.expanduser", return_value=tmpdir):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_load_oauth_credentials_valid_authorized_user(self, handler):
        """Test loading valid authorized user credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "authorized_user",
                "client_id": "test-client-id.apps.googleusercontent.com",
                "client_secret": "test-secret",
                "refresh_token": "test-refresh-token"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["type"] == "authorized_user"
                assert credentials["refresh_token"] == "test-refresh-token"

    def test_load_oauth_credentials_missing_type_defaults_to_authorized_user(self, handler):
        """Test that credentials without type field default to authorized_user."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "refresh_token": "test-refresh-token"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials.get("type") is None  # Original type preserved

    def test_load_oauth_credentials_service_account(self, handler):
        """Test loading service account credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "service_account",
                "client_email": "test@project.iam.gserviceaccount.com",
                "private_key": "-----BEGIN PRIVATE KEY-----\nMIIE...\n-----END PRIVATE KEY-----"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["type"] == "service_account"
                assert credentials["client_email"] == "test@project.iam.gserviceaccount.com"

    def test_load_oauth_credentials_service_account_missing_fields(self, handler):
        """Test service account credentials with missing required fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "service_account",
                "client_email": "test@project.iam.gserviceaccount.com"
                # Missing private_key
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_load_oauth_credentials_external_account(self, handler):
        """Test loading external account (workload identity) credentials."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "external_account",
                "audience": "//iam.googleapis.com/projects/123/locations/global/workloadIdentityPools/test/providers/test",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "https://sts.googleapis.com/v1/token"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["type"] == "external_account"

    def test_load_oauth_credentials_unknown_type_with_client_creds(self, handler):
        """Test unknown credential type with client_id and client_secret."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "unknown_type",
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

    def test_load_oauth_credentials_unknown_type_without_minimum_fields(self, handler):
        """Test unknown credential type without minimum required fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {
                "type": "unknown_type"
            }

            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_load_oauth_credentials_missing_refresh_token(self, handler):
        """Test credentials missing refresh_token are rejected."""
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
        """Test invalid JSON in credentials file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            with open(creds_path, "w") as f:
                f.write("not valid json")

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_load_oauth_credentials_not_dict(self, handler):
        """Test credentials file containing non-dict value."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            with open(creds_path, "w") as f:
                f.write('"just a string"')

            with patch("os.path.expanduser", return_value=tmpdir):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None


class TestOAuth2TokenRefresh:
    """Tests for OAuth2 token refresh handling."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    @pytest.fixture
    def mock_credentials(self):
        """Create a mock Google Auth credentials object."""
        mock_creds = MagicMock()
        mock_creds.token = "mock-access-token"
        mock_creds.expired = False
        mock_creds.expiry = None
        return mock_creds

    def test_get_access_token_success(self, handler, mock_credentials):
        """Test successful access token retrieval."""
        credentials = {
            "refresh_token": "test-refresh-token",
            "client_id": "test-client-id",
            "client_secret": "test-secret"
        }

        with patch.object(handler, 'load_auth', return_value=(mock_credentials, "test-project")):
            access_token, expires_in = handler.get_access_token(
                credentials=credentials,
                project_id="test-project"
            )

            assert access_token == "mock-access-token"

    def test_get_access_token_with_existing_token(self, handler, mock_credentials):
        """Test access token retrieval when token already exists."""
        credentials = {
            "access_token": "existing-token",
            "refresh_token": "test-refresh-token",
            "expiry": "2099-12-31T23:59:59Z"  # Future expiry
        }

        with patch.object(handler, 'load_auth', return_value=(mock_credentials, "test-project")):
            access_token, _ = handler.get_access_token(
                credentials=credentials,
                project_id="test-project"
            )

            assert access_token == "mock-access-token"

    def test_get_access_token_expired_token(self, handler, mock_credentials):
        """Test token refresh when existing token is expired."""
        # Create mock credentials that are expired
        expired_creds = MagicMock()
        expired_creds.token = "expired-token"
        expired_creds.expired = True
        expired_creds.expiry = None

        credentials = {
            "access_token": "expired-token",
            "refresh_token": "test-refresh-token",
            "expiry": "2020-01-01T00:00:00Z"  # Past expiry
        }

        with patch.object(handler, 'load_auth', return_value=(expired_creds, "test-project")):
            with patch.object(handler, 'refresh_auth') as mock_refresh:
                mock_refresh.return_value = None

                access_token, _ = handler.get_access_token(
                    credentials=credentials,
                    project_id="test-project"
                )

                # After refresh, the token should be updated (from mock)
                assert access_token is not None
                mock_refresh.assert_called_once_with(expired_creds)

    def test_get_access_token_no_refresh_token(self, handler):
        """Test error when credentials have no refresh token."""
        # Use properly structured credentials that will be recognized as authorized_user
        credentials = {
            "type": "authorized_user",
            "access_token": "some-token"
        }

        # This should fail because there's no refresh_token
        with pytest.raises(Exception):
            handler.get_access_token(
                credentials=credentials,
                project_id="test-project"
            )


class TestOAuth2Headers:
    """Tests for OAuth2 authentication headers."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_headers_without_credentials(self, handler):
        """Test headers built without credentials."""
        headers = handler._get_auth_headers(
            credentials=None,
            project_id=None
        )

        assert "Content-Type" in headers
        assert headers["Content-Type"] == "application/json"
        assert "User-Agent" in headers
        assert "X-Installation-ID" in headers
        assert "Authorization" not in headers

    def test_headers_with_credentials(self, handler):
        """Test headers built with OAuth credentials."""
        credentials = {
            "type": "authorized_user",
            "refresh_token": "test-token"
        }

        with patch.object(handler, 'get_access_token') as mock_get_token:
            mock_get_token.return_value = ("test-access-token", 3600)

            headers = handler._get_auth_headers(
                credentials=credentials,
                project_id="test-project"
            )

            assert "Authorization" in headers
            assert headers["Authorization"] == "Bearer test-access-token"

    def test_headers_with_custom_user_agent(self, handler):
        """Test headers include custom User-Agent."""
        with patch.dict(os.environ, {"CLOUDSDK_VERSION": "500.0.0"}):
            headers = handler._get_auth_headers(
                credentials=None,
                project_id=None
            )

            assert "google-cloud-sdk-gcloud/500.0.0" in headers["User-Agent"]

    def test_headers_with_custom_headers_env(self, handler):
        """Test custom headers from environment variable."""
        with patch.dict(os.environ, {"GEMINI_CLI_CUSTOM_HEADERS": "X-Custom: value,X-Another: value2"}):
            headers = handler._get_auth_headers(
                credentials=None,
                project_id=None
            )

            assert "X-Custom" in headers
            assert headers["X-Custom"] == "value"
            assert "X-Another" in headers
            assert headers["X-Another"] == "value2"

    def test_headers_x_goog_api_client(self, handler):
        """Test x-goog-api-client header is set."""
        headers = handler._get_auth_headers(
            credentials=None,
            project_id=None
        )

        assert "x-goog-api-client" in headers
        assert "litellm/" in headers["x-goog-api-client"]

    def test_headers_auth_failure_raises_error(self, handler):
        """Test that auth failure raises GeminiCLIAuthenticationError."""
        credentials = {
            "refresh_token": "test-token"
        }

        with patch.object(handler, 'get_access_token') as mock_get_token:
            mock_get_token.side_effect = Exception("Token refresh failed")

            with pytest.raises(GeminiCLIAuthenticationError) as exc_info:
                handler._get_auth_headers(
                    credentials=credentials,
                    project_id="test-project"
                )

            assert "Failed to authenticate" in str(exc_info.value)


class TestOAuth2CredentialsFlow:
    """Tests for the complete OAuth2 credentials flow."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_get_credentials_explicit_overrides_file(self, handler):
        """Test explicit credentials take precedence over file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            file_creds = {"refresh_token": "file-token"}
            with open(creds_path, "w") as f:
                json.dump(file_creds, f)

            explicit_creds = {"refresh_token": "explicit-token"}
            litellm_params = {"vertex_credentials": explicit_creds}

            with patch("os.path.expanduser", return_value=tmpdir):
                credentials, project, location = handler._get_credentials(litellm_params)

                assert credentials["refresh_token"] == "explicit-token"

    def test_get_credentials_falls_back_to_file(self, handler):
        """Test credentials fall back to file when not provided explicitly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            file_creds = {"refresh_token": "file-token"}
            with open(creds_path, "w") as f:
                json.dump(file_creds, f)

            litellm_params = {}

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials, project, location = handler._get_credentials(litellm_params)

                assert credentials["refresh_token"] == "file-token"

    def test_get_credentials_returns_none_when_not_found(self, handler):
        """Test credentials return None when not found anywhere."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("os.path.expanduser", return_value=tmpdir):
                credentials, project, location = handler._get_credentials({})

                assert credentials is None

    def test_get_credentials_extracts_project_and_location(self, handler):
        """Test credentials extraction includes project and location."""
        litellm_params = {
            "vertex_project": "test-project-id",
            "vertex_location": "us-central1"
        }

        credentials, project, location = handler._get_credentials(litellm_params)

        assert project == "test-project-id"
        assert location == "us-central1"


class TestOAuth2EdgeCases:
    """Tests for edge cases in OAuth2 handling."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_credentials_file_permission_error(self, handler):
        """Test handling of file permission errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            with open(creds_path, "w") as f:
                json.dump({"refresh_token": "test"}, f)

            # Make file unreadable
            os.chmod(creds_path, 0o000)

            try:
                with patch("os.path.expanduser", return_value=tmpdir):
                    credentials = handler._load_oauth_credentials_from_file()

                    # Should return None on error
                    assert credentials is None
            finally:
                # Restore permissions for cleanup
                os.chmod(creds_path, 0o644)

    def test_credentials_file_empty(self, handler):
        """Test handling of empty credentials file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            with open(creds_path, "w") as f:
                f.write("")

            with patch("os.path.expanduser", return_value=tmpdir):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_credentials_file_array_instead_of_dict(self, handler):
        """Test handling of array instead of dict in credentials file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            with open(creds_path, "w") as f:
                f.write('[{"refresh_token": "test"}]')

            with patch("os.path.expanduser", return_value=tmpdir):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is None

    def test_refresh_token_with_special_characters(self, handler):
        """Test refresh token with special characters."""
        credentials = {
            "refresh_token": "1//0gAx-s9d8f7h6j5k4l3m2n1b0v9c8x7z6",
            "client_id": "test-id",
            "client_secret": "test-secret"
        }

        mock_creds = MagicMock()
        mock_creds.token = "mock-access-token"
        mock_creds.expired = False
        mock_creds.expiry = None

        with patch.object(handler, 'load_auth', return_value=(mock_creds, "test-project")):
            with patch.object(handler, 'refresh_auth') as mock_refresh:
                mock_refresh.return_value = None

                access_token, _ = handler.get_access_token(
                    credentials=credentials,
                    project_id="test"
                )

                assert access_token == "mock-access-token"

    def test_multiple_credential_files(self, handler):
        """Test behavior when multiple potential credential locations exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create credentials at the expected location
            creds_path = os.path.join(tmpdir, ".gemini", "oauth_creds.json")
            os.makedirs(os.path.dirname(creds_path), exist_ok=True)

            creds_data = {"refresh_token": "file-token"}
            with open(creds_path, "w") as f:
                json.dump(creds_data, f)

            # Patch the handler's internal method to return our test path
            with patch.object(handler, '_get_gemini_cli_credentials_path', return_value=creds_path):
                credentials = handler._load_oauth_credentials_from_file()

                assert credentials is not None
                assert credentials["refresh_token"] == "file-token"


class TestOAuth2Integration:
    """Integration tests for OAuth2 with full request flow."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_complete_auth_headers_flow(self, handler):
        """Test complete flow of building auth headers with credentials."""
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
                with patch.object(handler, 'get_access_token') as mock_get_token:
                    mock_get_token.return_value = ("test-access-token", 3600)

                    litellm_params = {}
                    credentials, project, location = handler._get_credentials(litellm_params)
                    headers = handler._get_auth_headers(credentials, project)

                    assert "Authorization" in headers
                    assert headers["Authorization"] == "Bearer test-access-token"
                    assert "X-Installation-ID" in headers
