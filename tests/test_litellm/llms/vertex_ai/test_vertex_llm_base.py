import json
import os
import sys
from unittest.mock import MagicMock, call, patch

import pytest

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH

sys.path.insert(
    0, os.path.abspath("../../..")
)  # Adds the parent directory to the system path

import litellm
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase


def run_sync(coro):
    """Helper to run coroutine synchronously for testing"""
    import asyncio

    return asyncio.run(coro)


class TestVertexBase:
    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_credential_project_validation(self, is_async):
        vertex_base = VertexBase()

        # Mock credentials with project_id "project-1"
        mock_creds = MagicMock()
        mock_creds.project_id = "project-1"
        mock_creds.token = "fake-token-1"
        mock_creds.expired = False
        mock_creds.quota_project_id = "project-1"

        # Test case 1: Ensure credentials match project
        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "project-1")
        ):
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials={"type": "service_account", "project_id": "project-1"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials={"type": "service_account", "project_id": "project-1"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            assert project == "project-1"
            assert token == "fake-token-1"

        # Test case 2: Allow using credentials from different project
        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "project-1")
        ):
            if is_async:
                result = await vertex_base._ensure_access_token_async(
                    credentials={"type": "service_account"},
                    project_id="different-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                result = vertex_base._ensure_access_token(
                    credentials={"type": "service_account"},
                    project_id="different-project",
                    custom_llm_provider="vertex_ai",
                )
            print(f"result: {result}")

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_cached_credentials(self, is_async):
        vertex_base = VertexBase()

        # Initial credentials
        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "project-1"
        mock_creds.quota_project_id = "project-1"

        # Test initial credential load and caching
        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "project-1")
        ):
            # First call should load credentials
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials={"type": "service_account"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials={"type": "service_account"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            assert token == "token-1"

            # Second call should use cached credentials
            if is_async:
                token2, project2 = await vertex_base._ensure_access_token_async(
                    credentials={"type": "service_account"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token2, project2 = vertex_base._ensure_access_token(
                    credentials={"type": "service_account"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            assert token2 == "token-1"
            assert project2 == "project-1"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_credential_refresh(self, is_async):
        vertex_base = VertexBase()

        # Create expired credentials
        mock_creds = MagicMock()
        mock_creds.token = "my-token"
        mock_creds.expired = True
        mock_creds.project_id = "project-1"
        mock_creds.quota_project_id = "project-1"

        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "project-1")
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials={"type": "service_account"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials={"type": "service_account"},
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )

            assert mock_refresh.called
            assert token == "refreshed-token"
            assert not mock_creds.expired

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_gemini_credentials(self, is_async):
        vertex_base = VertexBase()

        # Test that Gemini requests bypass credential checks
        if is_async:
            token, project = await vertex_base._ensure_access_token_async(
                credentials=None, project_id=None, custom_llm_provider="gemini"
            )
        else:
            token, project = vertex_base._ensure_access_token(
                credentials=None, project_id=None, custom_llm_provider="gemini"
            )
        assert token == ""
        assert project == ""

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_authorized_user_credentials(self, is_async):
        vertex_base = VertexBase()

        quota_project_id = "test-project"

        credentials = {
            "account": "",
            "client_id": "fake-client-id",
            "client_secret": "fake-secret",
            "quota_project_id": "test-project",
            "refresh_token": "fake-refresh-token",
            "type": "authorized_user",
            "universe_domain": "googleapis.com",
        }

        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.quota_project_id = quota_project_id

        with patch.object(
            vertex_base, "_credentials_from_authorized_user", return_value=mock_creds
        ) as mock_credentials_from_authorized_user, patch.object(
            vertex_base, "refresh_auth"
        ) as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"

            mock_refresh.side_effect = mock_refresh_impl

            # 1. Test that authorized_user-style credentials are correctly handled and uses quota_project_id
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )

            assert mock_credentials_from_authorized_user.called
            assert token == "refreshed-token"
            assert project == quota_project_id

            # 2. Test that authorized_user-style credentials are correctly handled and uses passed in project_id
            not_quota_project_id = "new-project"
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=not_quota_project_id,
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=not_quota_project_id,
                    custom_llm_provider="vertex_ai",
                )

            assert token == "refreshed-token"
            assert project == not_quota_project_id

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_identity_pool_credentials(self, is_async):
        vertex_base = VertexBase()

        # Test case: Using Workload Identity Federation for Microsoft Azure and
        # OIDC identity providers (default behavior)
        credentials = {
            "project_id": "test-project",
            "refresh_token": "fake-refresh-token",
            "type": "external_account",
        }
        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "test-project"

        with patch.object(
            vertex_base, "_credentials_from_identity_pool", return_value=mock_creds
        ) as mock_credentials_from_identity_pool, patch.object(
            vertex_base, "refresh_auth"
        ) as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"

            mock_refresh.side_effect = mock_refresh_impl

            if is_async:
                token, _ = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, _ = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )

            assert mock_credentials_from_identity_pool.called
            assert mock_credentials_from_identity_pool.call_args[1]["scopes"] == [
                "https://www.googleapis.com/auth/cloud-platform"
            ]
            assert token == "refreshed-token"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_identity_pool_credentials_with_aws(self, is_async):
        vertex_base = VertexBase()

        # Test case: Using Workload Identity Federation for Microsoft Azure and
        # OIDC identity providers (default behavior)
        credentials = {
            "project_id": "test-project",
            "refresh_token": "fake-refresh-token",
            "type": "external_account",
            "credential_source": {"environment_id": "aws1"},
        }
        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "test-project"

        with patch.object(
            vertex_base,
            "_credentials_from_identity_pool_with_aws",
            return_value=mock_creds,
        ) as mock_credentials_from_identity_pool_with_aws, patch.object(
            vertex_base, "refresh_auth"
        ) as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"

            mock_refresh.side_effect = mock_refresh_impl

            if is_async:
                token, _ = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, _ = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )

            assert mock_credentials_from_identity_pool_with_aws.called
            assert mock_credentials_from_identity_pool_with_aws.call_args[1][
                "scopes"
            ] == ["https://www.googleapis.com/auth/cloud-platform"]
            assert token == "refreshed-token"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_new_cache_format_tuple_storage(self, is_async):
        """Test that new cache format stores (credentials, project_id) tuples"""
        vertex_base = VertexBase()

        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "project-1"
        mock_creds.quota_project_id = "project-1"

        credentials = {"type": "service_account", "project_id": "project-1"}

        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "project-1")
        ):
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )

            assert token == "token-1"
            assert project == "project-1"

            # Verify cache stores tuple format
            cache_key = (json.dumps(credentials), "project-1")
            assert cache_key in vertex_base._credentials_project_mapping
            cached_entry = vertex_base._credentials_project_mapping[cache_key]
            assert isinstance(cached_entry, tuple)
            assert len(cached_entry) == 2
            cached_creds, cached_project = cached_entry
            assert cached_creds == mock_creds
            assert cached_project == "project-1"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_backward_compatibility_old_cache_format(self, is_async):
        """Test backward compatibility with old cache format (just credentials)"""
        vertex_base = VertexBase()

        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "project-1"
        mock_creds.quota_project_id = "project-1"

        credentials = {"type": "service_account", "project_id": "project-1"}

        # Simulate old cache format by manually adding just credentials (not tuple)
        cache_key = (json.dumps(credentials), "project-1")
        vertex_base._credentials_project_mapping[cache_key] = mock_creds

        # Should handle old format gracefully
        if is_async:
            token, project = await vertex_base._ensure_access_token_async(
                credentials=credentials,
                project_id="project-1",
                custom_llm_provider="vertex_ai",
            )
        else:
            token, project = vertex_base._ensure_access_token(
                credentials=credentials,
                project_id="project-1",
                custom_llm_provider="vertex_ai",
            )

        assert token == "token-1"
        assert project == "project-1"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_resolved_project_id_cache_optimization(self, is_async):
        """Test that resolved project_id creates additional cache entries for optimization"""
        vertex_base = VertexBase()

        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "resolved-project"
        mock_creds.quota_project_id = "resolved-project"

        credentials = {"type": "service_account"}

        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "resolved-project")
        ):
            # Call without project_id, should use resolved project from credentials
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )

            assert token == "token-1"
            assert project == "resolved-project"

            # Verify both cache entries exist
            original_cache_key = (json.dumps(credentials), None)
            resolved_cache_key = (json.dumps(credentials), "resolved-project")

            assert original_cache_key in vertex_base._credentials_project_mapping
            assert resolved_cache_key in vertex_base._credentials_project_mapping

            # Both should contain the same tuple
            original_entry = vertex_base._credentials_project_mapping[
                original_cache_key
            ]
            resolved_entry = vertex_base._credentials_project_mapping[
                resolved_cache_key
            ]

            assert isinstance(original_entry, tuple)
            assert isinstance(resolved_entry, tuple)
            assert original_entry[0] == mock_creds
            assert original_entry[1] == "resolved-project"
            assert resolved_entry[0] == mock_creds
            assert resolved_entry[1] == "resolved-project"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_cache_update_on_credential_refresh(self, is_async):
        """Test that cache is updated when credentials are refreshed"""
        vertex_base = VertexBase()

        mock_creds = MagicMock()
        mock_creds.token = "original-token"
        mock_creds.expired = True  # Start with expired credentials
        mock_creds.project_id = "project-1"
        mock_creds.quota_project_id = "project-1"

        credentials = {"type": "service_account", "project_id": "project-1"}

        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "project-1")
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id="project-1",
                    custom_llm_provider="vertex_ai",
                )

            assert mock_refresh.called
            assert token == "refreshed-token"
            assert project == "project-1"

            # Verify cache was updated with refreshed credentials
            cache_key = (json.dumps(credentials), "project-1")
            assert cache_key in vertex_base._credentials_project_mapping
            cached_entry = vertex_base._credentials_project_mapping[cache_key]
            assert isinstance(cached_entry, tuple)
            cached_creds, cached_project = cached_entry
            assert cached_creds.token == "refreshed-token"
            assert not cached_creds.expired
            assert cached_project == "project-1"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_cache_with_different_project_id_combinations(self, is_async):
        """Test caching behavior with different project_id parameter combinations"""
        vertex_base = VertexBase()

        mock_creds = MagicMock()
        mock_creds.token = "token-1"
        mock_creds.expired = False
        mock_creds.project_id = "cred-project"
        mock_creds.quota_project_id = "cred-project"

        credentials = {"type": "service_account", "project_id": "cred-project"}

        with patch.object(
            vertex_base, "load_auth", return_value=(mock_creds, "cred-project")
        ):
            # First call with explicit project_id
            if is_async:
                token1, project1 = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id="explicit-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token1, project1 = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id="explicit-project",
                    custom_llm_provider="vertex_ai",
                )

            # Second call with None project_id (should use credential project)
            if is_async:
                token2, project2 = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )
            else:
                token2, project2 = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,
                    custom_llm_provider="vertex_ai",
                )

            assert token1 == "token-1"
            assert project1 == "explicit-project"  # Should use explicit project_id
            assert token2 == "token-1"
            assert project2 == "cred-project"  # Should use credential project_id

            # Verify separate cache entries
            explicit_cache_key = (json.dumps(credentials), "explicit-project")
            none_cache_key = (json.dumps(credentials), None)
            resolved_cache_key = (json.dumps(credentials), "cred-project")

            assert explicit_cache_key in vertex_base._credentials_project_mapping
            assert none_cache_key in vertex_base._credentials_project_mapping
            assert resolved_cache_key in vertex_base._credentials_project_mapping

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_project_id_resolution_and_caching_core_issue(self, is_async):
        """
        When user doesn't provide project_id, system should resolve it from credentials
        and cache the resolved project_id for future calls without calling load_auth again.
        """
        vertex_base = VertexBase()

        mock_creds = MagicMock()
        mock_creds.token = "token-from-creds"
        mock_creds.expired = False
        mock_creds.project_id = "resolved-from-credentials"
        mock_creds.quota_project_id = "resolved-from-credentials"

        # User provides credentials but NO project_id (this is the key scenario)
        credentials = {"type": "service_account"}

        with patch.object(
            vertex_base,
            "load_auth",
            return_value=(mock_creds, "resolved-from-credentials"),
        ) as mock_load_auth:

            # First call: User provides NO project_id, should resolve from credentials
            if is_async:
                token1, project1 = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,  # Key: user doesn't provide project_id
                    custom_llm_provider="vertex_ai",
                )
            else:
                token1, project1 = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,  # Key: user doesn't provide project_id
                    custom_llm_provider="vertex_ai",
                )

            # Should have called load_auth once to resolve project_id
            assert mock_load_auth.call_count == 1
            assert token1 == "token-from-creds"
            assert project1 == "resolved-from-credentials"

            # Verify cache contains both the original key and resolved key
            original_cache_key = (json.dumps(credentials), None)
            resolved_cache_key = (json.dumps(credentials), "resolved-from-credentials")

            assert original_cache_key in vertex_base._credentials_project_mapping
            assert resolved_cache_key in vertex_base._credentials_project_mapping

            # Both should contain the tuple with resolved project_id
            original_entry = vertex_base._credentials_project_mapping[
                original_cache_key
            ]
            resolved_entry = vertex_base._credentials_project_mapping[
                resolved_cache_key
            ]

            assert isinstance(original_entry, tuple)
            assert isinstance(resolved_entry, tuple)
            assert original_entry[1] == "resolved-from-credentials"
            assert resolved_entry[1] == "resolved-from-credentials"

            # Second call: Same scenario - should use cache and NOT call load_auth again
            if is_async:
                token2, project2 = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id=None,  # Still no project_id provided
                    custom_llm_provider="vertex_ai",
                )
            else:
                token2, project2 = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id=None,  # Still no project_id provided
                    custom_llm_provider="vertex_ai",
                )

            # Should NOT have called load_auth again (still 1 call total)
            assert mock_load_auth.call_count == 1
            assert token2 == "token-from-creds"
            assert project2 == "resolved-from-credentials"

            # Third call: Now user provides the resolved project_id explicitly
            # This should also use cache (the resolved_cache_key)
            if is_async:
                token3, project3 = await vertex_base._ensure_access_token_async(
                    credentials=credentials,
                    project_id="resolved-from-credentials",  # Explicit resolved project_id
                    custom_llm_provider="vertex_ai",
                )
            else:
                token3, project3 = vertex_base._ensure_access_token(
                    credentials=credentials,
                    project_id="resolved-from-credentials",  # Explicit resolved project_id
                    custom_llm_provider="vertex_ai",
                )

            # Should still NOT have called load_auth again (cache hit)
            assert mock_load_auth.call_count == 1
            assert token3 == "token-from-creds"
            assert project3 == "resolved-from-credentials"

    @pytest.mark.parametrize(
        "api_base, vertex_location, expected",
        [
            (None, "us-central1", "https://us-central1-aiplatform.googleapis.com"),
            (None, "global", "https://aiplatform.googleapis.com"),
            (
                "https://us-central1-aiplatform.googleapis.com",
                "us-central1",
                "https://us-central1-aiplatform.googleapis.com",
            ),
            (
                "https://aiplatform.googleapis.com",
                "global",
                "https://aiplatform.googleapis.com",
            ),
            (
                "https://us-central1-aiplatform.googleapis.com",
                "global",
                "https://us-central1-aiplatform.googleapis.com",
            ),
            (
                "https://aiplatform.googleapis.com",
                "us-central1",
                "https://aiplatform.googleapis.com",
            ),
        ],
    )
    def test_get_api_base(self, api_base, vertex_location, expected):
        vertex_base = VertexBase()
        assert (
            vertex_base.get_api_base(api_base=api_base, vertex_location=vertex_location)
            == expected
        ), f"Expected {expected} with api_base {api_base} and vertex_location {vertex_location}"

    @pytest.mark.parametrize(
        "api_base, custom_llm_provider, gemini_api_key, endpoint, stream, auth_header, url, model, expected_auth_header, expected_url",
        [
            # Test case 1: Gemini with custom API base
            (
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
                "gemini",
                "test-api-key",
                "generateContent",
                False,
                None,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
                "gemini-2.5-flash-lite",
                {"x-goog-api-key": "test-api-key"},
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
            ),
            # Test case 2: Gemini with custom API base and streaming
            (
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
                "gemini",
                "test-api-key",
                "generateContent",
                True,
                None,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
                "gemini-2.5-flash-lite",
                {"x-goog-api-key": "test-api-key"},
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?alt=sse",
            ),
            # Test case 3: Non-Gemini provider with custom API base
            (
                "https://custom-vertex-api.com",
                "vertex_ai",
                None,
                "generateContent",
                False,
                "Bearer token123",
                "https://aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini-pro:generateContent",
                "gemini-pro",
                "Bearer token123",
                "https://custom-vertex-api.com:generateContent",
            ),
            # Test case 4: No API base provided (should return original values)
            (
                None,
                "gemini",
                "test-api-key",
                "generateContent",
                False,
                "Bearer token123",
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
                "gemini-2.5-flash-lite",
                "Bearer token123",
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
            ),
            # Test case 5: Gemini without API key (should raise ValueError)
            (
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
                "gemini",
                None,
                "generateContent",
                False,
                None,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
                "gemini-2.5-flash-lite",
                None,  # This should raise an exception
                None,
            ),
        ],
    )
    def test_check_custom_proxy(
        self,
        api_base,
        custom_llm_provider,
        gemini_api_key,
        endpoint,
        stream,
        auth_header,
        url,
        model,
        expected_auth_header,
        expected_url,
    ):
        """Test the _check_custom_proxy method for handling custom API base URLs"""
        vertex_base = VertexBase()

        if custom_llm_provider == "gemini" and api_base and gemini_api_key is None:
            # Test case 5: Should raise ValueError for Gemini without API key
            with pytest.raises(ValueError, match="Missing gemini_api_key"):
                vertex_base._check_custom_proxy(
                    api_base=api_base,
                    custom_llm_provider=custom_llm_provider,
                    gemini_api_key=gemini_api_key,
                    endpoint=endpoint,
                    stream=stream,
                    auth_header=auth_header,
                    url=url,
                    model=model,
                )
        else:
            # Test cases 1-4: Should work correctly
            result_auth_header, result_url = vertex_base._check_custom_proxy(
                api_base=api_base,
                custom_llm_provider=custom_llm_provider,
                gemini_api_key=gemini_api_key,
                endpoint=endpoint,
                stream=stream,
                auth_header=auth_header,
                url=url,
                model=model,
            )

            assert (
                result_auth_header == expected_auth_header
            ), f"Expected auth_header {expected_auth_header}, got {result_auth_header}"
            assert (
                result_url == expected_url
            ), f"Expected URL {expected_url}, got {result_url}"

    def test_check_custom_proxy_gemini_url_construction(self):
        """Test that Gemini URLs are constructed correctly with custom API base"""
        vertex_base = VertexBase()

        # Test various Gemini models with custom API base
        test_cases = [
            (
                "gemini-2.5-flash-lite",
                "generateContent",
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
            ),
            (
                "gemini-2.5-pro",
                "generateContent",
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
            ),
            (
                "gemini-1.5-flash",
                "streamGenerateContent",
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:streamGenerateContent",
            ),
        ]

        for model, endpoint, expected_url in test_cases:
            _, result_url = vertex_base._check_custom_proxy(
                api_base="https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
                custom_llm_provider="gemini",
                gemini_api_key="test-api-key",
                endpoint=endpoint,
                stream=False,
                auth_header=None,
                url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{endpoint}",
                model=model,
            )

            assert (
                result_url == expected_url
            ), f"Expected {expected_url}, got {result_url} for model {model}"

    def test_check_custom_proxy_streaming_parameter(self):
        """Test that streaming parameter correctly adds ?alt=sse to URLs"""
        vertex_base = VertexBase()

        # Test with streaming enabled
        _, result_url_streaming = vertex_base._check_custom_proxy(
            api_base="https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
            custom_llm_provider="gemini",
            gemini_api_key="test-api-key",
            endpoint="generateContent",
            stream=True,
            auth_header=None,
            url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
            model="gemini-2.5-flash-lite",
        )

        expected_streaming_url = "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?alt=sse"
        assert (
            result_url_streaming == expected_streaming_url
        ), f"Expected {expected_streaming_url}, got {result_url_streaming}"

        # Test with streaming disabled
        _, result_url_no_streaming = vertex_base._check_custom_proxy(
            api_base="https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
            custom_llm_provider="gemini",
            gemini_api_key="test-api-key",
            endpoint="generateContent",
            stream=False,
            auth_header=None,
            url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
            model="gemini-2.5-flash-lite",
        )

        expected_no_streaming_url = "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent"
        assert (
            result_url_no_streaming == expected_no_streaming_url
        ), f"Expected {expected_no_streaming_url}, got {result_url_no_streaming}"

    @pytest.mark.parametrize(
        "api_base, custom_llm_provider, gemini_api_key, endpoint, stream, auth_header, url, model, expected_auth_header, expected_url",
        [
            # Test case 1: Gemini with custom API base
            (
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
                "gemini",
                "test-api-key",
                "generateContent",
                False,
                None,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
                "gemini-2.5-flash-lite",
                {"x-goog-api-key": "test-api-key"},
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
            ),
            # Test case 2: Gemini with custom API base and streaming
            (
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta",
                "gemini",
                "test-api-key",
                "generateContent",
                True,
                None,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
                "gemini-2.5-flash-lite",
                {"x-goog-api-key": "test-api-key"},
                "https://proxy.example.com/generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?alt=sse",
            ),
        ],
    )
    def test_check_custom_proxy_minimal_gemini_key_param(
        self,
        api_base,
        custom_llm_provider,
        gemini_api_key,
        endpoint,
        stream,
        auth_header,
        url,
        model,
        expected_auth_header,
        expected_url,
    ):
        """Single focused test to ensure ?key is appended (and &alt=sse for streaming)."""
        vertex_base = VertexBase()
        result_auth_header, result_url = vertex_base._check_custom_proxy(
            api_base=api_base,
            custom_llm_provider=custom_llm_provider,
            gemini_api_key=gemini_api_key,
            endpoint=endpoint,
            stream=stream,
            auth_header=auth_header,
            url=url,
            model=model,
        )
        assert result_auth_header == expected_auth_header
        assert result_url == expected_url

    def test_credentials_from_identity_pool_implementation(self):
        """Test the actual implementation of _credentials_from_identity_pool"""
        vertex_base = VertexBase()
        json_obj = {"type": "external_account", "audience": "test"}
        scopes = ["https://www.googleapis.com/auth/cloud-platform"]

        # Mock the credentials object
        mock_creds = MagicMock()
        mock_creds.requires_scopes = True
        mock_creds.with_scopes.return_value = "scoped_creds"

        # Mock the identity_pool module
        with patch("google.auth.identity_pool.Credentials") as MockCredentials:
            MockCredentials.from_info.return_value = mock_creds

            # Call the method
            result = vertex_base._credentials_from_identity_pool(json_obj, scopes)

            # Verify calls
            MockCredentials.from_info.assert_called_once_with(json_obj)
            mock_creds.with_scopes.assert_called_once_with(scopes)
            assert result == "scoped_creds"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_oauth2_credentials_from_gemini_cli(self, is_async):
        """
        Test that OAuth2 credentials from Gemini CLI are properly handled.

        Gemini CLI OAuth2 credentials include fields like:
        - access_token
        - refresh_token
        - scope (or scopes)
        - token_type
        - id_token
        - expiry_date

        These credentials should be properly parsed and can be refreshed without errors.
        See: https://github.com/BerriAI/litellm/issues/XXXX
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials as returned by Gemini CLI (json serialized)
        oauth2_credentials = {
            "access_token": "ya29.a0AfB_byC...",
            "refresh_token": "1//0eBa...",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
            "expiry": 1750549200,  # Unix timestamp
        }

        # Mock credentials object that simulates Google OAuth2 credentials
        mock_creds = MagicMock(spec=google.oauth2.credentials.Credentials)
        mock_creds.token = "ya29.a0AfB_byC..."
        mock_creds.expired = True  # Start expired to test refresh
        mock_creds.project_id = "test-project"
        mock_creds.quota_project_id = "test-project"
        mock_creds.refresh_token = "1//0eBa..."
        mock_creds.token_uri = "https://oauth2.googleapis.com/token"
        mock_creds.scopes = {"https://www.googleapis.com/auth/cloud-platform"}

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            return_value=mock_creds,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=oauth2_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=oauth2_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            # Verify that the credentials were properly created with all fields
            assert token == "refreshed-token"
            assert project == "test-project"
            assert mock_refresh.called

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_oauth2_credentials_string_format(self, is_async):
        """
        Test that OAuth2 credentials passed as a JSON string are properly handled.

        When credentials are passed as a string (e.g., from environment variable),
        they should be parsed and all OAuth2 fields should be properly extracted.
        """
        import google.oauth2.credentials
        from datetime import datetime

        vertex_base = VertexBase()

        # OAuth2 credentials as a JSON string (simulating env var or file content)
        oauth2_credentials_json = json.dumps({
            "access_token": "ya29.a0AfB_byC...",
            "refresh_token": "1//0eBa...",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
            "expiry": 1750549200,  # Unix timestamp
        })

        # Mock credentials object
        mock_creds = MagicMock(spec=google.oauth2.credentials.Credentials)
        mock_creds.token = "ya29.a0AfB_byC..."
        mock_creds.expired = False
        mock_creds.project_id = "test-project"
        mock_creds.quota_project_id = "test-project"
        mock_creds.refresh_token = "1//0eBa..."
        mock_creds.token_uri = "https://oauth2.googleapis.com/token"
        mock_creds.scopes = {"https://www.googleapis.com/auth/cloud-platform"}

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            return_value=mock_creds,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=oauth2_credentials_json,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=oauth2_credentials_json,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            assert token == "ya29.a0AfB_byC..."
            assert project == "test-project"
            # Verify refresh was called (since the method calls refresh_auth)
            assert mock_refresh.called

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_credentials_missing_fields(self, is_async):
        """
        Test OAuth2 credentials from Gemini CLI with missing token_uri, client_id, and client_secret.

        Gemini CLI OAuth2 credentials typically include:
        - access_token
        - refresh_token
        - scope
        - token_type
        - id_token
        - expiry_date

        But are MISSING:
        - token_uri
        - client_id
        - client_secret

        This test verifies that:
        1. OAuth2 credentials from Gemini CLI are properly parsed
        2. Default values are provided for missing fields (token_uri, client_id, client_secret)
        3. Credentials can be refreshed without errors
        4. The credentials work correctly in the VertexBase.load_auth method
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials from Gemini CLI - MISSING token_uri, client_id, client_secret
        # This is the exact format that Gemini CLI produces
        gemini_cli_credentials = {
            "access_token": "ya29.a0AfB_byC-gemini-cli-token...",
            "refresh_token": "1//0egemini-cli-refresh-token...",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.gemini-cli-id-token...",
            "expiry_date": 1750549200,  # Unix timestamp
        }

        # Create a real credentials object to test the actual implementation
        creds = google.oauth2.credentials.Credentials(
            token=gemini_cli_credentials["access_token"],
            refresh_token=gemini_cli_credentials["refresh_token"],
            token_uri="https://oauth2.googleapis.com/token",  # Default value
            client_id="dummy_client_id",  # Default value
            client_secret="dummy_client_secret",  # Default value
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        creds.expiry = None  # Not expired initially

        # Mock refresh_auth to verify it's called (without actually making HTTP requests)
        with patch.object(
            vertex_base, "refresh_auth"
        ) as mock_refresh:
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=gemini_cli_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=gemini_cli_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            # Verify token was extracted correctly
            assert token == "ya29.a0AfB_byC-gemini-cli-token..."
            assert project == "test-project"

            # Verify refresh was called (this tests that credentials can be refreshed)
            assert mock_refresh.called

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_string_credentials_missing_fields(self, is_async):
        """
        Test OAuth2 credentials passed as a JSON string from Gemini CLI.

        This test verifies that when credentials are passed as a JSON string
        (which is common when reading from environment variables or files),
        missing fields are properly handled with defaults.
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials as a JSON string (simulating env var or file content from Gemini CLI)
        # NOTE: This is MISSING token_uri, client_id, and client_secret
        oauth2_credentials_json = json.dumps({
            "access_token": "ya29.a0AfB_byC-gemini-cli-string...",
            "refresh_token": "1//0e-gemini-cli-string-refresh...",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.string-format-id-token...",
            "expiry_date": 1750549200,  # Unix timestamp - note: uses expiry_date not expiry
        })

        # Create a real credentials object to test the actual implementation
        creds = google.oauth2.credentials.Credentials(
            token="ya29.a0AfB_byC-gemini-cli-string...",
            refresh_token="1//0e-gemini-cli-string-refresh...",
            token_uri="https://oauth2.googleapis.com/token",  # Default value should be applied
            client_id="dummy_client_id",  # Default value should be applied
            client_secret="dummy_client_secret",  # Default value should be applied
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        creds.expiry = None  # Not expired initially

        # Mock refresh_auth to verify it's called (without actually making HTTP requests)
        with patch.object(
            vertex_base, "refresh_auth"
        ) as mock_refresh:
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=oauth2_credentials_json,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=oauth2_credentials_json,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            # Verify token was extracted correctly
            assert token == "ya29.a0AfB_byC-gemini-cli-string..."
            assert project == "test-project"

            # Verify refresh was called (this tests that credentials can be refreshed)
            assert mock_refresh.called

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_with_partial_fields(self, is_async):
        """
        Test OAuth2 credentials with various combinations of missing fields.

        This test ensures the implementation handles all edge cases of missing
        OAuth2 fields that Gemini CLI might produce.

        Key behavior: refresh_auth should only be called when credentials have a refresh_token.
        Credentials without a refresh_token (e.g., short-lived access tokens) should not
        attempt to refresh as it would fail.
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # Test case 1: Only access_token (minimal case)
        # refresh_auth should NOT be called because there's no refresh_token
        minimal_credentials = {
            "access_token": "ya29.a0AfB_minimal-token...",
        }

        # Mock refresh_auth to verify it's called (without actually making HTTP requests)
        with patch.object(vertex_base, "refresh_auth") as mock_refresh:
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=minimal_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=minimal_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            assert token == "ya29.a0AfB_minimal-token..."
            assert project == "test-project"
            # Credentials without refresh_token should NOT trigger refresh_auth
            assert not mock_refresh.called

        # Test case 2: access_token + refresh_token only
        # refresh_auth SHOULD be called because there is a refresh_token
        partial_credentials = {
            "access_token": "ya29.a0AfB_partial-token...",
            "refresh_token": "1//0e-partial-refresh...",
        }

        # Mock refresh_auth to verify it's called (without actually making HTTP requests)
        with patch.object(vertex_base, "refresh_auth") as mock_refresh2:
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=partial_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=partial_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            assert token == "ya29.a0AfB_partial-token..."
            assert project == "test-project"
            # Credentials with refresh_token SHOULD trigger refresh_auth
            assert mock_refresh2.called

    def test_oauth2_credentials_default_values_in_constructor(self):
        """
        Test that _credentials_from_oauth2_dict applies correct default values.

        This is a unit test for the internal method to verify default values
        are applied when token_uri, client_id, and client_secret are missing.
        """
        vertex_base = VertexBase()

        # OAuth2 credentials missing token_uri, client_id, client_secret
        oauth2_dict = {
            "access_token": "test-access-token",
            "refresh_token": "test-refresh-token",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
        }

        # Call the internal method directly
        creds = vertex_base._credentials_from_oauth2_dict(
            oauth2_dict, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

        # Verify default values were applied
        assert creds.token == "test-access-token"
        assert creds.refresh_token == "test-refresh-token"
        assert creds.token_uri == "https://oauth2.googleapis.com/token"
        assert creds.client_id == "dummy_client_id"
        assert creds.client_secret == "dummy_client_secret"

    def test_oauth2_token_method_default_values_in_constructor(self):
        """
        Test that _credentials_from_oauth2_token applies correct default values.

        This tests the fallback method that handles credentials passed as a string.
        """
        vertex_base = VertexBase()

        # OAuth2 credentials as a dict (missing token_uri, client_id, client_secret)
        oauth2_dict = {
            "access_token": "test-access-token-string",
            "refresh_token": "test-refresh-token-string",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
        }

        # Call the internal method directly
        creds = vertex_base._credentials_from_oauth2_token(oauth2_dict)

        # Verify default values were applied
        assert creds.token == "test-access-token-string"
        assert creds.refresh_token == "test-refresh-token-string"
        assert creds.token_uri == "https://oauth2.googleapis.com/token"
        # client_id and client_secret should be None when using _credentials_from_oauth2_token
        # (this method doesn't apply dummy defaults, unlike _credentials_from_oauth2_dict)

    def test_credentials_from_identity_pool_no_scopes_needed(self):
        """Test _credentials_from_identity_pool when scopes are not needed"""
        vertex_base = VertexBase()
        json_obj = {"type": "external_account", "audience": "test"}
        scopes = ["https://www.googleapis.com/auth/cloud-platform"]

        # Mock the credentials object
        mock_creds = MagicMock()
        mock_creds.requires_scopes = False  # Scopes not required

        # Mock the identity_pool module
        with patch("google.auth.identity_pool.Credentials") as MockCredentials:
            MockCredentials.from_info.return_value = mock_creds

            # Call the method
            result = vertex_base._credentials_from_identity_pool(json_obj, scopes)

            # Verify calls
            MockCredentials.from_info.assert_called_once_with(json_obj)
            mock_creds.with_scopes.assert_not_called()
            assert result == mock_creds

    def test_credentials_from_identity_pool_with_aws_implementation(self):
        """Test the actual implementation of _credentials_from_identity_pool_with_aws"""
        vertex_base = VertexBase()
        json_obj = {
            "type": "external_account",
            "credential_source": {"environment_id": "aws1"},
        }
        scopes = ["https://www.googleapis.com/auth/cloud-platform"]

        # Mock the credentials object
        mock_creds = MagicMock()
        mock_creds.requires_scopes = True
        mock_creds.with_scopes.return_value = "scoped_creds"

        # Mock the aws module
        with patch("google.auth.aws.Credentials") as MockCredentials:
            MockCredentials.from_info.return_value = mock_creds

            # Call the method
            result = vertex_base._credentials_from_identity_pool_with_aws(
                json_obj, scopes
            )

            # Verify calls
            MockCredentials.from_info.assert_called_once_with(json_obj)
            mock_creds.with_scopes.assert_called_once_with(scopes)
            assert result == "scoped_creds"

    @patch("google.oauth2.credentials.Credentials")
    def test_credentials_from_oauth2_token(self, mock_creds_class):
        vertex_base = VertexBase()
        token = "fake-oauth2-token"
        mock_creds = MagicMock()
        mock_creds_class.return_value = mock_creds

        result = vertex_base._credentials_from_oauth2_token(token)

        mock_creds_class.assert_called_once_with(token=token)
        assert result == mock_creds

    @patch("google.oauth2.credentials.Credentials")
    def test_credentials_from_oauth2_dict(self, mock_creds_class):
        vertex_base = VertexBase()
        oauth2_dict = {
            "access_token": "fake-access-token",
            "refresh_token": "fake-refresh-token",
            "client_id": "fake-client-id",
            "client_secret": "fake-client-secret",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
        scopes = ["https://www.googleapis.com/auth/cloud-platform"]
        mock_creds = MagicMock()
        mock_creds_class.return_value = mock_creds

        result = vertex_base._credentials_from_oauth2_dict(oauth2_dict, scopes)

        mock_creds_class.assert_called_once_with(
            token="fake-access-token",
            refresh_token="fake-refresh-token",
            token_uri="https://oauth2.googleapis.com/token",
            client_id="fake-client-id",
            client_secret="fake-client-secret",
            scopes=scopes,
        )
        assert result == mock_creds

    @patch("google.oauth2.credentials.Credentials")
    def test_load_auth_oauth2_token(self, mock_creds_class):
        vertex_base = VertexBase()
        token = "fake-oauth2-token"
        mock_creds = MagicMock()
        mock_creds.quota_project_id = None
        mock_creds.project_id = None
        mock_creds_class.return_value = mock_creds

        with patch.object(vertex_base, "refresh_auth") as mock_refresh:
            creds, project_id = vertex_base.load_auth(credentials=token, project_id="test-project")

        mock_creds_class.assert_called_once_with(token=token)
        mock_refresh.assert_called_once_with(mock_creds)
        assert creds == mock_creds
        assert project_id == "test-project"

    @patch("google.oauth2.credentials.Credentials")
    def test_load_auth_oauth2_dict(self, mock_creds_class):
        vertex_base = VertexBase()
        oauth2_dict = {
            "access_token": "fake-access-token",
            "refresh_token": "fake-refresh-token",
            "client_id": "fake-client-id",
            "client_secret": "fake-client-secret",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
        mock_creds = MagicMock()
        mock_creds.quota_project_id = None
        mock_creds.project_id = "test-project"
        mock_creds_class.return_value = mock_creds

        with patch.object(vertex_base, "refresh_auth") as mock_refresh:
            creds, project_id = vertex_base.load_auth(credentials=oauth2_dict, project_id=None)

        mock_creds_class.assert_called_once_with(
            token="fake-access-token",
            refresh_token="fake-refresh-token",
            token_uri="https://oauth2.googleapis.com/token",
            client_id="fake-client-id",
            client_secret="fake-client-secret",
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        mock_refresh.assert_called_once_with(mock_creds)
        assert creds == mock_creds
        assert project_id == "test-project"

    @patch("google.oauth2.credentials.Credentials")
    def test_load_auth_oauth2_json_string_detection(self, mock_creds_class):
        """
        Test that OAuth2 credentials with access_token field are correctly detected
        when provided as a JSON string, and NOT parsed as service account credentials.

        This verifies the fix for the issue where OAuth2 credentials with access_token
        might have been incorrectly treated as service account credentials due to
        presence of type field or other service account-like fields.
        """
        vertex_base = VertexBase()

        # OAuth2 credentials as JSON string with access_token field
        # This should be detected as OAuth2, NOT as service account
        oauth2_json_string = json.dumps({
            "access_token": "fake-oauth2-access-token",
            "refresh_token": "fake-oauth2-refresh-token",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "fake-oauth2-client-id",
            "client_secret": "fake-oauth2-client-secret",
            # Note: OAuth2 credentials might also have a "type" field
            # that could be confused with service_account if not handled correctly
            "type": "authorized_user",
        })

        mock_creds = MagicMock()
        mock_creds.quota_project_id = None
        mock_creds.project_id = "oauth2-project"
        mock_creds_class.return_value = mock_creds

        with patch.object(vertex_base, "refresh_auth") as mock_refresh, \
             patch.object(vertex_base, "_credentials_from_service_account") as mock_service_account:

            creds, project_id = vertex_base.load_auth(
                credentials=oauth2_json_string,
                project_id=None
            )

        # Verify OAuth2 credentials were used
        mock_creds_class.assert_called_once_with(
            token="fake-oauth2-access-token",
            refresh_token="fake-oauth2-refresh-token",
            token_uri="https://oauth2.googleapis.com/token",
            client_id="fake-oauth2-client-id",
            client_secret="fake-oauth2-client-secret",
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )

        # Verify service account credentials were NOT used
        # This is the key assertion - OAuth2 with access_token should
        # be detected BEFORE falling through to service account
        mock_service_account.assert_not_called()

        mock_refresh.assert_called_once_with(mock_creds)
        assert creds == mock_creds
        assert project_id == "oauth2-project"

    @patch("google.oauth2.credentials.Credentials")
    def test_load_auth_oauth2_json_string_without_type_field(self, mock_creds_class):
        """
        Test that OAuth2 credentials with only access_token field (no type field)
        are correctly detected when provided as a JSON string.

        This is the minimal OAuth2 credentials format that should always be
        detected as OAuth2 credentials.
        """
        vertex_base = VertexBase()

        # Minimal OAuth2 credentials as JSON string - only access_token
        # No type field, which should still be detected as OAuth2
        oauth2_json_string = json.dumps({
            "access_token": "fake-oauth2-access-token-minimal",
        })

        mock_creds = MagicMock()
        mock_creds.quota_project_id = None
        mock_creds.project_id = "minimal-oauth2-project"
        mock_creds_class.return_value = mock_creds

        with patch.object(vertex_base, "refresh_auth") as mock_refresh, \
             patch.object(vertex_base, "_credentials_from_service_account") as mock_service_account:

            creds, project_id = vertex_base.load_auth(
                credentials=oauth2_json_string,
                project_id="minimal-oauth2-project"
            )

        # Verify OAuth2 credentials were used with default values for missing fields
        mock_creds_class.assert_called_once_with(
            token="fake-oauth2-access-token-minimal",
            refresh_token=None,
            token_uri="https://oauth2.googleapis.com/token",
            client_id="dummy_client_id",
            client_secret="dummy_client_secret",
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )

        # Verify service account credentials were NOT used
        mock_service_account.assert_not_called()

        mock_refresh.assert_called_once_with(mock_creds)
        assert creds == mock_creds
        assert project_id == "minimal-oauth2-project"

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_oauth2_credentials_from_gemini_cli(self, is_async):
        """
        Test that OAuth2 credentials from Gemini CLI are properly handled.

        Gemini CLI OAuth2 credentials include fields like:
        - access_token
        - refresh_token
        - scope (or scopes)
        - token_type
        - id_token
        - expiry_date

        These credentials should be properly parsed and can be refreshed without errors.
        See: https://github.com/BerriAI/litellm/issues/XXXX
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials as returned by Gemini CLI (json serialized)
        oauth2_credentials = {
            "access_token": "ya29.a0AfB_byC...",
            "refresh_token": "1//0eBa...",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
            "expiry": 1750549200,  # Unix timestamp
        }

        # Mock credentials object that simulates Google OAuth2 credentials
        mock_creds = MagicMock(spec=google.oauth2.credentials.Credentials)
        mock_creds.token = "ya29.a0AfB_byC..."
        mock_creds.expired = True  # Start expired to test refresh
        mock_creds.project_id = "test-project"
        mock_creds.quota_project_id = "test-project"
        mock_creds.refresh_token = "1//0eBa..."
        mock_creds.token_uri = "https://oauth2.googleapis.com/token"
        mock_creds.scopes = {"https://www.googleapis.com/auth/cloud-platform"}

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            return_value=mock_creds,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=oauth2_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=oauth2_credentials,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            # Verify that the credentials were properly created with all fields
            assert token == "refreshed-token"
            assert project == "test-project"
            assert mock_refresh.called

    @pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
    @pytest.mark.asyncio
    async def test_oauth2_credentials_string_format(self, is_async):
        """
        Test that OAuth2 credentials passed as a JSON string are properly handled.

        When credentials are passed as a string (e.g., from environment variable),
        they should be parsed and all OAuth2 fields should be properly extracted.
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials as a JSON string (simulating env var or file content)
        oauth2_credentials_json = json.dumps({
            "access_token": "ya29.a0AfB_byC...",
            "refresh_token": "1//0eBa...",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
            "expiry": 1750549200,  # Unix timestamp
        })

        # Mock credentials object
        mock_creds = MagicMock(spec=google.oauth2.credentials.Credentials)
        mock_creds.token = "ya29.a0AfB_byC..."
        mock_creds.expired = False
        mock_creds.project_id = "test-project"
        mock_creds.quota_project_id = "test-project"
        mock_creds.refresh_token = "1//0eBa..."
        mock_creds.token_uri = "https://oauth2.googleapis.com/token"
        mock_creds.scopes = {"https://www.googleapis.com/auth/cloud-platform"}

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            return_value=mock_creds,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:
            if is_async:
                token, project = await vertex_base._ensure_access_token_async(
                    credentials=oauth2_credentials_json,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )
            else:
                token, project = vertex_base._ensure_access_token(
                    credentials=oauth2_credentials_json,
                    project_id="test-project",
                    custom_llm_provider="vertex_ai",
                )

            assert token == "ya29.a0AfB_byC..."
            assert project == "test-project"
            # Verify refresh was called (since the method calls refresh_auth)
            assert mock_refresh.called

    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_missing_fields_end_to_end(self):
        """
        End-to-end test for OAuth2 credentials from Gemini CLI with missing fields.

        This test verifies the exact scenario that was failing:
        - OAuth2 credentials from Gemini CLI have access_token, refresh_token, scope,
          token_type, id_token, and expiry_date fields
        - BUT are MISSING token_uri, client_id, and client_secret

        This test ensures:
        1. OAuth2 credentials from Gemini CLI are properly parsed
        2. Default values are provided for missing fields (token_uri, client_id, client_secret)
        3. Credentials with refresh_token can be refreshed without errors
        4. Credentials without refresh_token don't cause errors when load_auth is called
        5. The credentials work correctly in the VertexBase.load_auth method
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # The exact format that Gemini CLI produces - MISSING token_uri, client_id, client_secret
        gemini_cli_credentials = {
            "access_token": "ya29.a0AfB_gemini-cli-oauth2-token",
            "refresh_token": "1//0egemini-cli-refresh-token",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.gemini-cli",
            "expiry_date": 1750549200,  # Unix timestamp
        }

        # Track the credentials object that was created and the kwargs passed to it
        created_credentials = None
        captured_kwargs = None

        def mock_credentials_init(*args, **kwargs):
            nonlocal created_credentials, captured_kwargs
            captured_kwargs = kwargs.copy()
            creds = MagicMock()
            creds.token = kwargs.get("token", None)
            creds.refresh_token = kwargs.get("refresh_token", None)
            creds.token_uri = kwargs.get("token_uri", None)
            creds.client_id = kwargs.get("client_id", None)
            creds.client_secret = kwargs.get("client_secret", None)
            creds.scopes = kwargs.get("scopes", None)
            creds.expired = True  # Start expired to test refresh
            creds.project_id = "test-project"
            creds.quota_project_id = "test-project"
            created_credentials = creds
            return creds

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            side_effect=mock_credentials_init,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            # Test 1: load_auth with full OAuth2 credentials (dict format)
            creds, project_id = vertex_base.load_auth(
                credentials=gemini_cli_credentials,
                project_id="test-project"
            )

            # Verify the credentials object was created
            assert created_credentials is not None

            # Verify the kwargs captured show correct token values
            assert captured_kwargs.get("token") == "ya29.a0AfB_gemini-cli-oauth2-token"
            assert captured_kwargs.get("refresh_token") == "1//0egemini-cli-refresh-token"

            # Verify default values were applied for missing fields
            # These fields should have default values, not None
            assert captured_kwargs.get("token_uri") == "https://oauth2.googleapis.com/token"
            assert captured_kwargs.get("client_id") == "dummy_client_id"
            assert captured_kwargs.get("client_secret") == "dummy_client_secret"

            # Verify the correct scopes were applied
            assert captured_kwargs.get("scopes") == ["https://www.googleapis.com/auth/cloud-platform"]

            # Verify project_id was passed through
            assert project_id == "test-project"

            # Verify refresh was called (because credentials have refresh_token)
            assert mock_refresh.called
            # The returned creds should have the refreshed token
            assert creds.token == "refreshed-token"

    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_without_refresh_token_end_to_end(self):
        """
        Test that OAuth2 credentials WITHOUT refresh_token work correctly.

        When credentials don't have a refresh_token (e.g., short-lived access tokens
        or tokens from certain OAuth flows), load_auth should not attempt to refresh
        and should not raise an error.
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials from Gemini CLI WITHOUT refresh_token
        # This simulates a short-lived access token scenario
        credentials_without_refresh = {
            "access_token": "ya29.a0AfB_short-lived-token",
            # NO refresh_token field
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.short-lived",
            "expiry_date": 1750549200,
        }

        # Track the credentials object that was created and the kwargs passed to it
        created_credentials = None
        captured_kwargs = None

        def mock_credentials_init(*args, **kwargs):
            nonlocal created_credentials, captured_kwargs
            captured_kwargs = kwargs.copy()
            creds = MagicMock()
            creds.token = kwargs.get("token", None)
            creds.refresh_token = kwargs.get("refresh_token", None)
            creds.token_uri = kwargs.get("token_uri", None)
            creds.client_id = kwargs.get("client_id", None)
            creds.client_secret = kwargs.get("client_secret", None)
            creds.scopes = kwargs.get("scopes", None)
            creds.expired = False
            creds.project_id = "test-project"
            creds.quota_project_id = "test-project"
            created_credentials = creds
            return creds

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            side_effect=mock_credentials_init,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            # Test: load_auth should work without refresh_token and NOT call refresh_auth
            creds, project_id = vertex_base.load_auth(
                credentials=credentials_without_refresh,
                project_id="test-project"
            )

            # Verify credentials were created
            assert created_credentials is not None
            assert created_credentials.token == "ya29.a0AfB_short-lived-token"
            assert created_credentials.refresh_token is None

            # Verify default values were still applied
            assert captured_kwargs.get("token_uri") == "https://oauth2.googleapis.com/token"
            assert captured_kwargs.get("client_id") == "dummy_client_id"
            assert captured_kwargs.get("client_secret") == "dummy_client_secret"

            # CRITICAL: Verify refresh_auth was NOT called (no refresh_token means no refresh)
            assert not mock_refresh.called

            # Verify we still get the credentials and project_id
            assert creds is not None
            assert project_id == "test-project"

    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_string_format_with_missing_fields(self):
        """
        Test OAuth2 credentials as a JSON string with missing fields.

        This verifies the fix works when credentials are passed as a JSON string
        (common when using environment variables or reading from files).
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # OAuth2 credentials as JSON string - MISSING token_uri, client_id, client_secret
        credentials_json = json.dumps({
            "access_token": "ya29.a0AfB_json-string-token",
            "refresh_token": "1//0e-json-refresh-token",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.json-string",
            "expiry_date": 1750549200,
        })

        created_credentials = None
        captured_kwargs = None

        def mock_credentials_init(*args, **kwargs):
            nonlocal created_credentials, captured_kwargs
            captured_kwargs = kwargs.copy()
            creds = MagicMock()
            creds.token = kwargs.get("token", None)
            creds.refresh_token = kwargs.get("refresh_token", None)
            creds.token_uri = kwargs.get("token_uri", None)
            creds.client_id = kwargs.get("client_id", None)
            creds.client_secret = kwargs.get("client_secret", None)
            creds.scopes = kwargs.get("scopes", None)
            creds.expired = True
            creds.project_id = "test-project"
            creds.quota_project_id = "test-project"
            created_credentials = creds
            return creds

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            side_effect=mock_credentials_init,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            # Test with JSON string credentials
            creds, project_id = vertex_base.load_auth(
                credentials=credentials_json,
                project_id="test-project"
            )

            # Verify default values were applied
            assert captured_kwargs.get("token_uri") == "https://oauth2.googleapis.com/token"
            assert captured_kwargs.get("client_id") == "dummy_client_id"
            assert captured_kwargs.get("client_secret") == "dummy_client_secret"

            # Verify refresh was called
            assert mock_refresh.called

    @pytest.mark.asyncio
    async def test_gemini_cli_oauth2_end_to_end_with_refresh(self):
        """
        Complete end-to-end test for OAuth2 credentials with refresh_token.

        This test verifies the complete flow:
        1. Credentials are loaded from a dict (Gemini CLI format)
        2. Default values are applied for missing fields
        3. Credentials are refreshed successfully
        4. The refreshed token is returned correctly
        """
        import google.oauth2.credentials

        vertex_base = VertexBase()

        # Complete Gemini CLI OAuth2 credentials
        gemini_cli_credentials = {
            "access_token": "ya29.a0AfB_initial-token",
            "refresh_token": "1//0e-initial-refresh",
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer",
            "id_token": "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.complete",
            "expiry_date": 1750549200,
        }

        created_credentials = None

        def mock_credentials_init(*args, **kwargs):
            nonlocal created_credentials
            creds = MagicMock()
            creds.token = kwargs.get("token", None)
            creds.refresh_token = kwargs.get("refresh_token", None)
            creds.token_uri = kwargs.get("token_uri", None)
            creds.client_id = kwargs.get("client_id", None)
            creds.client_secret = kwargs.get("client_secret", None)
            creds.scopes = kwargs.get("scopes", None)
            creds.expired = True  # Start expired
            creds.project_id = "test-project"
            creds.quota_project_id = "test-project"
            created_credentials = creds
            return creds

        with patch.object(
            google.oauth2.credentials,
            "Credentials",
            side_effect=mock_credentials_init,
        ), patch.object(vertex_base, "refresh_auth") as mock_refresh:

            def mock_refresh_impl(creds):
                creds.token = "ya29.a0AfB_refreshed-token"
                creds.expired = False

            mock_refresh.side_effect = mock_refresh_impl

            # Call load_auth which should trigger refresh
            creds, project_id = vertex_base.load_auth(
                credentials=gemini_cli_credentials,
                project_id="test-project"
            )

            # Verify refresh was called
            assert mock_refresh.called

            # Verify the refresh updated the token
            assert creds.token == "ya29.a0AfB_refreshed-token"
            assert creds.expired is False

            # Verify project_id was resolved
            assert project_id == "test-project"