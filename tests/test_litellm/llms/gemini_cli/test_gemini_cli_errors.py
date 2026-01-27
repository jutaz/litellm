"""Tests for Gemini CLI error handling.

Tests error handling for various failure scenarios:
- HTTP status errors
- Authentication errors
- Rate limiting
- Content filtering
- Timeout handling
- Connection errors
- Invalid responses
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from litellm.llms.gemini_cli.chat.handler import GeminiCLIChatHandler
from litellm.llms.gemini_cli.types import (
    GeminiCLIAuthenticationError,
    GeminiCLIAuthorizationError,
    GeminiCLIContentFilteredError,
    GeminiCLIError,
    GeminiCLIErrorCode,
    GeminiCLIRateLimitError,
    GeminiCLITimeoutError,
    GeminiCLIToolExecutionError,
)


class TestGeminiCLIErrorTypes:
    """Tests for Gemini CLI error types."""

    def test_gemini_cli_error_default_code(self):
        """Test GeminiCLIError defaults to INTERNAL_ERROR code."""
        error = GeminiCLIError("Test error message")

        assert error.message == "Test error message"
        assert error.code == GeminiCLIErrorCode.INTERNAL_ERROR
        assert error.details == {}

    def test_gemini_cli_error_custom_code(self):
        """Test GeminiCLIError with custom code."""
        error = GeminiCLIError(
            "Test error",
            code=GeminiCLIErrorCode.AUTHENTICATION_ERROR,
            details={"key": "value"}
        )

        assert error.code == GeminiCLIErrorCode.AUTHENTICATION_ERROR
        assert error.details == {"key": "value"}

    def test_gemini_cli_error_string_representation(self):
        """Test GeminiCLIError string representation."""
        error = GeminiCLIError("Test error message")

        assert "Test error message" in str(error)

    def test_gemini_cli_authentication_error(self):
        """Test GeminiCLIAuthenticationError properties."""
        error = GeminiCLIAuthenticationError(
            "Auth failed",
            details={"error": "invalid_grant"}
        )

        assert error.code == GeminiCLIErrorCode.AUTHENTICATION_ERROR
        assert "Auth failed" in str(error)

    def test_gemini_cli_authorization_error(self):
        """Test GeminiCLIAuthorizationError properties."""
        error = GeminiCLIAuthorizationError(
            "Access denied",
            details={"permission": "missing"}
        )

        assert error.code == GeminiCLIErrorCode.AUTHORIZATION_ERROR

    def test_gemini_cli_rate_limit_error(self):
        """Test GeminiCLIRateLimitError with retry_after."""
        error = GeminiCLIRateLimitError(
            "Rate limited",
            retry_after=60.0
        )

        assert error.code == GeminiCLIErrorCode.RATE_LIMITED
        assert error.details["retry_after"] == 60.0

    def test_gemini_cli_content_filtered_error(self):
        """Test GeminiCLIContentFilteredError with safety ratings."""
        safety_ratings = [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "BLOCKED"}]
        error = GeminiCLIContentFilteredError(
            "Content filtered",
            safety_ratings=safety_ratings
        )

        assert error.code == GeminiCLIErrorCode.CONTENT_FILTERED
        assert error.details["safety_ratings"] == safety_ratings

    def test_gemini_cli_tool_execution_error(self):
        """Test GeminiCLIToolExecutionError with tool info."""
        error = GeminiCLIToolExecutionError(
            "Tool failed",
            tool_name="get_weather",
            tool_input={"location": "NYC"}
        )

        assert error.code == GeminiCLIErrorCode.TOOL_EXECUTION_ERROR
        assert error.details["tool_name"] == "get_weather"

    def test_gemini_cli_timeout_error(self):
        """Test GeminiCLITimeoutError with timeout value."""
        error = GeminiCLITimeoutError(
            "Request timed out",
            timeout=30.0
        )

        assert error.code == GeminiCLIErrorCode.TIMEOUT
        assert error.details["timeout"] == 30.0

    def test_error_code_enum_values(self):
        """Test all error code enum values."""
        assert GeminiCLIErrorCode.AUTHENTICATION_ERROR == "authentication_error"
        assert GeminiCLIErrorCode.AUTHORIZATION_ERROR == "authorization_error"
        assert GeminiCLIErrorCode.QUOTA_EXCEEDED == "quota_exceeded"
        assert GeminiCLIErrorCode.RATE_LIMITED == "rate_limited"
        assert GeminiCLIErrorCode.MODEL_NOT_FOUND == "model_not_found"
        assert GeminiCLIErrorCode.INVALID_REQUEST == "invalid_request"
        assert GeminiCLIErrorCode.CONTENT_FILTERED == "content_filtered"
        assert GeminiCLIErrorCode.TIMEOUT == "timeout"
        assert GeminiCLIErrorCode.CONNECTION_ERROR == "connection_error"
        assert GeminiCLIErrorCode.INTERNAL_ERROR == "internal_error"


class TestGeminiCLIErrorHandling:
    """Tests for error handling in the handler."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_error_has_message_and_code(self):
        """Test that error has message and code."""
        error = GeminiCLIError(
            "Test error message",
            code=GeminiCLIErrorCode.AUTHENTICATION_ERROR
        )

        assert error.message == "Test error message"
        assert error.code == GeminiCLIErrorCode.AUTHENTICATION_ERROR

    def test_error_with_details(self):
        """Test error with details dictionary."""
        details = {"status_code": 401, "retryable": True}
        error = GeminiCLIError(
            "Auth failed",
            code=GeminiCLIErrorCode.AUTHENTICATION_ERROR,
            details=details
        )

        assert error.details["status_code"] == 401
        assert error.details["retryable"] is True

    def test_auth_error_is_specific_type(self):
        """Test that auth error is a specific exception type."""
        error = GeminiCLIAuthenticationError(
            "Authentication failed",
            details={"reason": "invalid_token"}
        )

        assert isinstance(error, GeminiCLIError)
        assert error.code == GeminiCLIErrorCode.AUTHENTICATION_ERROR

    def test_rate_limit_error_has_retry_after(self):
        """Test rate limit error has retry_after in details."""
        error = GeminiCLIRateLimitError(
            "Rate limited",
            retry_after=30.0
        )

        assert error.details["retry_after"] == 30.0

    def test_content_filtered_error_has_safety_ratings(self):
        """Test content filtered error has safety ratings."""
        ratings = [{"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "BLOCKED"}]
        error = GeminiCLIContentFilteredError(
            "Content filtered",
            safety_ratings=ratings
        )

        assert error.details["safety_ratings"] == ratings

    def test_timeout_error_has_timeout_value(self):
        """Test timeout error has timeout value."""
        error = GeminiCLITimeoutError(
            "Request timed out",
            timeout=60.0
        )

        assert error.details["timeout"] == 60.0


class TestGeminiCLIContentFiltering:
    """Tests for content filtering detection and handling."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    def test_detect_safety_finish_reason(self):
        """Test detection of safety finish reason."""
        response = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "safety",
                    "safety_ratings": [
                        {
                            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                            "probability": "BLOCKED"
                        }
                    ]
                }
            ]
        }

        # The handler should detect this as content filtering
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert result.choices[0].finish_reason == "content_filter"

    def test_detect_recitation_finish_reason(self):
        """Test detection of recitation finish reason."""
        response = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": []},
                    "finish_reason": "recitation"
                }
            ]
        }

        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        # Recitation should be mapped to stop
        assert result.choices[0].finish_reason == "stop"

    def test_vpc_sc_detection_from_error_code(self, handler):
        """Test VPC-SC detection from error response."""
        response = {
            "error": {
                "code": "SECURITY_POLICY_VIOLATED",
                "message": "Access denied by VPC Service Controls"
            }
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is True

    def test_vpc_sc_detection_from_error_message(self, handler):
        """Test VPC-SC detection from error message."""
        response = {
            "error": {
                "code": 403,
                "message": "SECURITY_POLICY_VIOLATED: Access denied"
            }
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is True

    def test_vpc_sc_detection_from_safety_ratings(self, handler):
        """Test VPC-SC detection from safety ratings."""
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

    def test_vpc_sc_not_affected(self, handler):
        """Test when user is not affected by VPC-SC."""
        response = {
            "candidates": [
                {
                    "finish_reason": "stop"
                }
            ]
        }

        result = handler._is_vpc_sc_affected_user(response=response)

        assert result is False


class TestGeminiCLITimeoutHandling:
    """Tests for timeout handling."""

    def test_timeout_error_has_correct_code(self):
        """Test timeout error has correct error code."""
        error = GeminiCLITimeoutError(
            "Request timed out",
            timeout=30.0
        )

        assert error.code == GeminiCLIErrorCode.TIMEOUT
        assert error.details["timeout"] == 30.0


class TestGeminiCLIInvalidResponseHandling:
    """Tests for handling invalid responses."""

    def test_error_with_json_decode_issue(self):
        """Test error handling for JSON decode issues."""
        error = GeminiCLIError(
            "Failed to parse response",
            code=GeminiCLIErrorCode.INTERNAL_ERROR,
            details={"reason": "json_decode_error"}
        )

        assert error.code == GeminiCLIErrorCode.INTERNAL_ERROR
        assert "json_decode_error" in error.details["reason"]


class TestGeminiCLIToolErrors:
    """Tests for tool execution error handling."""

    def test_tool_execution_error_attributes(self):
        """Test GeminiCLIToolExecutionError has correct attributes."""
        error = GeminiCLIToolExecutionError(
            "Tool execution failed",
            tool_name="test_tool",
            tool_input={"param": "value"}
        )

        assert error.code == GeminiCLIErrorCode.TOOL_EXECUTION_ERROR
        assert error.details["tool_name"] == "test_tool"
        assert error.details["tool_input"] == {"param": "value"}

    def test_tool_execution_error_without_details(self):
        """Test GeminiCLIToolExecutionError without optional details."""
        error = GeminiCLIToolExecutionError("Tool execution failed")

        assert error.code == GeminiCLIErrorCode.TOOL_EXECUTION_ERROR
        assert "tool_name" not in error.details


class TestGeminiCLIErrorEdgeCases:
    """Tests for edge cases in error handling."""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing."""
        return GeminiCLIChatHandler()

    @pytest.mark.asyncio
    async def test_connection_error(self, handler):
        """Test handling of connection errors."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ConnectError("Connection failed"))

        request = {
            "contents": [
                {"role": "user", "content": [{"type": "text", "text": "Hello!"}]}
            ]
        }

        with pytest.raises(GeminiCLIError):
            await handler.ahandle_request(
                model="gemini-2.0-flash-exp",
                request=request,
                async_httpx_client=mock_client,
            )

    @pytest.mark.asyncio
    async def test_timeout_error(self, handler):
        """Test handling of timeout errors."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.TimeoutException("Timeout"))

        request = {
            "contents": [
                {"role": "user", "content": [{"type": "text", "text": "Hello!"}]}
            ]
        }

        with pytest.raises(GeminiCLIError):
            await handler.ahandle_request(
                model="gemini-2.0-flash-exp",
                request=request,
                async_httpx_client=mock_client,
            )

    def test_error_details_preserved(self):
        """Test that error details are preserved in exceptions."""
        original_details = {
            "status_code": 500,
            "response": "Internal error",
            "extra_info": "test"
        }

        error = GeminiCLIError(
            "Test error",
            details=original_details
        )

        assert error.details == original_details

    def test_multiple_error_codes(self):
        """Test error code enum has all expected values."""
        expected_codes = [
            "authentication_error",
            "authorization_error",
            "quota_exceeded",
            "rate_limited",
            "model_not_found",
            "invalid_request",
            "content_filtered",
            "tool_execution_error",
            "timeout",
            "connection_error",
            "internal_error",
            "not_implemented",
        ]

        actual_codes = [code.value for code in GeminiCLIErrorCode]

        for expected in expected_codes:
            assert expected in actual_codes
