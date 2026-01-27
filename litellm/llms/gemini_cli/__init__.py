"""
Gemini CLI module for LiteLLM.

This module provides integration with Google's Gemini CLI for model interactions.
"""

from .types import *
from .chat.handler import *
from .chat.transformation import GeminiCLIConfig, GeminiCLITransformation

__all__ = [
    # Types
    "CloudCodeRole",
    "CloudCodeContentType",
    "CloudCodeFinishReason",
    "CloudCodeRoleEnum",
    "CloudCodeTextContent",
    "CloudCodeCodeContent",
    "CloudCodeFileContent",
    "CloudCodeImageContent",
    "CloudCodeAudioContent",
    "CloudCodeVideoContent",
    "CloudCodeContent",
    "CloudCodeContentValue",
    "CloudCodeMessage",
    "CloudCodeGenerationConfig",
    "CloudCodeSafetySettings",
    "CloudCodeToolConfig",
    "WrappedCloudCodeRequest",
    "CloudCodeUsageMetadata",
    "CloudCodeCitation",
    "CloudCodeGroundingCitation",
    "CloudCodeFinishDetails",
    "CloudCodeCandidate",
    "WrappedCloudCodeResponse",
    "OAuth2CredentialsDict",
    "GeminiCLIErrorCode",
    "GeminiCLIErrorDetails",
    "GeminiCLIError",
    "GeminiCLIAuthenticationError",
    "GeminiCLIAuthorizationError",
    "GeminiCLIRateLimitError",
    "GeminiCLIContentFilteredError",
    "GeminiCLIToolExecutionError",
    "GeminiCLITimeoutError",
    # Chat
    "GeminiCLIChatHandler",
    "GeminiCLITransformation",
    # Config
    "GeminiCLIConfig",
]
