"""
Type definitions for Gemini CLI integration.

This module provides TypedDict definitions for interacting with Google's Gemini CLI
and Cloud Code API for model interactions.
"""

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from typing_extensions import NotRequired, Required, TypedDict


class CloudCodeRole(str, Enum):
    """Role types for Cloud Code content."""

    USER = "user"
    MODEL = "model"
    SYSTEM = "system"


class CloudCodeContentType(str, Enum):
    """Type of content in Cloud Code messages."""

    TEXT = "text"
    CODE = "code"
    FILE = "file"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class CloudCodeFinishReason(str, Enum):
    """Reasons for stopping content generation."""

    STOP = "stop"
    MAX_TOKENS = "max_tokens"
    SAFETY = "safety"
    RECITATION = "recitation"
    LANGUAGE = "language"
    OTHER = "other"


class CloudCodeRoleEnum(TypedDict):
    """Role of the message sender in a conversation."""

    role: Required[Literal["user", "model", "system"]]


class CloudCodeTextContent(TypedDict, total=False):
    """Text content within a message."""

    type: Required[Literal["text"]]
    text: Required[str]


class CloudCodeCodeContent(TypedDict, total=False):
    """Code content within a message."""

    type: Required[Literal["code"]]
    code: Required[str]
    language: Optional[str]
    filename: Optional[str]


class CloudCodeFileContent(TypedDict, total=False):
    """File content within a message."""

    type: Required[Literal["file"]]
    file_uri: Required[str]
    mime_type: Optional[str]
    filename: Optional[str]


class CloudCodeImageContent(TypedDict, total=False):
    """Image content within a message."""

    type: Required[Literal["image"]]
    image_uri: Required[str]
    mime_type: Optional[str]


class CloudCodeAudioContent(TypedDict, total=False):
    """Audio content within a message."""

    type: Required[Literal["audio"]]
    audio_uri: Required[str]
    mime_type: Optional[str]


class CloudCodeVideoContent(TypedDict, total=False):
    """Video content within a message."""

    type: Required[Literal["video"]]
    video_uri: Required[str]
    mime_type: Optional[str]


CloudCodeContentValue = Union[
    CloudCodeTextContent,
    CloudCodeCodeContent,
    CloudCodeFileContent,
    CloudCodeImageContent,
    CloudCodeAudioContent,
    CloudCodeVideoContent,
    dict,
]


class CloudCodeContent(TypedDict, total=False):
    """
    Content representation for Cloud Code API.

    Represents a single message or content part in a conversation with Gemini CLI.
    Supports various content types including text, code, files, images, audio, and video.

    Example:
        {
            "type": "text",
            "text": "Hello, how can I help you today?"
        }
    """

    type: Required[Literal["text", "code", "file", "image", "audio", "video"]]
    text: str
    code: str
    language: str
    filename: str
    file_uri: str
    image_uri: str
    audio_uri: str
    video_uri: str
    mime_type: str


class CloudCodeMessage(TypedDict, total=False):
    """
    A single message in a Cloud Code conversation.

    Contains the role of the sender and the content of the message.
    """

    role: Required[Literal["user", "model", "system"]]
    content: Required[Union[str, List[CloudCodeContentValue]]]


class CloudCodeGenerationConfig(TypedDict, total=False):
    """
    Configuration for content generation.

    Controls how Gemini generates responses including temperature, top-p sampling,
    maximum output tokens, and other generation parameters.

    Example:
        {
            "temperature": 0.7,
            "max_output_tokens": 1024,
            "top_p": 0.95,
            "top_k": 40
        }
    """

    temperature: float
    """
    Temperature controls randomness in sampling.
    Lower values make output more deterministic, higher values increase creativity.
    Range: 0.0 to 2.0, default is typically 0.7.
    """

    max_output_tokens: int
    """
    Maximum number of tokens to generate in the response.
    Use this to limit response length for cost control.
    """

    top_p: float
    """
    Nucleus sampling probability threshold.
    Only tokens comprising the top 'p' probability mass are considered.
    Range: 0.0 to 1.0, default is typically 0.95.
    """

    top_k: int
    """
    Top-k sampling parameter.
    Only the top 'k' most probable tokens are considered for sampling.
    Range: 1 to 100, default is typically 40.
    """

    stop_sequences: List[str]
    """
    Sequences that, when generated, will stop further token generation.
    """

    candidate_count: int
    """
    Number of candidate responses to generate.
    Currently typically limited to 1 for standard requests.
    """

    response_mime_type: str
    """
    MIME type for the response format.
    Useful for requesting JSON schema responses.
    Example: "application/json"
    """

    response_schema: Dict[str, Any]
    """
    Schema for structured output when response_mime_type is set.
    """


class CloudCodeSafetySettings(TypedDict, total=False):
    """
    Safety settings for content generation.

    Controls the thresholds for blocking content across different safety categories.

    Example:
        {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_ONLY_HIGH"
        }
    """

    category: Required[str]
    """
    The safety category to configure.
    Values: HARM_CATEGORY_HATE_SPEECH, HARM_CATEGORY_DANGEROUS_CONTENT,
            HARM_CATEGORY_HARASSMENT, HARM_CATEGORY_SEXUALLY_EXPLICIT
    """

    threshold: Required[str]
    """
    Blocking threshold for the category.
    Values: BLOCK_ONLY_HIGH, BLOCK_MEDIUM_AND_ABOVE, BLOCK_LOW_AND_ABOVE, BLOCK_NONE
    """


class CloudCodeToolConfig(TypedDict, total=False):
    """
    Configuration for tool use in generation.

    Enables and configures function calling capabilities for Gemini.
    """

    function_calling_config: Dict[str, Any]
    """
    Configuration for automatic function calling.
    """


class WrappedCloudCodeRequest(TypedDict, total=False):
    """
    Wrapped request to the Cloud Code API.

    The complete request structure sent to Gemini CLI's Cloud Code API endpoint.
    Contains model configuration, messages, and generation settings.

    Example:
        {
            "model": "gemini-2.0-flash-exp",
            "contents": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Help me write a Python function"}]
                }
            ],
            "generation_config": {
                "temperature": 0.7,
                "max_output_tokens": 1024
            }
        }
    """

    model: Required[str]
    """
    The model identifier to use for generation.
    Example: "gemini-2.0-flash-exp", "gemini-1.5-pro"
    """

    contents: Required[List[CloudCodeMessage]]
    """
    The conversation history and current request.
    Each message contains a role and content.
    """

    generation_config: Optional[CloudCodeGenerationConfig]
    """
    Configuration for how the model should generate content.
    """

    safety_settings: Optional[List[CloudCodeSafetySettings]]
    """
    Safety configuration for the request.
    """

    tool_config: Optional[CloudCodeToolConfig]
    """
    Tool/function calling configuration.
    """

    system_instruction: Optional[CloudCodeMessage]
    """
    System instruction that applies to the entire conversation.
    """


class CloudCodeUsageMetadata(TypedDict, total=False):
    """
    Token usage metadata for a generation request.

    Tracks the number of tokens used in the prompt and response.
    """

    prompt_token_count: Required[int]
    """
    Number of tokens in the prompt.
    """

    candidates_token_count: Required[int]
    """
    Number of tokens in the generated response.
    """

    total_token_count: Required[int]
    """
    Total number of tokens used (prompt + response).
    """

    prompt_tokens_details: Optional[List[Dict[str, Any]]]
    """
    Breakdown of prompt tokens by type.
    """

    candidates_tokens_details: Optional[List[Dict[str, Any]]]
    """
    Breakdown of response tokens by type.
    """


class CloudCodeCitation(TypedDict, total=False):
    """
    Citation information for generated content.

    References sources used in generating the response.
    """

    start_index: int
    """
    Start index of the cited text in the response.
    """

    end_index: int
    """
    End index of the cited text in the response.
    """

    source_id: str
    """
    Identifier of the cited source.
    """


class CloudCodeGroundingCitation(TypedDict, total=False):
    """
    Grounding citation for Google Search augmented responses.

    Reference to web search results used in generation.
    """

    web_search_query: str
    """
    The web search query that found this citation.
    """

    uri: str
    """
    URI of the referenced web source.
    """

    title: str
    """
    Title of the referenced source.
    """


class CloudCodeFinishDetails(TypedDict, total=False):
    """
    Details about why generation finished.

    Explains the reason for stopping token generation.
    """

    type: Required[Literal["stop", "max_tokens", "safety", "recitation", "language", "other"]]
    """
    The reason generation stopped.
    """

    safety_ratings: Optional[List[Dict[str, Any]]]
    """
    Safety ratings that triggered any content filtering.
    """


class CloudCodeCandidate(TypedDict, total=False):
    """
    A single generated response candidate.

    Contains the generated content and metadata about the generation.
    """

    content: Required[CloudCodeMessage]
    """
    The generated message content.
    """

    finish_reason: Optional[Literal["stop", "max_tokens", "safety", "recitation", "language", "other"]]
    """
    Reason generation stopped.
    """

    finish_reason_message: Optional[str]
    """
    Human-readable message about why generation stopped.
    """

    safety_ratings: Optional[List[Dict[str, Any]]]
    """
    Safety ratings for the generated content.
    """

    citation_metadata: Optional[Dict[str, Any]]
    """
    Metadata about citations in the response.
    """

    grounding_attributions: Optional[List[CloudCodeGroundingCitation]]
    """
    Grounding attributions from Google Search.
    """

    token_count: Optional[int]
    """
    Token count for this candidate.
    """


class WrappedCloudCodeResponse(TypedDict, total=False):
    """
    Wrapped response from the Cloud Code API.

    The complete response structure returned by Gemini CLI's Cloud Code API.
    Contains generated candidates and usage metadata.

    Example:
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "content": [{"type": "text", "text": "Here is a Python function..."}]
                    },
                    "finish_reason": "stop",
                    "safety_ratings": []
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 25,
                "candidates_token_count": 150,
                "total_token_count": 175
            }
        }
    """

    candidates: Required[List[CloudCodeCandidate]]
    """
    List of generated response candidates.
    """

    usage_metadata: Optional[CloudCodeUsageMetadata]
    """
    Token usage information for the request.
    """

    model_version: Optional[str]
    """
    Version of the model that generated the response.
    """

    response_id: Optional[str]
    """
    Unique identifier for this response.
    """

    prompt_feedback: Optional[Dict[str, Any]]
    """
    Feedback about the prompt, including any safety concerns.
    """


class OAuth2CredentialsDict(TypedDict, total=False):
    """
    OAuth2 credentials structure for Gemini CLI authentication.

    Contains the credentials needed to authenticate with Google's OAuth2
    for accessing Gemini CLI and Cloud Code API.

    Example:
        {
            "client_id": "123456789-abc.apps.googleusercontent.com",
            "client_secret": "GOCSPX-xxxxx",
            "refresh_token": "1//0gxxxxx",
            "token_uri": "https://oauth2.googleapis.com/token",
            "scopes": ["https://www.googleapis.com/auth/cloud-platform"]
        }
    """

    client_id: Required[str]
    """
    The OAuth2 client ID.
    Typically ends with .apps.googleusercontent.com
    """

    client_secret: Required[str]
    """
    The OAuth2 client secret.
    """

    refresh_token: Required[str]
    """
    The refresh token used to obtain new access tokens.
    """

    access_token: Optional[str]
    """
    The current access token.
    Typically short-lived and refreshed using the refresh_token.
    """

    token_uri: Optional[str]
    """
    The token endpoint URI.
    Default: "https://oauth2.googleapis.com/token"
    """

    token_type: Optional[str]
    """
    The token type.
    Default: "Bearer"
    """

    scopes: Optional[List[str]]
    """
    List of OAuth2 scopes requested.
    Common scope: "https://www.googleapis.com/auth/cloud-platform"
    """

    expiry: Optional[str]
    """
    When the current access token expires.
    ISO 8601 format timestamp.
    """


class GeminiCLIErrorCode(str, Enum):
    """Error codes specific to Gemini CLI operations."""

    AUTHENTICATION_ERROR = "authentication_error"
    AUTHORIZATION_ERROR = "authorization_error"
    QUOTA_EXCEEDED = "quota_exceeded"
    RATE_LIMITED = "rate_limited"
    MODEL_NOT_FOUND = "model_not_found"
    INVALID_REQUEST = "invalid_request"
    CONTENT_FILTERED = "content_filtered"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    INTERNAL_ERROR = "internal_error"
    NOT_IMPLEMENTED = "not_implemented"


class GeminiCLIErrorDetails(TypedDict, total=False):
    """
    Detailed error information for Gemini CLI operations.

    Provides structured error information for debugging and handling
    specific error conditions.

    Example:
        {
            "code": "authentication_error",
            "message": "Failed to authenticate with Google OAuth2",
            "details": {
                "error": "invalid_grant",
                "error_description": "Token has been revoked"
            }
        }
    """

    code: Required[GeminiCLIErrorCode]
    """
    The error code categorizing the type of error.
    """

    message: Required[str]
    """
    Human-readable error message describing the issue.
    """

    details: Optional[Dict[str, Any]]
    """
    Additional error details specific to the failure.
    May include upstream API error information.
    """

    retryable: bool
    """
    Whether the request can be retried.
    True for rate limits, timeouts; False for auth errors, invalid requests.
    """

    status_code: Optional[int]
    """
    HTTP status code from the upstream API, if available.
    """

    request_id: Optional[str]
    """
    Request identifier for tracing the error.
    """


class GeminiCLIError(Exception):
    """Base exception for Gemini CLI specific errors."""

    def __init__(
        self,
        message: str,
        code: Optional[GeminiCLIErrorCode] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        self.message = message
        self.code = code or GeminiCLIErrorCode.INTERNAL_ERROR
        self.details = details or {}
        super().__init__(self.message)


class GeminiCLIAuthenticationError(GeminiCLIError):
    """Raised when authentication with Google OAuth2 fails."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(
            message=message,
            code=GeminiCLIErrorCode.AUTHENTICATION_ERROR,
            details=details,
            **kwargs,
        )


class GeminiCLIAuthorizationError(GeminiCLIError):
    """Raised when authorization to access the resource is denied."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(
            message=message,
            code=GeminiCLIErrorCode.AUTHORIZATION_ERROR,
            details=details,
            **kwargs,
        )


class GeminiCLIRateLimitError(GeminiCLIError):
    """Raised when rate limits are exceeded."""

    def __init__(self, message: str, retry_after: Optional[float] = None, **kwargs):
        details = {"retry_after": retry_after} if retry_after else {}
        super().__init__(
            message=message,
            code=GeminiCLIErrorCode.RATE_LIMITED,
            details=details,
            **kwargs,
        )


class GeminiCLIContentFilteredError(GeminiCLIError):
    """Raised when generated content is filtered for safety reasons."""

    def __init__(
        self,
        message: str,
        safety_ratings: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ):
        details = {"safety_ratings": safety_ratings} if safety_ratings else {}
        super().__init__(
            message=message,
            code=GeminiCLIErrorCode.CONTENT_FILTERED,
            details=details,
            **kwargs,
        )


class GeminiCLIToolExecutionError(GeminiCLIError):
    """Raised when tool/function execution fails."""

    def __init__(
        self,
        message: str,
        tool_name: Optional[str] = None,
        tool_input: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details: Dict[str, Any] = {}
        if tool_name:
            details["tool_name"] = tool_name
        if tool_input:
            details["tool_input"] = tool_input
        super().__init__(
            message=message,
            code=GeminiCLIErrorCode.TOOL_EXECUTION_ERROR,
            details=details,
            **kwargs,
        )


class GeminiCLITimeoutError(GeminiCLIError):
    """Raised when a request times out."""

    def __init__(self, message: str, timeout: Optional[float] = None, **kwargs):
        details = {"timeout": timeout} if timeout else {}
        super().__init__(
            message=message,
            code=GeminiCLIErrorCode.TIMEOUT,
            details=details,
            **kwargs,
        )


# Re-export enums for convenience
__all__ = [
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
]
