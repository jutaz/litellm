"""
Handler for Gemini CLI chat interactions.

This module handles the actual communication with Gemini CLI's Cloud Code API.
"""

import json
import os
import uuid
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
    cast,
)

import httpx

from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES

from ..types import (
    CloudCodeContentValue,
    CloudCodeMessage,
    GeminiCLIError,
    GeminiCLIAuthenticationError,
    WrappedCloudCodeRequest,
    WrappedCloudCodeResponse,
)

# Import LiteLLMLoggingObj and related types for runtime use
# This is needed for isinstance checks and other runtime type operations
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.types.utils import ModelResponse, ModelResponseStream

if TYPE_CHECKING:
    LoggingClass = LiteLLMLoggingObj
else:
    # At runtime, LoggingClass can be used for isinstance checks
    # Note: LiteLLMLoggingObj is the actual Logging class from litellm_logging module
    LoggingClass = LiteLLMLoggingObj


class _GeminiCLIStreamResponseIterator:
    """
    Iterator for Gemini CLI SSE streaming responses.

    Parses Server-Sent Events (SSE) format from Gemini CLI Cloud Code API.
    """

    def __init__(
        self,
        streaming_response: Any,
        sync_stream: bool = False,
    ):
        self._streaming_response = streaming_response
        self._sync_stream = sync_stream
        self._buffer = ""
        self._done = False
        self._pending_events: List[Dict[str, Any]] = []

    def _parse_sse_event(self, line: str) -> Optional[Dict[str, Any]]:
        """
        Parse a single SSE event line.

        SSE format: "data: <json_payload>"
        """
        line = line.strip()
        if not line:
            return None

        if line.startswith("data: "):
            data_content = line[6:]
            try:
                return json.loads(data_content)
            except json.JSONDecodeError:
                verbose_logger.warning(
                    f"Failed to parse SSE data: {data_content}"
                )
                return None

        return None

    def _parse_chunk(self, chunk: str) -> List[Dict[str, Any]]:
        """
        Parse a raw chunk from the streaming response.
        Handles multi-line SSE events and incomplete JSON.

        Returns:
            List of all events parsed from the chunk.
        """
        self._buffer += chunk

        lines = self._buffer.split("\n")
        self._buffer = lines[-1]
        events = []

        for line in lines[:-1]:
            event = self._parse_sse_event(line)
            if event is not None:
                events.append(event)

        return events

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._done:
            raise StopIteration

        if not self._sync_stream:
            raise NotImplementedError(
                "Sync iteration requires sync_stream=True for _GeminiCLIStreamResponseIterator"
            )

        # First, yield any pending events from previous chunks
        if self._pending_events:
            return self._pending_events.pop(0)

        # Read new chunks and buffer events
        for chunk in self._streaming_response:
            events = self._parse_chunk(chunk)
            if events:
                # Add all but the first event to pending queue
                self._pending_events.extend(events[1:])
                return events[0]

        self._done = True
        raise StopIteration

    def __aiter__(self) -> AsyncIterator[Dict[str, Any]]:
        return self

    async def __anext__(self) -> Dict[str, Any]:
        if self._done:
            raise StopAsyncIteration

        if self._sync_stream:
            raise NotImplementedError(
                "Async iteration requires sync_stream=False for _GeminiCLIStreamResponseIterator"
            )

        # First, yield any pending events from previous chunks
        if self._pending_events:
            return self._pending_events.pop(0)

        # Read new chunks and buffer events
        async for chunk in self._streaming_response:
            events = self._parse_chunk(chunk)
            if events:
                # Add all but the first event to pending queue
                self._pending_events.extend(events[1:])
                return events[0]

        # No more chunks and no events found - stream is done
        self._done = True
        raise StopAsyncIteration

    def close(self) -> None:
        """Close the iterator and any underlying resources."""
        self._done = True
        self._buffer = ""
        self._pending_events.clear()


class GeminiCLIChatHandler(VertexBase):
    """
    Handler for Gemini CLI chat interactions.

    Handles communication with Gemini CLI's Cloud Code API for model interactions.
    Inherits from VertexBase for OAuth2 credentials handling.

    Note: Gemini CLI uses a local server (localhost:8080) instead of Vertex AI servers.
    The main differences from Vertex AI:
    - API endpoint: localhost:8080 vs aiplatform.googleapis.com
    - Request format: Cloud Code API format vs standard Gemini format
    - Authentication: OAuth2 via ~/.gemini/oauth_creds.json
    """

    # Default API endpoint for Gemini CLI Cloud Code API
    DEFAULT_API_BASE = "http://localhost:8080"

    # Override credential file location for Gemini CLI OAuth2 credentials
    _gemini_cli_credentials_path: str = "~/.gemini/oauth_creds.json"

    # Environment variable for custom credentials path (similar to GOOGLE_APPLICATION_CREDENTIALS)
    _gemini_cli_credentials_env_var: str = "GEMINI_CLI_CREDENTIALS_PATH"

    def __init__(self, **kwargs):
        """
        Initialize the Gemini CLI chat handler.

        Args:
            **kwargs: Additional keyword arguments.
        """
        VertexBase.__init__(self)
        self.async_handler: Optional[AsyncHTTPHandler] = None
        self.sync_handler: Optional[HTTPHandler] = None

    def _get_gemini_cli_credentials_path(self) -> str:
        """
        Get the absolute path to the Gemini CLI OAuth credentials file.

        Checks for GEMINI_CLI_CREDENTIALS_PATH environment variable first,
        then falls back to the default ~/.gemini/oauth_creds.json path.

        Returns:
            Absolute path to the OAuth credentials file
        """
        # First check for environment variable override
        env_credentials_path = os.environ.get(self._gemini_cli_credentials_env_var)
        if env_credentials_path:
            verbose_logger.debug(
                f"Gemini CLI: Using credentials from GEMINI_CLI_CREDENTIALS_PATH: {env_credentials_path}"
            )
            return os.path.abspath(os.path.expanduser(env_credentials_path))

        # Fall back to default path
        return os.path.abspath(os.path.expanduser(self._gemini_cli_credentials_path))

    def load_auth(
        self,
        credentials: Optional[VERTEX_CREDENTIALS_TYPES],
        project_id: Optional[str],
    ) -> Tuple[Any, str]:
        """
        Load authentication credentials for Gemini CLI.

        This method overrides VertexBase.load_auth to first check for
        Gemini CLI's OAuth2 credentials file (~/.gemini/oauth_creds.json)
        when no explicit credentials are provided.

        Args:
            credentials: Optional explicit credentials dict or path
            project_id: Optional project ID

        Returns:
            Tuple of (credentials_object, project_id)
        """
        # If explicit credentials provided, use VertexBase logic
        if credentials is not None:
            return super().load_auth(credentials, project_id)

        # Otherwise, try loading from Gemini CLI OAuth2 credentials file
        gemini_creds_path = self._get_gemini_cli_credentials_path()

        if os.path.exists(gemini_creds_path):
            verbose_logger.debug(
                f"Gemini CLI: Loading credentials from {gemini_creds_path}"
            )
            return super().load_auth(gemini_creds_path, project_id)

        # Fall back to default auth (gcloud, ADC, etc.)
        verbose_logger.debug(
            "Gemini CLI: No explicit credentials or OAuth file found, "
            "trying default authentication"
        )
        return super().load_auth(credentials, project_id)

    def _build_user_agent(self) -> str:
        """
        Generate the official format User-Agent string for Gemini CLI requests.

        Returns:
            User-Agent string in the format:
            "google-cloud-sdk-gcloud/VERSION litellm/PACKAGE_VERSION"
        """
        from importlib.metadata import version as get_version

        gcloud_version = os.environ.get("CLOUDSDK_VERSION", "unknown")
        try:
            litellm_version = get_version("litellm")
        except Exception:
            litellm_version = "unknown"

        return f"google-cloud-sdk-gcloud/{gcloud_version} litellm/{litellm_version}"

    def _build_request_url(
        self,
        model: str,
        stream: bool = False,
        api_base: Optional[str] = None,
    ) -> str:
        """
        Build the request URL for the Gemini CLI Cloud Code API.

        Args:
            model: The model identifier.
            stream: Whether this is a streaming request.
            api_base: Optional custom API base URL.

        Returns:
            Complete request URL with appropriate endpoint.
        """
        base = api_base or self.DEFAULT_API_BASE

        if stream:
            return f"{base}/v1alpha1/models/{model}:streamGenerateContent?alt=sse"
        else:
            return f"{base}/v1alpha1/models/{model}:generateContent"

    def _build_request_body(
        self,
        model: str,
        request: Dict[str, Any],
        project: Optional[str] = None,
    ) -> WrappedCloudCodeRequest:
        """
        Wrap the request body in the required Cloud Code format.

        Args:
            model: The model identifier.
            request: The request data to wrap.
            project: Optional GCP project ID.

        Returns:
            WrappedCloudCodeRequest in the required format.
        """
        wrapped: WrappedCloudCodeRequest = {
            "model": model,
            "contents": request.get("contents", []),
        }

        if "generation_config" in request:
            wrapped["generation_config"] = request["generation_config"]

        if "safety_settings" in request:
            wrapped["safety_settings"] = request["safety_settings"]

        if "tool_config" in request:
            wrapped["tool_config"] = request["tool_config"]

        if "system_instruction" in request:
            wrapped["system_instruction"] = request["system_instruction"]

        return wrapped

    def _unwrap_response(
        self,
        response: Dict[str, Any],
        trace_id: Optional[str] = None,
    ) -> WrappedCloudCodeResponse:
        """
        Unwrap the response from Cloud Code format.

        Maps traceId to responseId for tracking purposes.

        Args:
            response: The response data to unwrap.
            trace_id: Optional trace ID for mapping.

        Returns:
            Unwrapped response with responseId mapped from traceId.
        """
        unwrapped: WrappedCloudCodeResponse = {
            "candidates": response.get("candidates", []),
        }

        if "usage_metadata" in response:
            unwrapped["usage_metadata"] = response["usage_metadata"]

        if "model_version" in response:
            unwrapped["model_version"] = response["model_version"]

        if "prompt_feedback" in response:
            unwrapped["prompt_feedback"] = response["prompt_feedback"]

        # Map traceId to responseId if present
        if trace_id is not None:
            unwrapped["response_id"] = trace_id
        elif "traceId" in response:
            unwrapped["response_id"] = response["traceId"]

        return unwrapped

    def _get_or_create_installation_id(self) -> str:
        """
        Get or create a unique installation ID for this instance.

        Returns:
            A unique UUID string for this installation.
        """
        installation_id_path = os.path.join(
            os.path.expanduser("~"),
            ".config",
            "gemini-cli",
            "installation_id",
        )

        os.makedirs(os.path.dirname(installation_id_path), exist_ok=True)

        if os.path.exists(installation_id_path):
            try:
                with open(installation_id_path, "r") as f:
                    return f.read().strip()
            except Exception:
                pass

        new_id = str(uuid.uuid4())
        try:
            with open(installation_id_path, "w") as f:
                f.write(new_id)
        except Exception as e:
            verbose_logger.warning(
                f"Failed to save installation ID: {e}"
            )

        return new_id

    def _parse_custom_headers(self) -> Dict[str, str]:
        """
        Parse custom headers from GEMINI_CLI_CUSTOM_HEADERS environment variable.

        Expected format: "Header1:value1,Header2:value2"

        Returns:
            Dictionary of custom headers.
        """
        custom_headers_str = os.environ.get("GEMINI_CLI_CUSTOM_HEADERS", "")
        custom_headers: Dict[str, str] = {}

        if not custom_headers_str:
            return custom_headers

        try:
            for pair in custom_headers_str.split(","):
                if ":" in pair:
                    key, value = pair.split(":", 1)
                    custom_headers[key.strip()] = value.strip()
        except Exception as e:
            verbose_logger.warning(
                f"Failed to parse GEMINI_CLI_CUSTOM_HEADERS: {e}"
            )

        return custom_headers

    def _is_vpc_sc_affected_user(
        self,
        response: Optional[Dict[str, Any]] = None,
        litellm_params: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Check if the user is affected by VPC Service Controls.

        VPC-SC (VPC Service Controls) is a security feature that creates a
        perimeter around Google Cloud services. Some users may be in projects
        that are affected by this.

        Args:
            response: Optional API response dictionary to check for
                SECURITY_POLICY_VIOLATED errors.
            litellm_params: LiteLLM parameters containing project info.

        Returns:
            True if user is likely affected by VPC-SC restrictions.
        """
        # Check for explicit override in litellm_params
        if litellm_params and litellm_params.get("_vpc_sc_affected"):
            return True

        # Check for SECURITY_POLICY_VIOLATED error in response
        if response:
            # Check for error object with SECURITY_POLICY_VIOLATED code
            error = response.get("error", {})
            if isinstance(error, dict):
                error_code = error.get("code")
                error_message = str(error.get("message", ""))

                # Check for SECURITY_POLICY_VIOLATED code or message
                if error_code == "SECURITY_POLICY_VIOLATED":
                    return True
                if "SECURITY_POLICY_VIOLATED" in error_message.upper():
                    return True

            # Check candidates for safety ratings indicating VPC-SC
            candidates = response.get("candidates", [])
            for candidate in candidates:
                if isinstance(candidate, dict):
                    # Check finish_reason for safety issues
                    finish_reason = candidate.get("finish_reason")
                    if finish_reason == "SAFETY":
                        # Check if safety ratings contain BLOCKED reason
                        safety_ratings = candidate.get("safety_ratings", [])
                        for rating in safety_ratings:
                            if isinstance(rating, dict):
                                probability = rating.get("probability", "").upper()
                                if probability == "BLOCKED":
                                    return True

        return False

    def _load_oauth_credentials_from_file(
        self,
    ) -> Optional[VERTEX_CREDENTIALS_TYPES]:
        """
        Load OAuth2 credentials from the configured path.

        Uses _get_gemini_cli_credentials_path() which checks:
        1. GEMINI_CLI_CREDENTIALS_PATH environment variable first
        2. Falls back to ~/.gemini/oauth_creds.json

        This file is typically created by the Gemini CLI tool when users run
        'gcloud auth application-default login' or similar OAuth2 flows.

        Returns:
            OAuth2 credentials dictionary if file exists and is valid, None otherwise.

        Note:
            This method is kept for backward compatibility and testing.
            The main credential loading is now handled by load_auth() which
            overrides VertexBase.load_auth to check this file.
        """
        # Use the configured credentials path (checks env var first, then default)
        oauth_creds_path = self._get_gemini_cli_credentials_path()

        if not os.path.exists(oauth_creds_path):
            verbose_logger.debug(
                f"Gemini CLI OAuth credentials file not found at {oauth_creds_path}"
            )
            return None

        try:
            with open(oauth_creds_path, "r") as f:
                credentials_data = json.load(f)

            # Validate that this is a valid OAuth2 credentials structure
            if not isinstance(credentials_data, dict):
                verbose_logger.warning(
                    f"Invalid OAuth credentials format in {oauth_creds_path}: expected dict"
                )
                return None

            # Validate based on credential type
            cred_type = credentials_data.get("type")

            if cred_type == "authorized_user" or cred_type is None:
                # Google authorized user format - needs refresh_token
                if "refresh_token" not in credentials_data:
                    verbose_logger.warning(
                        f"OAuth credentials file {oauth_creds_path} is missing refresh_token"
                    )
                    return None
                verbose_logger.debug(
                    f"Loaded Google authorized user credentials from {oauth_creds_path}"
                )
                return credentials_data
            elif cred_type == "service_account":
                # Service account format - needs private_key and client_email
                if "private_key" not in credentials_data or "client_email" not in credentials_data:
                    verbose_logger.warning(
                        f"Service account credentials file {oauth_creds_path} is missing required fields"
                    )
                    return None
                verbose_logger.debug(
                    f"Loaded service account credentials from {oauth_creds_path}"
                )
                return credentials_data
            elif cred_type == "external_account":
                # Workload Identity Federation format - needs token_url
                if "token_url" not in credentials_data:
                    verbose_logger.warning(
                        f"External account credentials file {oauth_creds_path} is missing token_url"
                    )
                    return None
                verbose_logger.debug(
                    f"Loaded external account credentials from {oauth_creds_path}"
                )
                return credentials_data
            else:
                # For other types (or missing type), check if it's a valid format
                # with the minimum required fields (OAuth2 client credentials)
                if "client_id" in credentials_data and "client_secret" in credentials_data:
                    verbose_logger.debug(
                        f"Loaded OAuth2 credentials from {oauth_creds_path}"
                    )
                    return credentials_data

                verbose_logger.warning(
                    f"Unknown credential type in {oauth_creds_path}: {cred_type}"
                )
                return None

        except json.JSONDecodeError as e:
            verbose_logger.warning(
                f"Failed to parse OAuth credentials file {oauth_creds_path}: {e}"
            )
            return None
        except Exception as e:
            verbose_logger.warning(
                f"Failed to load OAuth credentials from {oauth_creds_path}: {e}"
            )
            return None

    def _get_credentials(
        self,
        litellm_params: Dict[str, Any],
    ) -> Tuple[Optional[VERTEX_CREDENTIALS_TYPES], Optional[str], Optional[str]]:
        """
        Get credentials and project/location from litellm_params.

        Supports three credential sources in order of precedence:
        1. Explicit credentials in litellm_params (vertex_credentials parameter)
           - Can be a dict with credentials
           - Can be a JSON string with credentials
           - Can be a file path to credentials JSON
        2. Credentials from GEMINI_CLI_CREDENTIALS_PATH env var
        3. Credentials from ~/.gemini/oauth_creds.json (default location)

        The actual credential loading to Google Auth objects is handled by
        load_auth() which is called by get_access_token().

        Args:
            litellm_params: LiteLLM parameters dictionary.

        Returns:
            Tuple of (credentials, project_id, location).
        """
        # First, try to get explicit credentials from litellm_params
        credentials = self.safe_get_vertex_ai_credentials(litellm_params)

        # If no explicit credentials, try loading from ~/.gemini/oauth_creds.json
        # This uses the same method as VertexBase.load_auth() when credentials is None
        if credentials is None:
            credentials = self._load_oauth_credentials_from_file()

        project = self.safe_get_vertex_ai_project(litellm_params)

        # If no explicit project, try to extract from credentials
        if project is None and credentials is not None:
            # Try to get project_id from credentials
            if isinstance(credentials, dict):
                # For service accounts, project_id is typically in the credentials
                project = credentials.get("project_id")
                # For authorized_user credentials, try quota_project_id
                if project is None:
                    project = credentials.get("quota_project_id")
            elif isinstance(credentials, str):
                # For string credentials, try to parse as JSON and extract project_id
                try:
                    import json
                    creds_dict = json.loads(credentials)
                    if isinstance(creds_dict, dict):
                        project = creds_dict.get("project_id") or creds_dict.get("quota_project_id")
                except (json.JSONDecodeError, TypeError):
                    pass

        location = self.safe_get_vertex_ai_location(litellm_params)

        return credentials, project, location

    def refresh_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES,
        project_id: Optional[str] = None,
    ) -> Tuple[str, int]:
        """
        Refresh the access token for the given credentials.

        This method leverages VertexBase's load_auth and refresh_auth methods
        to handle credential loading and token refresh.

        Args:
            credentials: The OAuth2 credentials dictionary or file path.
            project_id: Optional GCP project ID.

        Returns:
            Tuple of (access_token, expires_in_seconds).

        Raises:
            GeminiCLIAuthenticationError: If token refresh fails.
        """
        try:
            # Load credentials using VertexBase method (handles dict, path, etc.)
            creds_obj, resolved_project_id = self.load_auth(credentials, project_id)

            # Refresh the credentials using VertexBase method
            self.refresh_auth(creds_obj)

            # Get expiry time if available
            expires_in = 3600  # Default to 1 hour
            if hasattr(creds_obj, 'expiry') and creds_obj.expiry:
                from datetime import datetime, timezone

                if creds_obj.expiry > datetime.now(timezone.utc):
                    expires_in = int((creds_obj.expiry - datetime.now(timezone.utc)).total_seconds())
                    # Ensure positive value
                    expires_in = max(expires_in, 1)

            # Get the access token
            if creds_obj.token is None:
                raise GeminiCLIAuthenticationError(
                    message="Failed to obtain access token after refresh",
                    details={
                        "error": "Token is None after refresh",
                        "project_id": resolved_project_id,
                    }
                )

            return creds_obj.token, expires_in

        except GeminiCLIAuthenticationError:
            raise
        except Exception as e:
            verbose_logger.error(f"Failed to refresh access token: {e}")
            raise GeminiCLIAuthenticationError(
                message=f"Failed to refresh access token: {e}",
                details={
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "project_id": project_id,
                }
            )

    def _get_auth_headers(
        self,
        credentials: Optional[VERTEX_CREDENTIALS_TYPES],
        project_id: Optional[str],
        litellm_version: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Get authentication headers for the request.

        Uses VertexBase's get_access_token() method which handles:
        - Credential loading via load_auth()
        - Token caching
        - Token refresh on expiry
        - Reauthentication on failures

        Args:
            credentials: Optional Vertex AI credentials or file path.
            project_id: Optional GCP project ID.
            litellm_version: Optional LiteLLM version for x-goog-api-client header.

        Returns:
            Dictionary containing authentication headers.

        Raises:
            GeminiCLIAuthenticationError: If authentication fails.
        """
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": self._build_user_agent(),
            "X-Installation-ID": self._get_or_create_installation_id(),
        }

        # Add custom headers from environment
        custom_headers = self._parse_custom_headers()
        headers.update(custom_headers)

        # If we have credentials, get access token using VertexBase method
        if credentials is not None:
            try:
                access_token, resolved_project_id = self.get_access_token(
                    credentials=credentials,
                    project_id=project_id,
                )
                headers["Authorization"] = f"Bearer {access_token}"
                verbose_logger.debug(
                    f"Successfully obtained access token for project: {resolved_project_id}"
                )
            except GeminiCLIAuthenticationError:
                # Re-raise authentication errors with improved context
                raise
            except Exception as e:
                verbose_logger.error(f"Failed to get access token: {e}")
                raise GeminiCLIAuthenticationError(
                    message=f"Failed to authenticate: could not obtain access token. "
                            f"Error: {str(e)}",
                    details={
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "has_credentials": credentials is not None,
                        "project_id": project_id,
                    }
                )

        # Add x-goog-api-client header with relevant info
        headers["x-goog-api-client"] = f"litellm/{litellm_version or 'unknown'}"

        return headers

    async def ahandle_request(
        self,
        model: str,
        request: Optional[Dict[str, Any]] = None,
        api_base: Optional[str] = None,
        stream: bool = False,
        logging_obj: Optional[LiteLLMLoggingObj] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        litellm_params: Optional[Dict[str, Any]] = None,
        optional_params: Optional[Dict[str, Any]] = None,
        async_httpx_client: Optional[AsyncHTTPHandler] = None,
        messages: Optional[list] = None,
        **kwargs,
    ) -> Union[ModelResponse, AsyncIterator[ModelResponseStream]]:
        """
        Async handler for Gemini CLI chat completion requests.

        Args:
            model: The model identifier.
            request: Request data dictionary with messages inside.
            api_base: Optional custom API base URL.
            stream: Whether to stream the response.
            logging_obj: Optional logging object.
            timeout: Optional request timeout.
            litellm_params: Optional LiteLLM parameters.
            optional_params: Optional additional parameters.
            async_httpx_client: Optional async HTTP client to use.
            messages: List of conversation messages (alternative to request dict).
            **kwargs: Additional keyword arguments.

        Returns:
            ModelResponse for non-streaming or AsyncIterator for streaming.
        """
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        litellm_params = litellm_params or {}
        optional_params = optional_params or {}

        # Get credentials and project info
        credentials, project_id, location = self._get_credentials(litellm_params)

        # Build URL and headers
        url = self._build_request_url(
            model=model,
            stream=stream,
            api_base=api_base,
        )

        auth_headers = self._get_auth_headers(credentials, project_id)

        # If request dict is provided (old style), use _build_request_body for backwards compatibility
        # Otherwise, transform messages directly using the transformation module
        if request is not None and messages is None:
            # Old style: request dict with potentially nested messages
            # Use _build_request_body which wraps the request in Cloud Code format
            body = self._build_request_body(
                model=model,
                request=request,
                project=project_id,
            )
        elif messages is not None:
            # New style: raw messages list
            # Transform messages to Cloud Code format and build request body
            # This avoids double transformation that would occur if we passed through completion()
            cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(messages)
            body = GeminiCLITransformation.build_request_body(
                model=model,
                messages=cloud_code_messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
            )
        else:
            # No request or messages - empty body
            body = {"model": model, "contents": []}

        verbose_logger.debug(f"Gemini CLI request URL: {url}")
        verbose_logger.debug(f"Gemini CLI request body: {json.dumps(body)}")

        # Get or create async HTTP handler
        if async_httpx_client is None:
            if self.async_handler is None:
                self.async_handler = get_async_httpx_client(
                    logging_obj=logging_obj
                )
            async_httpx_client = self.async_handler

        # Set timeout
        timeout = timeout or httpx.Timeout(timeout=60.0)

        try:
            if stream:
                return self._handle_streaming_response(
                    async_httpx_client=async_httpx_client,
                    url=url,
                    headers=auth_headers,
                    body=body,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    model=model,
                )
            else:
                return await self._handle_completion(
                    async_httpx_client=async_httpx_client,
                    url=url,
                    headers=auth_headers,
                    body=body,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    model=model,
                )
        except httpx.HTTPStatusError as e:
            verbose_logger.error(
                f"Gemini CLI request failed with status {e.response.status_code}: {e}"
            )
            raise GeminiCLIError(
                message=f"Request failed with status {e.response.status_code}: {e}",
                details={
                    "status_code": e.response.status_code,
                    "response": e.response.text,
                }
            )
        except Exception as e:
            verbose_logger.exception(f"Gemini CLI request failed: {e}")
            raise GeminiCLIError(
                message=f"Request failed: {e}",
                details={"error": str(e)}
            )

    def handle_request(
        self,
        model: str,
        request: Optional[Dict[str, Any]] = None,
        api_base: Optional[str] = None,
        stream: bool = False,
        logging_obj: Optional[LiteLLMLoggingObj] = None,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        litellm_params: Optional[Dict[str, Any]] = None,
        optional_params: Optional[Dict[str, Any]] = None,
        httpx_client: Optional[HTTPHandler] = None,
        messages: Optional[list] = None,
        **kwargs,
    ) -> Union[ModelResponse, Iterator[ModelResponseStream]]:
        """
        Sync handler for Gemini CLI chat completion requests.

        Args:
            model: The model identifier.
            request: Request data dictionary with messages inside.
            api_base: Optional custom API base URL.
            stream: Whether to stream the response.
            logging_obj: Optional logging object.
            timeout: Optional request timeout.
            litellm_params: Optional LiteLLM parameters.
            optional_params: Optional additional parameters.
            httpx_client: Optional sync HTTP client to use.
            messages: List of conversation messages (alternative to request dict).
            **kwargs: Additional keyword arguments.

        Returns:
            ModelResponse for non-streaming or Iterator for streaming.
        """
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        litellm_params = litellm_params or {}
        optional_params = optional_params or {}

        # Get credentials and project info
        credentials, project_id, location = self._get_credentials(litellm_params)

        # Build URL and headers
        url = self._build_request_url(
            model=model,
            stream=stream,
            api_base=api_base,
        )

        auth_headers = self._get_auth_headers(credentials, project_id)

        # If request dict is provided (old style), use _build_request_body for backwards compatibility
        # Otherwise, transform messages directly using the transformation module
        if request is not None and messages is None:
            # Old style: request dict with potentially nested messages
            # Use _build_request_body which wraps the request in Cloud Code format
            body = self._build_request_body(
                model=model,
                request=request,
                project=project_id,
            )
        elif messages is not None:
            # New style: raw messages list
            # Transform messages to Cloud Code format and build request body
            # This avoids double transformation that would occur if we passed through completion()
            cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(messages)
            body = GeminiCLITransformation.build_request_body(
                model=model,
                messages=cloud_code_messages,
                optional_params=optional_params,
                litellm_params=litellm_params,
            )
        else:
            # No request or messages - empty body
            body = {"model": model, "contents": []}

        verbose_logger.debug(f"Gemini CLI request URL: {url}")
        verbose_logger.debug(f"Gemini CLI request body: {json.dumps(body)}")

        # Get or create sync HTTP handler
        if httpx_client is None:
            if self.sync_handler is None:
                self.sync_handler = _get_httpx_client(
                    logging_obj=logging_obj
                )
            httpx_client = self.sync_handler

        # Set timeout
        timeout = timeout or httpx.Timeout(timeout=60.0)

        try:
            if stream:
                return self._handle_sync_streaming_response(
                    httpx_client=httpx_client,
                    url=url,
                    headers=auth_headers,
                    body=body,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    model=model,
                )
            else:
                return self._handle_sync_completion(
                    httpx_client=httpx_client,
                    url=url,
                    headers=auth_headers,
                    body=body,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    model=model,
                )
        except httpx.HTTPStatusError as e:
            verbose_logger.error(
                f"Gemini CLI request failed with status {e.response.status_code}: {e}"
            )
            raise GeminiCLIError(
                message=f"Request failed with status {e.response.status_code}: {e}",
                details={
                    "status_code": e.response.status_code,
                    "response": e.response.text,
                }
            )
        except Exception as e:
            verbose_logger.exception(f"Gemini CLI request failed: {e}")
            raise GeminiCLIError(
                message=f"Request failed: {e}",
                details={"error": str(e)}
            )

    async def _handle_completion(
        self,
        async_httpx_client: AsyncHTTPHandler,
        url: str,
        headers: Dict[str, str],
        body: Dict[str, Any],
        logging_obj: Optional[LiteLLMLoggingObj],
        timeout: httpx.Timeout,
        model: str,
    ) -> ModelResponse:
        """
        Handle a non-streaming completion request.

        Args:
            async_httpx_client: The async HTTP client to use.
            url: The request URL.
            headers: The request headers.
            body: The request body.
            logging_obj: Optional logging object.
            timeout: The request timeout.
            model: The model identifier.

        Returns:
            ModelResponse object.
        """
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        response = await async_httpx_client.post(
            url=url,
            headers=headers,
            json=body,
            timeout=timeout,
        )

        response.raise_for_status()

        response_data = response.json()

        verbose_logger.debug(
            f"Gemini CLI response: {json.dumps(response_data)}"
        )

        unwrapped = self._unwrap_response(response_data)

        # Transform to ModelResponse format using the transformation module
        model_response = GeminiCLITransformation.transform_response(
            response=unwrapped,
            model=model,
            stream=False,
        )

        return model_response

    def _handle_sync_completion(
        self,
        httpx_client: HTTPHandler,
        url: str,
        headers: Dict[str, str],
        body: Dict[str, Any],
        logging_obj: Optional[LiteLLMLoggingObj],
        timeout: httpx.Timeout,
        model: str,
    ) -> ModelResponse:
        """
        Handle a synchronous non-streaming completion request.

        Args:
            httpx_client: The sync HTTP client to use.
            url: The request URL.
            headers: The request headers.
            body: The request body.
            logging_obj: Optional logging object.
            timeout: The request timeout.
            model: The model identifier.

        Returns:
            ModelResponse object.
        """
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        response = httpx_client.post(
            url=url,
            headers=headers,
            json=body,
            timeout=timeout,
        )

        response.raise_for_status()

        response_data = response.json()

        verbose_logger.debug(
            f"Gemini CLI response: {json.dumps(response_data)}"
        )

        unwrapped = self._unwrap_response(response_data)

        # Transform to ModelResponse format using the transformation module
        model_response = GeminiCLITransformation.transform_response(
            response=unwrapped,
            model=model,
            stream=False,
        )

        return model_response

    async def _handle_streaming_response(
        self,
        async_httpx_client: AsyncHTTPHandler,
        url: str,
        headers: Dict[str, str],
        body: Dict[str, Any],
        logging_obj: Optional[LiteLLMLoggingObj],
        timeout: httpx.Timeout,
        model: str,
    ) -> AsyncIterator[ModelResponseStream]:
        """
        Handle a streaming completion request.

        Args:
            async_httpx_client: The async HTTP client to use.
            url: The request URL.
            headers: The request headers.
            body: The request body.
            logging_obj: Optional logging object.
            timeout: The request timeout.
            model: The model identifier.

        Returns:
            AsyncIterator of ModelResponseStream chunks.
        """
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        async with async_httpx_client.stream(
            method="POST",
            url=url,
            headers=headers,
            json=body,
            timeout=timeout,
        ) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                event = self._parse_sse_event(line)
                if event is not None:
                    unwrapped = self._unwrap_response(event)

                    # Transform to ModelResponseStream format using the transformation module
                    chunk = GeminiCLITransformation.transform_response(
                        response=unwrapped,
                        model=model,
                        stream=True,
                    )

                    yield chunk

    def _handle_sync_streaming_response(
        self,
        httpx_client: HTTPHandler,
        url: str,
        headers: Dict[str, str],
        body: Dict[str, Any],
        logging_obj: Optional[LiteLLMLoggingObj],
        timeout: httpx.Timeout,
        model: str,
    ) -> Iterator[ModelResponseStream]:
        """
        Handle a synchronous streaming completion request.

        Args:
            httpx_client: The sync HTTP client to use.
            url: The request URL.
            headers: The request headers.
            body: The request body.
            logging_obj: Optional logging object.
            timeout: The request timeout.
            model: The model identifier.

        Returns:
            Iterator of ModelResponseStream chunks.
        """
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        with httpx_client.stream(
            method="POST",
            url=url,
            headers=headers,
            json=body,
            timeout=timeout,
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                event = self._parse_sse_event(line)
                if event is not None:
                    unwrapped = self._unwrap_response(event)

                    # Transform to ModelResponseStream format using the transformation module
                    chunk = GeminiCLITransformation.transform_response(
                        response=unwrapped,
                        model=model,
                        stream=True,
                    )

                    yield chunk

    def completion(
        self,
        model: str,
        messages: list,
        model_response,
        print_verbose,
        logging_obj,
        optional_params: dict,
        acompletion: bool,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        litellm_params: dict = {},
        logger_fn=None,
        extra_headers: Optional[dict] = None,
        client: Optional[Union[HTTPHandler, AsyncHTTPHandler]] = None,
        api_base: Optional[str] = None,
        custom_prompt_dict: dict = {},
        **kwargs,
    ):
        """
        Handle a chat completion request for Gemini CLI.

        Args:
            model: The model identifier.
            messages: List of conversation messages.
            model_response: The response object to populate.
            print_verbose: Verbose print function.
            logging_obj: Logging object.
            optional_params: Optional parameters for the request.
            acompletion: Whether this is an async completion.
            timeout: Optional timeout for the request.
            litellm_params: LiteLLM parameters.
            logger_fn: Optional logger function.
            extra_headers: Optional extra headers.
            client: Optional HTTP client.
            api_base: Optional API base URL.
            custom_prompt_dict: Custom prompt dictionary.
            **kwargs: Additional keyword arguments.

        Returns:
            ModelResponse for sync or CustomStreamWrapper for streaming sync.
        """
        stream: Optional[bool] = optional_params.pop("stream", None)

        # Get api_base from optional_params or use default
        api_base = api_base or optional_params.pop("api_base", None) or self.DEFAULT_API_BASE

        # Note: We pass raw messages to the internal methods.
        # The internal methods (handle_request/ahandle_request) will handle
        # the transformation via _build_request_body which calls
        # GeminiCLITransformation.transform_request internally.
        # This avoids double transformation that would occur if we transformed
        # here and then again in handle_request.

        ### ROUTING (ASYNC, STREAMING, SYNC)
        if acompletion:
            ### ASYNC COMPLETION
            if stream is True:
                ### ASYNC STREAMING
                response_stream = self._async_streaming(
                    model=model,
                    api_base=api_base,
                    messages=messages,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    litellm_params=litellm_params,
                    optional_params=optional_params,
                    client=client,
                )

                from litellm.utils import CustomStreamWrapper

                return CustomStreamWrapper(
                    completion_stream=response_stream,
                    model=model,
                    custom_llm_provider="gemini_cli",
                    logging_obj=logging_obj,
                )
            else:
                ### ASYNC NON-STREAMING
                return self._async_completion(
                    model=model,
                    api_base=api_base,
                    messages=messages,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    timeout=timeout,
                    client=client,
                )
        else:
            ### SYNC COMPLETION
            if stream is True:
                return self._sync_streaming(
                    model=model,
                    api_base=api_base,
                    messages=messages,
                    logging_obj=logging_obj,
                    timeout=timeout,
                    litellm_params=litellm_params,
                    optional_params=optional_params,
                    client=client,
                )
            else:
                return self._sync_completion(
                    model=model,
                    api_base=api_base,
                    messages=messages,
                    model_response=model_response,
                    logging_obj=logging_obj,
                    optional_params=optional_params,
                    litellm_params=litellm_params,
                    timeout=timeout,
                    client=client,
                )

    def _sync_completion(
        self,
        model: str,
        api_base: str,
        messages: list,
        model_response,
        logging_obj,
        optional_params: dict,
        litellm_params: dict,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        client: Optional[HTTPHandler] = None,
        **kwargs,
    ):
        """Handle synchronous non-streaming completion."""
        return self.handle_request(
            model=model,
            messages=messages,
            api_base=api_base,
            stream=False,
            logging_obj=logging_obj,
            timeout=timeout,
            litellm_params=litellm_params,
            optional_params=optional_params,
            httpx_client=client,
        )

    def _sync_streaming(
        self,
        model: str,
        api_base: str,
        messages: list,
        logging_obj,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        litellm_params: dict = {},
        optional_params: dict = {},
        client: Optional[HTTPHandler] = None,
        **kwargs,
    ):
        """Handle synchronous streaming completion."""
        response = self.handle_request(
            model=model,
            messages=messages,
            api_base=api_base,
            stream=True,
            logging_obj=logging_obj,
            timeout=timeout,
            litellm_params=litellm_params,
            optional_params=optional_params,
            httpx_client=client,
        )

        from litellm.utils import CustomStreamWrapper

        return CustomStreamWrapper(
            completion_stream=response,
            model=model,
            custom_llm_provider="gemini_cli",
            logging_obj=logging_obj,
        )

    async def _async_completion(
        self,
        model: str,
        api_base: str,
        messages: list,
        model_response,
        logging_obj,
        optional_params: dict,
        litellm_params: dict,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        client: Optional[AsyncHTTPHandler] = None,
        **kwargs,
    ):
        """Handle async non-streaming completion."""
        return await self.ahandle_request(
            model=model,
            messages=messages,
            api_base=api_base,
            stream=False,
            logging_obj=logging_obj,
            timeout=timeout,
            litellm_params=litellm_params,
            optional_params=optional_params,
            async_httpx_client=client,
        )

    async def _async_streaming(
        self,
        model: str,
        api_base: str,
        messages: list,
        logging_obj,
        timeout: Optional[Union[float, httpx.Timeout]] = None,
        litellm_params: dict = {},
        optional_params: dict = {},
        client: Optional[AsyncHTTPHandler] = None,
        **kwargs,
    ):
        """Handle async streaming completion."""
        response_stream = await self.ahandle_request(
            model=model,
            messages=messages,
            api_base=api_base,
            stream=True,
            logging_obj=logging_obj,
            timeout=timeout,
            litellm_params=litellm_params,
            optional_params=optional_params,
            async_httpx_client=client,
        )

        return response_stream


# Import helpers at the end to avoid circular imports
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client, _get_httpx_client
