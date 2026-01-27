"""
Transformation utilities for Gemini CLI chat.

This module handles request/response transformation between LiteLLM and Gemini CLI formats.
Inherits from GoogleAIStudioGeminiConfig to reuse existing Gemini transformation logic.
"""

import json
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union, cast

import httpx

from litellm._logging import verbose_logger
from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionFileObject,
    ChatCompletionImageObject,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionToolMessage,
    ChatCompletionUserMessage,
)
from litellm.types.utils import Message, ModelResponse, ModelResponseStream, Usage

from ..types import (
    CloudCodeAudioContent,
    CloudCodeCodeContent,
    CloudCodeContent,
    CloudCodeContentValue,
    CloudCodeFileContent,
    CloudCodeImageContent,
    CloudCodeMessage,
    CloudCodeTextContent,
    CloudCodeUsageMetadata,
    WrappedCloudCodeRequest,
    WrappedCloudCodeResponse,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class GeminiCLIConfig(GoogleAIStudioGeminiConfig):
    """
    Reference: https://cloud.google.com/code/docs/develop/reference/cloud-code-api-rest

    The class `GeminiCLIConfig` provides configuration for the Gemini CLI's Cloud Code API interface.
    Inherits from GoogleAIStudioGeminiConfig to reuse existing Gemini transformation logic.

    Note: Gemini CLI uses a local server (localhost:8080) instead of Google AI Studio API.
    """

    def __init__(
        self,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        response_mime_type: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            top_p=top_p,
            top_k=top_k,
            response_mime_type=response_mime_type,
            **kwargs,
        )

    def get_supported_openai_params(self, model: str) -> List[str]:
        """
        Returns the list of supported OpenAI-compatible parameters for Gemini CLI.

        Args:
            model: The model name.

        Returns:
            List of supported parameter names.
        """
        # Start with parent class params
        supported_params = super().get_supported_openai_params(model)
        # Add Gemini CLI specific params
        supported_params.extend([
            "top_k",
            "stream_options",
            "response_mime_type",
        ])
        return supported_params

    def get_effective_params(
        self,
        model: str,
        optional_params: dict,
        litellm_params: dict,
    ) -> dict:
        """
        Get effective parameters for the request.

        Args:
            model: The model name.
            optional_params: Optional parameters from the request.
            litellm_params: LiteLLM-specific parameters.

        Returns:
            Dictionary of effective parameters.
        """
        effective_params: Dict[str, Any] = {}

        # Map OpenAI params to Cloud Code params
        param_mapping = {
            "temperature": "temperature",
            "max_tokens": "max_output_tokens",
            "max_completion_tokens": "max_output_tokens",
            "top_p": "top_p",
            "top_k": "top_k",
            "stop": "stop_sequences",
            "n": "candidate_count",
            "response_mime_type": "response_mime_type",
            "response_schema": "response_schema",
        }

        for openai_param, cloud_code_param in param_mapping.items():
            if openai_param in optional_params:
                effective_params[cloud_code_param] = optional_params[openai_param]

        return effective_params

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool = False,
    ) -> dict:
        """
        Map OpenAI parameters to Gemini CLI format.

        Args:
            non_default_params: Non-default parameters from the request.
            optional_params: Optional parameters to populate.
            model: The model name.
            drop_params: Whether to drop unknown parameters.

        Returns:
            Dictionary of mapped parameters.
        """
        for param, value in non_default_params.items():
            if param == "temperature":
                optional_params["temperature"] = value
            elif param == "max_tokens":
                optional_params["max_tokens"] = value
            elif param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param == "top_p":
                optional_params["top_p"] = value
            elif param == "top_k":
                optional_params["top_k"] = value
            elif param == "stop":
                optional_params["stop"] = value
            elif param == "stream":
                optional_params["stream"] = value
            elif param == "response_mime_type":
                optional_params["response_mime_type"] = value
        return optional_params

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
    ) -> dict:
        """
        Validate environment for Gemini CLI.

        Args:
            headers: Request headers.
            model: The model name.
            messages: List of messages.
            optional_params: Optional parameters.
            litellm_params: LiteLLM parameters.

        Returns:
            Dictionary of validated headers.
        """
        return headers

    def get_error_class(
        self, error_message: str, status_code: int, headers: Union[dict, httpx.Headers]
    ) -> Exception:
        """
        Get the appropriate error class for Gemini CLI.

        Args:
            error_message: The error message.
            status_code: HTTP status code.
            headers: Response headers.

        Returns:
            An appropriate exception instance.
        """
        from litellm.llms.gemini_cli.types import GeminiCLIError

        return GeminiCLIError(
            message=error_message,
            status_code=status_code,
            headers=headers if isinstance(headers, dict) else dict(headers),
        )

    def transform_request(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> Dict[str, Any]:
        """
        Transform a LiteLLM request to Cloud Code API format.

        Args:
            model: The model identifier.
            messages: List of messages in OpenAI format.
            optional_params: Optional parameters.
            litellm_params: LiteLLM parameters.
            headers: Request headers.

        Returns:
            Transformed request in Cloud Code format.
        """
        return GeminiCLITransformation.transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
        request_data: dict,
        encoding: Any,
    ) -> ModelResponse:
        """
        Transform a Cloud Code response to LiteLLM format.

        Args:
            model: The model identifier.
            raw_response: The raw HTTP response.
            model_response: The model response object to populate.
            logging_obj: Logging object.
            optional_params: Optional parameters.
            litellm_params: LiteLLM parameters.
            headers: Request headers.
            request_data: Request data.
            encoding: Encoding.

        Returns:
            Transformed ModelResponse.
        """
        try:
            response_data = raw_response.json()
        except Exception:
            response_data = {}

        from litellm.llms.gemini_cli.chat.handler import GeminiCLIChatHandler

        handler = object.__new__(GeminiCLIChatHandler)
        unwrapped = handler._unwrap_response(response_data)

        transformed_response = GeminiCLITransformation.transform_response(
            response=unwrapped,
            model=model,
            stream=optional_params.get("stream", False),
        )

        return transformed_response


class GeminiCLITransformation:
    """Handles request/response transformation for Gemini CLI."""

    @staticmethod
    def convert_messages_to_cloud_code(
        messages: List[AllMessageValues],
    ) -> List[CloudCodeMessage]:
        """
        Convert a list of OpenAI-style messages to Cloud Code format.

        Args:
            messages: List of OpenAI-style messages

        Returns:
            List of CloudCodeMessages in Cloud Code API format
        """
        cloud_code_messages: List[CloudCodeMessage] = []
        for message in messages:
            cloud_code_message = GeminiCLITransformation._convert_message_to_cloud_code(
                message
            )
            cloud_code_messages.append(cloud_code_message)
        return cloud_code_messages

    @staticmethod
    def build_request_body(
        model: str,
        messages: List[CloudCodeMessage],
        optional_params: dict,
        litellm_params: dict,
    ) -> Dict[str, Any]:
        """
        Build the request body for Gemini CLI Cloud Code API.

        Args:
            model: The model identifier.
            messages: List of CloudCodeMessages.
            optional_params: Optional parameters from the request.
            litellm_params: LiteLLM-specific parameters.

        Returns:
            Request body dictionary.
        """
        config = GeminiCLIConfig()

        # Get generation config from optional params
        generation_config = config.get_effective_params(
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )

        # Build the request body
        request_body: Dict[str, Any] = {
            "model": model,
            "contents": messages,
        }

        if generation_config:
            request_body["generation_config"] = generation_config

        return request_body

    @staticmethod
    def _convert_message_to_cloud_code(
        message: AllMessageValues,
    ) -> CloudCodeMessage:
        """
        Convert a single OpenAI-style message to Cloud Code format.

        Args:
            message: OpenAI-style message

        Returns:
            CloudCodeMessage in Cloud Code API format
        """
        role = message["role"]

        # Handle system messages
        if role == "system":
            content = message.get("content")
            if isinstance(content, str):
                return CloudCodeMessage(
                    role="system",
                    content=[CloudCodeTextContent(type="text", text=content)],
                )
            elif isinstance(content, list):
                content_parts: List[CloudCodeContentValue] = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            content_parts.append(
                                CloudCodeTextContent(
                                    type="text",
                                    text=part.get("text", ""),
                                )
                            )
                return CloudCodeMessage(role="system", content=content_parts)

        # Handle user messages
        if role == "user":
            content = message.get("content")
            content_parts: List[CloudCodeContentValue] = []

            if isinstance(content, str):
                content_parts.append(CloudCodeTextContent(type="text", text=content))
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        part_type = part.get("type")

                        if part_type == "text":
                            content_parts.append(
                                CloudCodeTextContent(
                                    type="text",
                                    text=part.get("text", ""),
                                )
                            )
                        elif part_type == "image_url":
                            image_obj = cast(ChatCompletionImageObject, part)
                            image_url = ""
                            mime_type = None

                            if isinstance(image_obj.get("image_url"), dict):
                                image_url = image_obj["image_url"].get("url", "")
                                mime_type = image_obj["image_url"].get("format")
                            else:
                                image_url = image_obj.get("image_url", "")

                            if image_url:
                                # Check if it's a base64 data URL
                                if image_url.startswith("data:"):
                                    # Extract base64 data
                                    parts = image_url.split(",")
                                    if len(parts) == 2:
                                        mime_type = parts[0].split(":")[1].split(";")[0]
                                        # For inline data, we need to handle it differently
                                        # Cloud Code API expects file_uri or inline_data
                                        # For now, we'll use file_uri with base64
                                        content_parts.append(
                                            CloudCodeImageContent(
                                                type="image",
                                                image_uri=image_url,
                                                mime_type=mime_type,
                                            )
                                        )
                                else:
                                    # It's a URL
                                    content_parts.append(
                                        CloudCodeImageContent(
                                            type="image",
                                            image_uri=image_url,
                                            mime_type=mime_type,
                                        )
                                    )

                        elif part_type == "file":
                            file_obj = cast(ChatCompletionFileObject, part)
                            file_id = file_obj["file"].get("file_id")
                            file_data = file_obj["file"].get("file_data")
                            mime_type = file_obj["file"].get("format")

                            file_uri = file_id or file_data
                            if file_uri:
                                content_parts.append(
                                    CloudCodeFileContent(
                                        type="file",
                                        file_uri=file_uri,
                                        mime_type=mime_type,
                                    )
                                )

                        elif part_type == "input_audio":
                            # Handle audio input
                            audio_obj = part.get("input_audio", {})
                            audio_data = audio_obj.get("data")
                            audio_format = audio_obj.get("format")

                            if audio_data:
                                mime_type = audio_format
                                if not mime_type.startswith("audio/"):
                                    mime_type = f"audio/{mime_type}"

                                # Create data URI
                                data_uri = f"data:{mime_type};base64,{audio_data}"
                                content_parts.append(
                                    CloudCodeAudioContent(
                                        type="audio",
                                        audio_uri=data_uri,
                                        mime_type=mime_type,
                                    )
                                )

            return CloudCodeMessage(role="user", content=content_parts)

        # Handle assistant messages
        if role == "assistant":
            content = message.get("content")
            tool_calls = message.get("tool_calls")

            content_parts: List[CloudCodeContentValue] = []

            # Add text content if present
            if isinstance(content, str) and content:
                content_parts.append(CloudCodeTextContent(type="text", text=content))
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            content_parts.append(
                                CloudCodeTextContent(
                                    type="text",
                                    text=part.get("text", ""),
                                )
                            )

            # Add tool calls if present
            if tool_calls:
                for tool_call in tool_calls:
                    tool_call_obj = cast(ChatCompletionAssistantToolCall, tool_call)
                    function_call = tool_call_obj.get("function", {})

                    # Convert to code content
                    code_content = CloudCodeCodeContent(
                        type="code",
                        code=json.dumps(
                            {
                                "name": function_call.get("name", ""),
                                "arguments": function_call.get("arguments", ""),
                            }
                        ),
                        language="json",
                        filename="tool_call.json",
                    )
                    content_parts.append(code_content)

            return CloudCodeMessage(role="model", content=content_parts)

        # Handle tool messages
        if role == "tool" or role == "function":
            tool_message = cast(ChatCompletionToolMessage, message)
            content = tool_message.get("content", "")
            tool_call_id = tool_message.get("tool_call_id", "")

            content_parts: List[CloudCodeContentValue] = []

            # Convert to code content with tool response
            code_content = CloudCodeCodeContent(
                type="code",
                code=json.dumps(
                    {
                        "tool_call_id": tool_call_id,
                        "content": content,
                    }
                ),
                language="json",
                filename="tool_response.json",
            )
            content_parts.append(code_content)

            return CloudCodeMessage(role="user", content=content_parts)

        # Default case
        return CloudCodeMessage(
            role="user",
            content=[CloudCodeTextContent(type="text", text="")],
        )

    @staticmethod
    def transform_request(
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> WrappedCloudCodeRequest:
        """
        Transform a LiteLLM request to Cloud Code API format.

        Args:
            model: The model identifier
            messages: List of messages in OpenAI format
            optional_params: Optional parameters
            litellm_params: LiteLLM parameters
            headers: Request headers

        Returns:
            WrappedCloudCodeRequest in Cloud Code API format
        """
        # Convert messages to Cloud Code format
        contents: List[CloudCodeMessage] = []

        for message in messages:
            cloud_code_message = GeminiCLITransformation._convert_message_to_cloud_code(
                message
            )
            contents.append(cloud_code_message)

        # Build the request body
        request_body: WrappedCloudCodeRequest = {
            "model": model,
            "contents": contents,
        }

        # Handle generation config
        generation_config: Dict[str, Any] = {}

        # Map OpenAI params to Cloud Code params
        param_mapping = {
            "temperature": "temperature",
            "max_tokens": "max_output_tokens",
            "max_completion_tokens": "max_output_tokens",
            "top_p": "top_p",
            "top_k": "top_k",
            "stop": "stop_sequences",
            "n": "candidate_count",
            "response_mime_type": "response_mime_type",
            "response_schema": "response_schema",
        }

        for openai_param, cloud_code_param in param_mapping.items():
            if openai_param in optional_params:
                generation_config[cloud_code_param] = optional_params[openai_param]

        if generation_config:
            request_body["generation_config"] = generation_config

        # Handle safety settings
        if "safety_settings" in optional_params:
            request_body["safety_settings"] = optional_params["safety_settings"]

        # Handle tools
        if "tools" in optional_params:
            # Convert OpenAI tools to Cloud Code format
            tools = optional_params["tools"]
            if tools:
                # Cloud Code API expects tools in a specific format
                # For now, pass through as-is
                request_body["tools"] = tools

        # Handle tool choice
        if "tool_choice" in optional_params:
            request_body["tool_config"] = optional_params["tool_choice"]

        # Handle system instruction
        # Extract system message from messages
        system_message = None
        for message in messages:
            if message.get("role") == "system":
                content = message.get("content")
                if isinstance(content, str):
                    system_message = CloudCodeMessage(
                        role="system",
                        content=[CloudCodeTextContent(type="text", text=content)],
                    )
                break

        if system_message:
            request_body["system_instruction"] = system_message

        return request_body

    @staticmethod
    def _convert_cloud_code_to_model_response(
        response: WrappedCloudCodeResponse,
        model: str,
    ) -> ModelResponse:
        """
        Convert a Cloud Code response to LiteLLM ModelResponse format.

        Args:
            response: Cloud Code response
            model: Model identifier

        Returns:
            ModelResponse in LiteLLM format
        """
        import time
        from litellm._uuid import uuid

        choices = []

        # Handle candidates
        candidates = response.get("candidates", [])
        for idx, candidate in enumerate(candidates):
            content = candidate.get("content", {})
            role = content.get("role", "model")
            # Map 'model' role to 'assistant' for LiteLLM compatibility
            if role == "model":
                role = "assistant"
            content_parts = content.get("parts", [])

            # Extract text content
            text_content = ""
            tool_calls = []
            reasoning_content = None

            if isinstance(content_parts, list):
                for part in content_parts:
                    if isinstance(part, dict):
                        part_type = part.get("type")

                        # Handle both formats: {"type": "text", "text": "..."} and {"text": "..."}
                        if part_type == "text" or (part_type is None and "text" in part):
                            text_content += part.get("text", "")
                        elif part_type == "code":
                            # Handle code as potential tool call
                            code_str = part.get("code", "")
                            try:
                                code_data = json.loads(code_str)
                                if "name" in code_data and "arguments" in code_data:
                                    # This is a tool call
                                    tool_calls.append(
                                        {
                                            "id": f"call_{str(uuid.uuid4())}",
                                            "type": "function",
                                            "function": {
                                                "name": code_data["name"],
                                                "arguments": code_data["arguments"],
                                            },
                                        }
                                    )
                                elif "tool_call_id" in code_data:
                                    # This is a tool response
                                    reasoning_content = json.dumps(code_data)
                            except json.JSONDecodeError:
                                # Not JSON, treat as text
                                text_content += code_str

            # Build message dict
            message_dict = {
                "content": text_content if text_content else None,
                "role": role,
            }

            if tool_calls:
                message_dict["tool_calls"] = tool_calls

            if reasoning_content:
                message_dict["reasoning_content"] = reasoning_content

            # Get finish reason
            finish_reason = candidate.get("finish_reason", "stop")
            if finish_reason == "stop":
                finish_reason = "stop"
            elif finish_reason == "max_tokens":
                finish_reason = "length"
            elif finish_reason == "safety":
                finish_reason = "content_filter"
            else:
                finish_reason = "stop"

            choice = {
                "index": idx,
                "message": message_dict,
                "finish_reason": finish_reason,
            }

            choices.append(choice)

        # Build usage if available
        usage = None
        usage_metadata = response.get("usage_metadata")
        if usage_metadata:
            usage = {
                "prompt_tokens": usage_metadata.get("prompt_token_count", 0),
                "completion_tokens": usage_metadata.get("candidates_token_count", 0),
                "total_tokens": usage_metadata.get("total_token_count", 0),
            }

        # Create the response
        return ModelResponse(
            id=response.get("response_id", str(uuid.uuid4())),
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=choices,
            usage=usage,
        )

    @staticmethod
    def _convert_cloud_code_to_stream_chunk(
        response: WrappedCloudCodeResponse,
        model: str,
        index: int = 0,
    ) -> ModelResponseStream:
        """
        Convert a Cloud Code response to LiteLLM streaming chunk format.

        Args:
            response: Cloud Code response
            model: Model identifier
            index: Chunk index

        Returns:
            ModelResponseStream in LiteLLM format
        """
        import time
        from litellm._uuid import uuid

        # Handle candidates
        candidates = response.get("candidates", [])
        choices = []

        if candidates and len(candidates) > 0:
            candidate = candidates[0]
            content = candidate.get("content", {})
            content_parts = content.get("parts", [])

            # Extract text content
            text_content = ""
            if isinstance(content_parts, list):
                for part in content_parts:
                    if isinstance(part, dict):
                        # Handle both formats: {"type": "text", "text": "..."} and {"text": "..."}
                        if part.get("type") == "text" or "text" in part:
                            text_content += part.get("text", "")

            # Map 'model' role to 'assistant' for LiteLLM compatibility
            role = content.get("role", "model")
            if role == "model":
                role = "assistant"

            # Build choice dict
            choice = {
                "index": index,
                "delta": {
                    "content": text_content,
                    "role": role,
                },
                "finish_reason": candidate.get("finish_reason"),
            }

            choices.append(choice)

        # Create the stream chunk
        return ModelResponseStream(
            id=response.get("response_id", str(uuid.uuid4())),
            object="chat.completion.chunk",
            created=int(time.time()),
            model=model,
            choices=choices,
        )

    @staticmethod
    def transform_response(
        response: Union[WrappedCloudCodeResponse, Dict[str, Any]],
        model: str,
        stream: bool = False,
    ) -> Union[ModelResponse, ModelResponseStream]:
        """
        Transform a Cloud Code response to LiteLLM format.

        Args:
            response: Cloud Code response
            model: Model identifier
            stream: Whether this is a streaming response

        Returns:
            ModelResponse or ModelResponseStream in LiteLLM format
        """
        if stream:
            return GeminiCLITransformation._convert_cloud_code_to_stream_chunk(
                response, model
            )
        else:
            return GeminiCLITransformation._convert_cloud_code_to_model_response(
                response, model
            )

    # Aliases for the expected method names in verification scripts
    transform_generate_content_request = transform_request
    transform_generate_content_response = transform_response
