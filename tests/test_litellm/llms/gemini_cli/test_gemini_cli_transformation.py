"""Tests for Gemini CLI transformation logic.

Tests the GeminiCLITransformation class including:
- Message conversion (OpenAI to Cloud Code format)
- Request transformation
- Response transformation
- Tool call handling
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from litellm.llms.gemini_cli.chat.transformation import (
    GeminiCLIConfig,
    GeminiCLITransformation,
)
from litellm.types.llms.openai import ChatCompletionAssistantMessage


class TestGeminiCLITransformationMessageConversion:
    """Tests for message format conversion."""

    def test_convert_text_message_user(self):
        """Test converting a simple text user message."""
        messages = [
            {"role": "user", "content": "Hello, Gemini!"}
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert len(result[0]["content"]) == 1
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][0]["text"] == "Hello, Gemini!"

    def test_convert_system_message_string(self):
        """Test converting a system message with string content."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."}
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "system"
        assert len(result[0]["content"]) == 1
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][0]["text"] == "You are a helpful assistant."

    def test_convert_assistant_message_with_text(self):
        """Test converting an assistant message with text content."""
        messages = [
            {"role": "assistant", "content": "I can help you with that."}
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "model"
        assert len(result[0]["content"]) == 1
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][0]["text"] == "I can help you with that."

    def test_convert_tool_message(self):
        """Test converting a tool message."""
        messages = [
            {
                "role": "tool",
                "tool_call_id": "call_123",
                "content": '{"result": "success"}'
            }
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert len(result[0]["content"]) == 1
        assert result[0]["content"][0]["type"] == "code"

        code_content = json.loads(result[0]["content"][0]["code"])
        assert code_content["tool_call_id"] == "call_123"
        assert code_content["content"] == '{"result": "success"}'

    def test_convert_multiple_messages(self):
        """Test converting a conversation with multiple messages."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "Tell me a joke."}
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 4
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"
        assert result[2]["role"] == "model"
        assert result[3]["role"] == "user"

    def test_convert_message_with_image(self):
        """Test converting a user message with image content."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/image.png"}
                    }
                ]
            }
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert len(result[0]["content"]) == 2

        text_part = result[0]["content"][0]
        assert text_part["type"] == "text"
        assert text_part["text"] == "What's in this image?"

        image_part = result[0]["content"][1]
        assert image_part["type"] == "image"
        assert image_part["image_uri"] == "https://example.com/image.png"

    def test_convert_message_with_base64_image(self):
        """Test converting a user message with base64 image."""
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
                        }
                    }
                ]
            }
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        image_part = result[0]["content"][0]
        assert image_part["type"] == "image"
        assert "data:image/png;base64," in image_part["image_uri"]

    def test_convert_message_with_tool_calls(self):
        """Test converting an assistant message with tool calls."""
        messages = [
            {
                "role": "assistant",
                "content": "Let me check the weather.",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "San Francisco"}'
                        }
                    }
                ]
            }
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "model"

        # Should have text content and code content for tool call
        text_content = [p for p in result[0]["content"] if p.get("type") == "text"]
        code_content = [p for p in result[0]["content"] if p.get("type") == "code"]

        assert len(text_content) == 1
        assert len(code_content) == 1

        code_data = json.loads(code_content[0]["code"])
        assert code_data["name"] == "get_weather"
        assert code_data["arguments"] == '{"location": "San Francisco"}'

    def test_convert_message_with_audio(self):
        """Test converting a user message with audio content."""
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": "audio-data-base64",
                            "format": "mp3"
                        }
                    }
                ]
            }
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        audio_part = result[0]["content"][0]
        assert audio_part["type"] == "audio"
        assert "audio/mp3;base64," in audio_part["audio_uri"]

    def test_convert_empty_content(self):
        """Test converting a message with empty content."""
        messages = [
            {"role": "user", "content": ""}
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"


class TestGeminiCLITransformationRequest:
    """Tests for request transformation."""

    def test_transform_request_basic(self):
        """Test transforming a basic request."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={}
        )

        assert result["model"] == "gemini-2.0-flash-exp"
        assert "contents" in result
        assert len(result["contents"]) == 1

    def test_transform_request_with_temperature(self):
        """Test transforming request with temperature parameter."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"temperature": 0.5},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["temperature"] == 0.5

    def test_transform_request_with_max_tokens(self):
        """Test transforming request with max_tokens parameter."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["max_output_tokens"] == 100

    def test_transform_request_with_max_completion_tokens(self):
        """Test transforming request with max_completion_tokens."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"max_completion_tokens": 200},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["max_output_tokens"] == 200

    def test_transform_request_with_top_p(self):
        """Test transforming request with top_p parameter."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"top_p": 0.9},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["top_p"] == 0.9

    def test_transform_request_with_top_k(self):
        """Test transforming request with top_k parameter."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"top_k": 40},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["top_k"] == 40

    def test_transform_request_with_stop(self):
        """Test transforming request with stop parameter."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"stop": ["END"]},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["stop_sequences"] == ["END"]

    def test_transform_request_with_response_mime_type(self):
        """Test transforming request with response_mime_type."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"response_mime_type": "application/json"},
            litellm_params={},
            headers={}
        )

        assert "generation_config" in result
        assert result["generation_config"]["response_mime_type"] == "application/json"

    def test_transform_request_with_safety_settings(self):
        """Test transforming request with safety settings."""
        messages = [
            {"role": "user", "content": "Hello!"}
        ]

        safety_settings = [
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_ONLY_HIGH"
            }
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"safety_settings": safety_settings},
            litellm_params={},
            headers={}
        )

        assert "safety_settings" in result
        assert len(result["safety_settings"]) == 1

    def test_transform_request_with_tools(self):
        """Test transforming request with tools."""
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
                        }
                    }
                }
            }
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={"tools": tools},
            litellm_params={},
            headers={}
        )

        assert "tools" in result


class TestGeminiCLITransformationResponse:
    """Tests for response transformation."""

    def test_transform_response_basic(self):
        """Test transforming a basic response."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello, user!"}]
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

        assert result.id is not None
        assert result.object == "chat.completion"
        assert result.model == "gemini-2.0-flash-exp"
        assert len(result.choices) == 1
        assert result.choices[0].message.content == "Hello, user!"
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_with_usage(self):
        """Test transforming response with usage metadata."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello!"}]
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 10,
                "candidates_token_count": 20,
                "total_token_count": 30
            }
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert result.usage is not None
        assert result.usage.prompt_tokens == 10
        assert result.usage.completion_tokens == 20
        assert result.usage.total_tokens == 30

    def test_transform_response_multiple_candidates(self):
        """Test transforming response with multiple candidates."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Response 1"}]
                    },
                    "finish_reason": "stop"
                },
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Response 2"}]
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

        assert len(result.choices) == 2
        assert result.choices[0].message.content == "Response 1"
        assert result.choices[1].message.content == "Response 2"

    def test_transform_response_finish_reason_max_tokens(self):
        """Test transforming response with max_tokens finish reason."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Partial response..."}]
                    },
                    "finish_reason": "max_tokens"
                }
            ]
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert result.choices[0].finish_reason == "length"

    def test_transform_response_finish_reason_safety(self):
        """Test transforming response with safety finish reason."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": []
                    },
                    "finish_reason": "safety"
                }
            ]
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert result.choices[0].finish_reason == "content_filter"

    def test_transform_response_tool_calls(self):
        """Test transforming response with tool calls."""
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
                                    "arguments": '{"location": "NYC"}'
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

    def test_transform_stream_response(self):
        """Test transforming a streaming response chunk."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello"}]
                    },
                    "finish_reason": None
                }
            ]
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=True
        )

        assert result.object == "chat.completion.chunk"
        assert len(result.choices) == 1
        assert result.choices[0].delta.content == "Hello"

    def test_transform_stream_response_empty_content(self):
        """Test transforming streaming response with empty content."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": []
                    },
                    "finish_reason": None
                }
            ]
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=True
        )

        assert result.choices[0].delta.content == ""

    def test_transform_response_with_response_id(self):
        """Test transforming response with response ID."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Hello!"}]
                    },
                    "finish_reason": "stop"
                }
            ],
            "response_id": "test-response-id"
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert result.id == "test-response-id"


class TestGeminiCLIConfig:
    """Tests for GeminiCLIConfig class."""

    def test_config_init(self):
        """Test config initialization."""
        config = GeminiCLIConfig(
            temperature=0.5,
            max_output_tokens=100,
            top_p=0.9,
            top_k=40
        )

        assert config.temperature == 0.5
        assert config.max_output_tokens == 100
        assert config.top_p == 0.9
        assert config.top_k == 40

    def test_get_supported_openai_params(self):
        """Test getting supported OpenAI parameters."""
        config = GeminiCLIConfig()
        params = config.get_supported_openai_params("gemini-2.0-flash-exp")

        assert "temperature" in params
        assert "max_tokens" in params
        assert "top_p" in params
        assert "top_k" in params
        assert "stream" in params
        assert "stop" in params

    def test_get_effective_params(self):
        """Test getting effective parameters."""
        config = GeminiCLIConfig()

        effective = config.get_effective_params(
            model="gemini-2.0-flash-exp",
            optional_params={"max_tokens": 100},
            litellm_params={}
        )

        assert "max_output_tokens" in effective

    def test_map_openai_params(self):
        """Test mapping OpenAI parameters."""
        config = GeminiCLIConfig()

        non_default = {
            "temperature": 0.7,
            "max_tokens": 200,
            "top_p": 0.95,
            "stop": ["END"]
        }
        optional_params = {}

        result = config.map_openai_params(non_default, optional_params, "model", drop_params=False)

        assert result["temperature"] == 0.7
        assert result["max_tokens"] == 200
        assert result["top_p"] == 0.95
        assert result["stop"] == ["END"]

    def test_validate_environment(self):
        """Test environment validation returns headers."""
        config = GeminiCLIConfig()

        headers = {"test": "header"}

        result = config.validate_environment(
            headers=headers,
            model="gemini-2.0-flash-exp",
            messages=[],
            optional_params={},
            litellm_params={}
        )

        assert result == headers

    def test_get_error_class(self):
        """Test getting error class."""
        config = GeminiCLIConfig()

        error = config.get_error_class("Error message", 400, {})

        assert error is not None
        assert "Error message" in str(error)

    def test_transform_request(self):
        """Test config transform_request delegates to transformation."""
        config = GeminiCLIConfig()

        messages = [{"role": "user", "content": "Hello!"}]

        result = config.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={}
        )

        assert result["model"] == "gemini-2.0-flash-exp"


class TestGeminiCLITransformationEdgeCases:
    """Tests for edge cases in transformation."""

    def test_empty_candidates_list(self):
        """Test transforming response with empty candidates."""
        response = {
            "candidates": []
        }

        result = GeminiCLITransformation.transform_response(
            response=response,
            model="gemini-2.0-flash-exp",
            stream=False
        )

        assert len(result.choices) == 0

    def test_empty_content_parts(self):
        """Test transforming response with empty content parts."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": []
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

        assert result.choices[0].message.content is None

    def test_multiple_text_parts(self):
        """Test transforming response with multiple text parts."""
        response = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Hello "},
                            {"text": "world!"}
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

        assert result.choices[0].message.content == "Hello world!"

    def test_system_message_in_conversation(self):
        """Test that system messages are handled correctly."""
        messages = [
            {"role": "system", "content": "You are a pirate."},
            {"role": "user", "content": "Hello!"}
        ]

        result = GeminiCLITransformation.transform_request(
            model="gemini-2.0-flash-exp",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={}
        )

        assert "system_instruction" in result
        assert result["system_instruction"]["role"] == "system"

    def test_unknown_role_defaults_to_user(self):
        """Test that unknown roles default to user."""
        messages = [
            {"role": "unknown_role", "content": "Test"}
        ]

        result = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        assert result[0]["role"] == "user"

    def test_build_request_body(self):
        """Test building request body."""
        messages = [{"role": "user", "content": "Hello!"}]
        cloud_code_messages = GeminiCLITransformation.convert_messages_to_cloud_code(messages)

        result = GeminiCLITransformation.build_request_body(
            model="gemini-2.0-flash-exp",
            messages=cloud_code_messages,
            optional_params={"temperature": 0.7},
            litellm_params={}
        )

        assert result["model"] == "gemini-2.0-flash-exp"
        assert "contents" in result
        assert "generation_config" in result
        assert result["generation_config"]["temperature"] == 0.7
