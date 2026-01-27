---
title: Gemini CLI
description: Use Google's Gemini CLI Cloud Code API with LiteLLM
sidebar_label: Gemini CLI
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# Gemini CLI

The `gemini_cli` provider allows you to interact with Google's Gemini models via the **Gemini CLI Cloud Code API**. This is designed for local development and testing where you have a local instance or proxy of the Gemini API running (e.g., via the official Gemini CLI tool).

This provider enables seamless integration with LiteLLM's unified interface while connecting to your local Gemini CLI service.

## Overview

| Property | Details |
|----------|---------|
| **Provider Route on LiteLLM** | `gemini_cli/` |
| **API Endpoint** | `http://localhost:8080/v1alpha1` (default) |
| **Supported OpenAI Endpoints** | `/chat/completions`, `/completions` |
| **Streaming** | ✅ Supported (Server-Sent Events) |
| **Content Types** | Text, Images, Code, Files, Audio, Video |

## Prerequisites

Before using the `gemini_cli` provider, ensure you have the following:

1. **Gemini CLI Tool** - The official Gemini CLI tool or a compatible Cloud Code API service running
2. **Python 3.8+** - With `litellm` and `httpx` packages installed
3. **OAuth2 Credentials** (optional) - For authenticated requests:
   - From `~/.gemini/oauth_creds.json` (created by `gcloud auth application-default login`)
   - Or Google Cloud service account credentials

### Installation

```bash
pip install litellm[proxy]
```

### Starting Gemini CLI Service

The Gemini CLI tool typically runs as a local server. Start it with:

```bash
# Install the Gemini CLI tool
npm install -g @google/gemini-cli

# Start the CLI service (runs on port 8080 by default)
gemini
```

## Environment Variables

| Variable | Required | Description | Default |
|----------|----------|-------------|---------|
| `GEMINI_CLI_API_BASE` | No | Base URL for the Gemini CLI service | `http://localhost:8080` |
| `GEMINI_CLI_CUSTOM_HEADERS` | No | Custom headers for requests (format: `Header1:value1,Header2:value2`) | `""` |
| `VERTEX_PROJECT` | No* | Google Cloud Project ID for authenticated requests | `None` |
| `VERTEX_LOCATION` | No* | Google Cloud Location/Region | `us-central1` |
| `GOOGLE_APPLICATION_CREDENTIALS` | No* | Path to service account JSON file | `None` |
| `CLOUDSDK_VERSION` | No | Google Cloud SDK version for User-Agent header | `unknown` |

*Only required if using Google Cloud authentication instead of OAuth2 credentials.

## Configuration

### SDK Usage

<Tabs>
<TabItem value="basic" label="Basic Usage">

```python
import litellm

# Make sure your Gemini CLI service is running at http://localhost:8080
response = litellm.completion(
    model="gemini-2.0-flash-exp",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello, how are you?"}],
)

print(response.choices[0].message.content)
```

</TabItem>
<TabItem value="custom-api-base" label="Custom API Base">

```python
import litellm

# Use a custom API base URL
response = litellm.completion(
    model="gemini-2.0-flash-exp",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
    api_base="http://my-gemini-cli:8080",  # Custom endpoint
)

print(response)
```

</TabItem>
</Tabs>

### Proxy Configuration

To use `gemini_cli` with LiteLLM Proxy, add it to your `proxy_config.yaml`:

```yaml
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

  - model-name: local-gemini-pro
    litellm_params:
      model: gemini-1.5-pro
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
```

Start the proxy:

```bash
litellm --config proxy_config.yaml
```

### Environment Variables in Proxy Mode

You can also set environment variables for configuration:

```bash
export GEMINI_CLI_API_BASE="http://localhost:8080"
export GEMINI_CLI_CUSTOM_HEADERS="X-Custom-Auth:my-token,Authorization:Bearer my-key"

litellm --config proxy_config.yaml
```

## Supported Parameters

### OpenAI-Standard Parameters

The following OpenAI-compatible parameters are fully supported:

| Parameter | Type | Description |
|-----------|------|-------------|
| `temperature` | `float` | Controls randomness (0.0-2.0, default: 0.7) |
| `max_tokens` | `int` | Maximum tokens to generate |
| `max_completion_tokens` | `int` | Alternative for max_tokens |
| `top_p` | `float` | Nucleus sampling threshold (0.0-1.0) |
| `top_k` | `int` | Top-k sampling parameter (1-100) |
| `stop` | `str \| List[str]` | Stop sequences |
| `stream` | `bool` | Enable streaming response |
| `stream_options` | `dict` | Streaming options (include_usage, etc.) |
| `response_mime_type` | `str` | Response MIME type (e.g., `application/json`) |
| `n` | `int` | Number of candidates (typically 1) |

### Content Types

The `gemini_cli` provider supports multiple content types:

- **Text** - Plain text messages
- **Images** - Via URL or base64 encoding
- **Code** - Code blocks with language specification
- **Files** - File references with URIs
- **Audio** - Audio file references
- **Video** - Video file references

## Features Reference

### Streaming Responses

```python
import litellm

response = litellm.completion(
    model="gemini-2.0-flash-exp",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Write a detailed story about AI."}],
    stream=True,
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Vision (Image Input)

```python
import litellm

response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.jpg"},
                },
            ],
        }
    ],
)

print(response.choices[0].message.content)
```

### JSON Response Mode

```python
import litellm

response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[
        {"role": "system", "content": "You are a helpful assistant that responds in JSON."},
        {"role": "user", "content": "List 3 programming languages."},
    ],
    response_mime_type="application/json",
)

print(response.choices[0].message.content)
```

### Function Calling

```python
import litellm

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, e.g., San Francisco, CA",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                    },
                },
                "required": ["location"],
            },
        },
    }
]

response = litellm.completion(
    model="gemini-1.5-flash",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "What's the weather in Boston?"}],
    tools=tools,
    tool_choice="auto",
)

print(response)
```

### OAuth2 Authentication

The `gemini_cli` provider automatically loads OAuth2 credentials from `~/.gemini/oauth_creds.json` if available:

```python
# This file is typically created by running:
# gcloud auth application-default login

import os
import json

# Verify credentials are loaded
oauth_creds_path = os.path.expanduser("~/.gemini/oauth_creds.json")
if os.path.exists(oauth_creds_path):
    with open(oauth_creds_path) as f:
        creds = json.load(f)
    print(f"Found OAuth2 credentials: {creds.get('type', 'authorized_user')}")
```

### Custom Headers

For custom authentication or routing, set custom headers via environment variable:

```bash
export GEMINI_CLI_CUSTOM_HEADERS="X-Api-Key:my-key,Authorization:Bearer my-token,X-Custom-Header:value"
```

```python
import litellm
import os

# Custom headers are automatically picked up from GEMINI_CLI_CUSTOM_HEADERS
response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

## Authentication Methods

The `gemini_cli` provider supports multiple authentication methods in order of precedence:

1. **OAuth2 Credentials** - Loaded from `~/.gemini/oauth_creds.json` (created by `gcloud auth application-default login`)
2. **Service Account** - From `GOOGLE_APPLICATION_CREDENTIALS` environment variable
3. **Application Default** - Using `gcloud auth application-default login`
4. **Anonymous Access** - If no credentials are provided

### Using Service Account Credentials

```python
import os

# Set the path to your service account JSON file
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/path/to/service-account.json"

# Optionally set project and location
os.environ["VERTEX_PROJECT"] = "my-gcp-project"
os.environ["VERTEX_LOCATION"] = "us-central1"

import litellm

response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

## Error Handling

The `gemini_cli` provider defines specific exception types for different error conditions:

```python
from litellm.llms.gemini_cli.types import (
    GeminiCLIError,
    GeminiCLIAuthenticationError,
    GeminiCLIAuthorizationError,
    GeminiCLIRateLimitError,
    GeminiCLIContentFilteredError,
    GeminiCLIToolExecutionError,
    GeminiCLITimeoutError,
)

import litellm

try:
    response = litellm.completion(
        model="gemini-1.5-pro",
        custom_llm_provider="gemini_cli",
        messages=[{"role": "user", "content": "Hello!"}],
    )
except GeminiCLIAuthenticationError as e:
    print(f"Authentication failed: {e.message}")
    print(f"Details: {e.details}")
except GeminiCLIRateLimitError as e:
    print(f"Rate limited. Retry after: {e.details.get('retry_after')}s")
except GeminiCLIContentFilteredError as e:
    print(f"Content was filtered: {e.message}")
    print(f"Safety ratings: {e.details.get('safety_ratings')}")
except GeminiCLIError as e:
    print(f"Gemini CLI error: {e.message}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

### Error Codes Reference

| Error Code | Description | Retryable |
|------------|-------------|-----------|
| `authentication_error` | OAuth2 or credential authentication failed | ❌ |
| `authorization_error` | Permission denied for the requested resource | ❌ |
| `rate_limited` | Rate limit exceeded | ✅ |
| `quota_exceeded` | Quota exceeded | ✅ |
| `content_filtered` | Content was filtered for safety | ❌ |
| `tool_execution_error` | Tool/function execution failed | ⚠️ |
| `timeout` | Request timed out | ✅ |
| `connection_error` | Could not connect to service | ✅ |
| `model_not_found` | Requested model not available | ❌ |
| `invalid_request` | Invalid request parameters | ❌ |

## Proxy API Calls

Once your proxy is running, you can make requests to it:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-1234567890" \
  -d '{
    "model": "local-gemini-flash",
    "messages": [{"role": "user", "content": "Hello from curl!"}],
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

## Troubleshooting

### Connection Refused

**Problem:** `ConnectionRefusedError` or unable to connect to the Gemini CLI service.

**Solution:**
1. Ensure the Gemini CLI service is running:
   ```bash
   gemini
   ```
2. Verify the API base URL (default: `http://localhost:8080`)
3. Check for firewall or network issues
4. Verify no other process is using the port:
   ```bash
   lsof -i :8080
   ```

### Authentication Errors

**Problem:** `GeminiCLIAuthenticationError` when making requests.

**Solutions:**
1. If using OAuth2, ensure credentials file exists:
   ```bash
   cat ~/.gemini/oauth_creds.json
   ```
2. If using service account, verify the file path:
   ```bash
   export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
   ```
3. Refresh credentials:
   ```bash
   gcloud auth application-default login
   ```
4. Set explicit credentials in environment:
   ```bash
   export VERTEX_PROJECT="your-project-id"
   export VERTEX_LOCATION="us-central1"
   ```

### Custom Headers Not Working

**Problem:** Custom headers are not being sent with requests.

**Solution:**
1. Verify environment variable format:
   ```bash
   export GEMINI_CLI_CUSTOM_HEADERS="Header1:value1,Header2:value2"
   ```
2. Ensure no spaces around colons
3. Check for special characters that might need escaping

### Timeout Errors

**Problem:** Requests timing out.

**Solutions:**
1. Increase timeout in your code:
   ```python
   import httpx
   response = litellm.completion(
       model="gemini-1.5-pro",
       custom_llm_provider="gemini_cli",
       messages=[{"role": "user", "content": "Hello"}],
       timeout=httpx.Timeout(120.0),  # 120 seconds
   )
   ```
2. Check if the Gemini CLI service is overloaded
3. Reduce request complexity (shorter prompts, fewer images)

### Model Not Found

**Problem:** `GeminiCLIError` with "model not found".

**Solution:**
1. Verify the model name is correct
2. Check available models from the Gemini CLI service
3. Ensure the model is supported by your Gemini CLI version

### Content Filtered

**Problem:** `GeminiCLIContentFilteredError` for benign requests.

**Solutions:**
1. Review the content against Google's safety policies
2. Check safety ratings in error details:
   ```python
   except GeminiCLIContentFilteredError as e:
       print(e.details.get('safety_ratings'))
   ```
3. Consider modifying the prompt to be less sensitive
4. If in a Google Cloud project, check organization policies

### Installation ID Issues

**Problem:** Installation ID errors or warnings.

**Solution:**
The provider creates an installation ID at `~/.config/gemini-cli/installation_id`. If you encounter issues:

```bash
# Remove the old installation ID to generate a new one
rm ~/.config/gemini-cli/installation_id
```

### VPC Service Controls

**Problem:** Requests failing due to VPC Service Controls restrictions.

**Solution:**
If your Google Cloud project is under VPC-SC, you may need:
1. Contact your organization administrator
2. Add the project to the allowed perimeter
3. Or use the service from an allowed network

## Advanced Usage

### Using with LiteLLM Router

```python
from litellm import Router

model_list = [
    {
        "model_name": "gemini-flash",
        "litellm_params": {
            "model": "gemini-2.0-flash-exp",
            "custom_llm_provider": "gemini_cli",
            "api_base": "http://localhost:8080",
        },
    },
    {
        "model_name": "gemini-pro",
        "litellm_params": {
            "model": "gemini-1.5-pro",
            "custom_llm_provider": "gemini_cli",
            "api_base": "http://localhost:8080",
        },
    },
]

router = Router(model_list=model_list)

response = router.completion(
    model="gemini-flash",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

### Batch Requests

```python
import litellm
from concurrent.futures import ThreadPoolExecutor

prompts = [
    "What is AI?",
    "What is machine learning?",
    "What is deep learning?",
]

def make_request(prompt):
    return litellm.completion(
        model="gemini-1.5-flash",
        custom_llm_provider="gemini_cli",
        messages=[{"role": "user", "content": prompt}],
    )

with ThreadPoolExecutor(max_workers=3) as executor:
    results = list(executor.map(make_request, prompts))

for result in results:
    print(result.choices[0].message.content)
```

## Verification Script

Use the built-in verification script to check your setup:

```bash
python scripts/verify_gemini_cli_setup.py
```

This script checks:
- Python version
- Required packages (litellm, httpx, google-auth)
- Gemini CLI module availability
- OAuth2 credentials
- Connection to the service
- Request/response handling

## Additional Resources

- [Gemini CLI GitHub Repository](https://github.com/google/gemini-cli)
- [Google Cloud SDK Authentication](https://cloud.google.com/docs/authentication)
- [LiteLLM GitHub](https://github.com/BerriAI/litellm)
