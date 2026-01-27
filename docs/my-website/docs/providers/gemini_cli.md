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
| `GEMINI_CLI_CREDENTIALS_PATH` | No | Path to OAuth2 credentials file (similar to `GOOGLE_APPLICATION_CREDENTIALS`) | `~/.gemini/oauth_creds.json` |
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

## LiteLLM Proxy Integration

Using LiteLLM Proxy with `gemini_cli` provides enterprise-grade features including:
- **Request/Response Logging** - Capture all inputs and outputs for auditing
- **Access Control** - API key management and rate limiting
- **Load Balancing** - Distribute requests across multiple model endpoints
- **Unified API** - Single endpoint for multiple providers

### Starting the Proxy

Create a `proxy_config.yaml` file and start the proxy:

```bash
# Create proxy configuration
cat > proxy_config.yaml << 'EOF'
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

  - model_name: local-gemini-pro
    litellm_params:
      model: gemini-1.5-pro
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
EOF

# Start the proxy
litellm --config proxy_config.yaml
```

The proxy will start on `http://localhost:4000` by default. You can now make requests to the unified endpoint:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-1234567890" \
  -d '{
    "model": "local-gemini-flash",
    "messages": [{"role": "user", "content": "Hello from proxy!"}],
    "temperature": 0.7
  }'
```

### Proxy Configuration with Inline JSON Credentials

You can embed OAuth2 or service account credentials directly in your proxy configuration YAML file. This is ideal for containerized deployments or when you want to keep credentials with the configuration.

#### Using Dict Credentials (OAuth2)

```yaml
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
      vertex_credentials:
        type: authorized_user
        client_id: "your-client-id.apps.googleusercontent.com"
        client_secret: "your-client-secret"
        refresh_token: "your-refresh-token"
```

#### Using JSON String Credentials

You can also pass credentials as a JSON string:

```yaml
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
      vertex_credentials: '{
        "type": "authorized_user",
        "client_id": "your-client-id.apps.googleusercontent.com",
        "client_secret": "your-client-secret",
        "refresh_token": "your-refresh-token"
      }'
```

#### Using Service Account Credentials

Service account credentials can also be embedded:

```yaml
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
      vertex_credentials:
        type: service_account
        project_id: "your-project-id"
        private_key_id: "your-private-key-id"
        private_key: "-----BEGIN PRIVATE KEY-----\nYOUR_PRIVATE_KEY\n-----END PRIVATE KEY-----\n"
        client_email: "your-service-account@your-project.iam.gserviceaccount.com"
        client_id: "your-client-id"
        auth_uri: "https://accounts.google.com/o/oauth2/auth"
        token_uri: "https://oauth2.googleapis.com/token"
        auth_provider_x509_cert_url: "https://www.googleapis.com/oauth2/v1/certs"
        client_x509_cert_url: "https://www.googleapis.com/robot/v1/metadata/x509/your-service-account%40your-project.iam.gserviceaccount.com"
```

### How Proxy Captures Inputs/Outputs

LiteLLM Proxy automatically captures all requests and responses for the `gemini_cli` provider. This provides complete observability into your AI interactions.

#### Request Logging

Every request to the proxy is logged with:
- **Request ID** - Unique identifier for tracing
- **Timestamp** - When the request was received
- **Model** - Which model was called
- **Input Messages** - Full conversation history
- **Parameters** - Temperature, max_tokens, etc.
- **API Key** - Which key was used (if authentication enabled)

#### Response Logging

Every response is captured with:
- **Response ID** - Unique identifier
- **Generated Content** - Full model output
- **Usage Statistics** - Token counts (where available)
- **Latency** - Time taken to generate response
- **Status** - Success or error state

#### Example: Complete Request/Response Capture

```python
import litellm

# Make a request through the proxy
response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in simple terms."}
    ],
    temperature=0.7,
    max_tokens=500
)

# The proxy logs this complete interaction
# Request logged: {model: gemini-1.5-pro, messages: [...], temperature: 0.7, max_tokens: 500}
# Response logged: {content: "Quantum computing uses...", usage: {...}, latency: 2.3s}
```

### Environment Variables for Proxy Usage

When running the proxy with `gemini_cli`, use these environment variables:

| Variable | Description | Example |
|----------|-------------|---------|
| `GEMINI_CLI_API_BASE` | Base URL for Gemini CLI service | `http://localhost:8080` |
| `GEMINI_CLI_CUSTOM_HEADERS` | Custom headers for requests | `X-Api-Key:my-key,Authorization:Bearer token` |
| `GEMINI_CLI_CREDENTIALS_PATH` | Path to OAuth2 credentials | `~/.gemini/oauth_creds.json` |
| `LITELLM_LOG` | Logging level | `INFO`, `DEBUG`, `ERROR` |
| `LITELLM_MISSING_LOGGER` | Logger for requests | `csv`, `sqlite`, `prometheus` |
| `LITELLM_PROXY_LOG_FILE` | Path to log file | `/var/log/litellm.log` |

#### Complete Proxy Startup Example

```bash
# Set environment variables
export GEMINI_CLI_API_BASE="http://localhost:8080"
export GEMINI_CLI_CUSTOM_HEADERS="X-Custom-Auth:my-secure-token"
export LITELLM_LOG="INFO"
export LITELLM_MISSING_LOGGER="csv"

# Start the proxy with config
litellm --config proxy_config.yaml --port 4000 --host 0.0.0.0
```

### Best Practices for Proxy Deployment with gemini_cli

#### 1. Secure Your Proxy

```yaml
# proxy_config.yaml - Production configuration
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

general_settings:
  master_key: "sk-secure-master-key-change-this"
  api_key: "sk-prefix-api-key"  # Require API keys
```

```bash
# Start with secure settings
export LITELLM_MASTER_KEY="sk-secure-master-key"
litellm --config proxy_config.yaml
```

#### 2. Health Checks and Monitoring

```yaml
# proxy_config.yaml with health check
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
    model_info:
      description: "Local Gemini CLI Flash Model"

health_checks:
  interval: 30  # seconds
  timeout: 5    # seconds
```

#### 3. Rate Limiting

```yaml
# proxy_config.yaml with rate limiting
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

litellm_settings:
  retries: 3
  timeout: 30.0
```

#### 4. Request/Response Logging to File

```yaml
# proxy_config.yaml with logging
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

litellm_settings:
  json_logs: True
```

```bash
# Start with file logging
export LITELLM_LOG_FILE="/var/log/litellm/gemini_cli.log"
litellm --config proxy_config.yaml
```

#### 5. Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app
RUN pip install litellm[proxy] httpx

COPY proxy_config.yaml /app/
COPY entrypoint.sh /app/

RUN chmod +x /app/entrypoint.sh

EXPOSE 4000

CMD ["./entrypoint.sh"]
```

```bash
# entrypoint.sh
#!/bin/bash

# Wait for Gemini CLI to be ready
until curl -s http://localhost:8080 > /dev/null 2>&1; do
    echo "Waiting for Gemini CLI service..."
    sleep 2
done

echo "Gemini CLI service is ready. Starting LiteLLM Proxy..."
exec litellm --config /app/proxy_config.yaml --port 4000 --host 0.0.0.0
```

```bash
# docker-compose.yml
version: '3.8'

services:
  gemini-cli:
    image: node:20
    command: >
      /bin/bash -c "npm install -g @google/gemini-cli && gemini"
    ports:
      - "8080:8080"
    volumes:
      - ~/.gemini:/root/.gemini

  litellm-proxy:
    build: .
    ports:
      - "4000:4000"
    depends_on:
      - gemini-cli
    environment:
      - GEMINI_CLI_API_BASE=http://gemini-cli:8080
      - LITELLM_LOG=INFO
    volumes:
      - ./proxy_config.yaml:/app/proxy_config.yaml
      - ./logs:/app/logs
```

#### 6. High Availability Setup

```yaml
# proxy_config.yaml - Multiple instances
model_list:
  - model_name: gemini-flash-primary
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://gemini-cli-1:8080

  - model_name: gemini-flash-secondary
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://gemini-cli-2:8080

  - model_name: gemini-pro
    litellm_params:
      model: gemini-1.5-pro
      custom_llm_provider: gemini_cli
      api_base: http://gemini-cli-pro:8080

router_settings:
  strategy: "least-req-routing"  # Distribute to least busy
  retry_policy:
    "gemini-cli": 3  # Retry up to 3 times on failure
```

#### 7. Security Best Practices

```yaml
# proxy_config.yaml - Secure production config
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

general_settings:
  master_key: "${LITELLM_MASTER_KEY}"  # From environment
  api_key: "sk-litellm"
  blocked_user_ids:  # Block specific users
    - "user-to-block@example.com"
  allowed_ips:  # Restrict by IP
    - "10.0.0.0/8"
    - "192.168.0.0/16"

litellm_settings:
  detect_prompt_injection: True
  api_key_rotation_interval: 86400  # Rotate keys daily
```

#### 8. Monitoring Integration

```yaml
# proxy_config.yaml with Prometheus metrics
model_list:
  - model_name: local-gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080

general_settings:
  prometheus_metrics: True  # Enable /metrics endpoint

litellm_settings:
  enable_cost_tracking: True  # Track token usage
```

```bash
# Start with Prometheus
export LITELLM_PROMETHEUS_DIR="/var/lib/prometheus"
litellm --config proxy_config.yaml

# Scrape metrics
curl http://localhost:4000/metrics
```

### Advanced Proxy Configuration

#### Complete Production Configuration Example

```yaml
# proxy_config.yaml - Complete production example
model_list:
  - model_name: gemini-flash
    litellm_params:
      model: gemini-2.0-flash-exp
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
      vertex_credentials: "${GOOGLE_CREDENTIALS_JSON}"
    model_info:
      description: "Google Gemini 2.0 Flash via CLI"
      tags: ["google", "flash", "fast"]

  - model_name: gemini-pro
    litellm_params:
      model: gemini-1.5-pro
      custom_llm_provider: gemini_cli
      api_base: http://localhost:8080
      GEMINI_CLI_CUSTOM_HEADERS: "X-Org-Id:${ORG_ID}"
    model_info:
      description: "Google Gemini 1.5 Pro via CLI"
      tags: ["google", "pro", "reasoning"]

general_settings:
  master_key: "${LITELLM_MASTER_KEY}"
  api_key: "sk-litellm"
  prometheus_metrics: True
  alerting: ["slack"]

litellm_settings:
  json_logs: True
  use_client_credentials_pass: False
  max_tokens: 8192

router_settings:
  default_mode: "balanced"
  retry_policy:
    "gemini-cli": 3

environments:
  prod:
    environment:
      GEMINI_CLI_API_BASE: "http://prod-gemini:8080"
    keys_to_exclude:
      - "GOOGLE_CREDENTIALS_JSON"
```

#### Environment Variables in Proxy Mode

You can also set environment variables for configuration:

```bash
export GEMINI_CLI_API_BASE="http://localhost:8080"
export GEMINI_CLI_CUSTOM_HEADERS="X-Custom-Auth:my-token,Authorization:Bearer my-key"
export GEMINI_CLI_CREDENTIALS_PATH="/path/to/creds.json"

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

1. **Inline Credentials in Proxy Config** - OAuth2 credentials specified directly in the proxy configuration YAML file as a dict or JSON string (using `vertex_credentials` parameter)
2. **OAuth2 Credentials** - Loaded from the path specified in `GEMINI_CLI_CREDENTIALS_PATH` environment variable, or from `~/.gemini/oauth_creds.json` by default (created by `gcloud auth application-default login`)
3. **Service Account** - From `GOOGLE_APPLICATION_CREDENTIALS` environment variable
4. **Application Default** - Using `gcloud auth application-default login`
5. **Anonymous Access** - If no credentials are provided

### Using Inline JSON Credentials (Proxy Mode)

You can embed OAuth2 credentials directly in your proxy configuration file. This is useful for containerized deployments or when you want to keep credentials with the configuration.

#### Dict Format

```python
import litellm

# Using a credentials dictionary directly in the SDK
response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
    vertex_credentials={
        "type": "authorized_user",
        "client_id": "your-client-id.apps.googleusercontent.com",
        "client_secret": "your-client-secret",
        "refresh_token": "your-refresh-token"
    }
)
```

#### JSON String Format

```python
import litellm
import json

# Load credentials from a JSON file and pass as string
with open("path/to/credentials.json") as f:
    creds = json.load(f)

response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
    vertex_credentials=json.dumps(creds)
)
```

#### Service Account Format

```python
import litellm
import json

# Load service account credentials
with open("path/to/service-account.json") as f:
    creds = json.load(f)

response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
    vertex_credentials=json.dumps(creds)
)
```

### Using Custom OAuth2 Credentials Path

You can specify a custom path for OAuth2 credentials using the `GEMINI_CLI_CREDENTIALS_PATH` environment variable (similar to how `GOOGLE_APPLICATION_CREDENTIALS` works for Vertex AI):

```bash
# Set a custom path for OAuth2 credentials
export GEMINI_CLI_CREDENTIALS_PATH="/path/to/my/oauth_creds.json"
```

```python
import os
import litellm

# Custom credentials path is automatically picked up from GEMINI_CLI_CREDENTIALS_PATH
response = litellm.completion(
    model="gemini-1.5-pro",
    custom_llm_provider="gemini_cli",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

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
