"""Tests for Gemini CLI streaming response iterator."""

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from litellm.llms.gemini_cli.chat.handler import _GeminiCLIStreamResponseIterator


def create_async_streaming_response(chunks):
    """Create an async iterator that yields the given chunks."""
    async def async_gen():
        for chunk in chunks:
            yield chunk
    return async_gen()


def create_sync_streaming_response(chunks):
    """Create a sync iterator that yields the given chunks."""
    def sync_gen():
        for chunk in chunks:
            yield chunk
    return sync_gen()


class TestGeminiCLIStreamResponseIterator:
    """Test cases for _GeminiCLIStreamResponseIterator class."""

    @pytest.fixture
    def sample_sse_chunks(self):
        """Sample SSE data chunks."""
        return [
            'data: {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}\n',
            'data: {"candidates": [{"content": {"parts": [{"text": " World"}]}}]}\n',
            'data: {"candidates": [{"content": {"parts": [{"text": "!"}]}}]}\n',
        ]

    @pytest.mark.asyncio
    async def test_async_iteration(self, sample_sse_chunks):
        """Test that async iteration works correctly."""
        async_response = create_async_streaming_response(sample_sse_chunks)
        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        assert len(events) == 3
        assert events[0] == {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}
        assert events[1] == {"candidates": [{"content": {"parts": [{"text": " World"}]}}]}
        assert events[2] == {"candidates": [{"content": {"parts": [{"text": "!"}]}}]}

    @pytest.mark.asyncio
    async def test_async_iteration_pending_events(self):
        """Test that pending events are properly handled in async mode."""
        # Simulate a chunk with multiple events
        chunks = [
            'data: {"event": "first"}\ndata: {"event": "second"}\ndata: {"event": "third"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        # First event from first chunk, remaining two should be pending
        assert len(events) == 3
        assert events[0] == {"event": "first"}
        assert events[1] == {"event": "second"}
        assert events[2] == {"event": "third"}

    def test_sync_iteration(self, sample_sse_chunks):
        """Test that sync iteration works correctly when sync_stream=True."""
        sync_response = create_sync_streaming_response(sample_sse_chunks)
        iterator = _GeminiCLIStreamResponseIterator(
            sync_response,
            sync_stream=True
        )

        events = []
        for event in iterator:
            events.append(event)

        assert len(events) == 3
        assert events[0] == {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}
        assert events[1] == {"candidates": [{"content": {"parts": [{"text": " World"}]}}]}
        assert events[2] == {"candidates": [{"content": {"parts": [{"text": "!"}]}}]}

    def test_parse_sse_event(self):
        """Test SSE event parsing."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        # Valid SSE event
        event = iterator._parse_sse_event('data: {"key": "value"}')
        assert event == {"key": "value"}

        # Empty line
        event = iterator._parse_sse_event('')
        assert event is None

        # Whitespace only
        event = iterator._parse_sse_event('   ')
        assert event is None

        # Non-SSE line
        event = iterator._parse_sse_event('some random text')
        assert event is None

        # Invalid JSON
        event = iterator._parse_sse_event('data: not valid json')
        assert event is None

    def test_parse_chunk(self):
        """Test chunk parsing with multi-line events."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        # Single event in chunk
        events = iterator._parse_chunk('data: {"event": "test"}\n')
        assert len(events) == 1
        assert events[0] == {"event": "test"}

        # Multiple events in chunk
        events = iterator._parse_chunk('data: {"event": "1"}\ndata: {"event": "2"}\n')
        assert len(events) == 2

        # Incomplete event (should be buffered)
        events = iterator._parse_chunk('data: {"event": "incomplete')
        assert len(events) == 0
        assert iterator._buffer == 'data: {"event": "incomplete'

        # Complete the incomplete event
        events = iterator._parse_chunk('"}\n')
        assert len(events) == 1
        assert events[0] == {"event": "incomplete"}

    def test_close(self):
        """Test iterator close method."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        iterator._buffer = "some data"
        iterator._pending_events = [{"test": "event"}]
        iterator._done = False

        iterator.close()

        assert iterator._done is True
        assert iterator._buffer == ""
        assert len(iterator._pending_events) == 0

    @pytest.mark.asyncio
    async def test_async_empty_response(self):
        """Test async iteration with empty response."""
        async_response = create_async_streaming_response([])

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        assert len(events) == 0

    @pytest.mark.asyncio
    async def test_default_sync_stream_false(self, sample_sse_chunks):
        """Test that sync_stream defaults to False for async support."""
        async_response = create_async_streaming_response(sample_sse_chunks)

        # Should work without passing sync_stream (defaults to False)
        iterator = _GeminiCLIStreamResponseIterator(async_response)

        events = []
        async for event in iterator:
            events.append(event)

        assert len(events) == 3

    @pytest.mark.asyncio
    async def test_async_iteration_with_incomplete_json(self):
        """Test async iteration with chunks containing incomplete JSON."""
        chunks = [
            'data: {"event": "start"}\n',
            '{"event": "cont',  # Partial JSON without data: prefix (will be buffered)
            'inuation"}\n',  # Completes the JSON
            'data: {"event": "end"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        # Should parse the 2 complete events (start and end)
        # The middle incomplete chunk without data: prefix is buffered and ignored
        assert len(events) == 2
        assert events[0] == {"event": "start"}
        assert events[1] == {"event": "end"}
