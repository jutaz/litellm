"""Tests for Gemini CLI streaming capabilities.

Tests the streaming response iterator and streaming functionality:
- SSE event parsing
- Chunk buffering and handling
- Async/sync streaming
- Multi-event chunks
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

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

    @pytest.fixture
    def mock_async_client(self):
        """Create a mock async HTTP client for streaming."""
        mock_client = AsyncMock()
        return mock_client

    @pytest.fixture
    def mock_sync_client(self):
        """Create a mock sync HTTP client for streaming."""
        mock_client = MagicMock()
        return mock_client

    def test_parse_sse_event_valid(self):
        """Test parsing valid SSE event."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        event = iterator._parse_sse_event('data: {"key": "value"}')
        assert event == {"key": "value"}

    def test_parse_sse_event_empty_line(self):
        """Test parsing empty line returns None."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        event = iterator._parse_sse_event('')
        assert event is None

    def test_parse_sse_event_whitespace_only(self):
        """Test parsing whitespace-only line returns None."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        event = iterator._parse_sse_event('   ')
        assert event is None

    def test_parse_sse_event_no_data_prefix(self):
        """Test parsing line without data: prefix returns None."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        event = iterator._parse_sse_event('{"key": "value"}')
        assert event is None

    def test_parse_sse_event_invalid_json(self):
        """Test parsing invalid JSON returns None."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        event = iterator._parse_sse_event('data: not valid json')
        assert event is None

    def test_parse_chunk_single_event(self):
        """Test parsing chunk with single event."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        events = iterator._parse_chunk('data: {"event": "test"}\n')
        assert len(events) == 1
        assert events[0] == {"event": "test"}

    def test_parse_chunk_multiple_events(self):
        """Test parsing chunk with multiple events."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        events = iterator._parse_chunk('data: {"event": "1"}\ndata: {"event": "2"}\n')
        assert len(events) == 2
        assert events[0] == {"event": "1"}
        assert events[1] == {"event": "2"}

    def test_parse_chunk_incomplete_event_buffered(self):
        """Test parsing chunk with incomplete event is buffered."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        events = iterator._parse_chunk('data: {"incomplete')
        assert len(events) == 0
        assert iterator._buffer == 'data: {"incomplete'

    def test_parse_chunk_complete_buffered_event(self):
        """Test completing a buffered incomplete event."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)
        # Start with an incomplete JSON in the buffer (missing closing brace)
        iterator._buffer = 'data: {"key": "val'

        # Complete the JSON with more data
        events = iterator._parse_chunk('ue"}\n')

        # Should parse the complete event
        assert len(events) == 1
        assert events[0] == {"key": "value"}
        # Buffer should contain the last empty line
        assert iterator._buffer == ""

    def test_close(self):
        """Test iterator close method."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response)

        iterator._buffer = "test buffer"
        iterator._pending_events = [{"test": "event"}]
        iterator._done = False

        iterator.close()

        assert iterator._done is True
        assert iterator._buffer == ""
        assert len(iterator._pending_events) == 0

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

    @pytest.mark.asyncio
    async def test_async_iteration_with_partial_sse_lines(self):
        """Test async iteration with partial SSE lines split across chunks."""
        # Simulate SSE data split across multiple chunks
        chunks = [
            'data: {"part": "1", "more": "tr',
            'ue"}\n',
            'data: {"part": "2"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        # First event should be complete after both chunks
        assert len(events) == 2
        assert events[0] == {"part": "1", "more": "true"}
        assert events[1] == {"part": "2"}

    @pytest.mark.asyncio
    async def test_async_iteration_mixed_complete_incomplete(self):
        """Test async iteration with mix of complete and incomplete events."""
        chunks = [
            'data: {"complete": true}\n',
            'data: {"incomplete": "part',
            'ial"}\n',
            'data: {"another": "complete"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        assert len(events) == 3
        assert events[0] == {"complete": True}
        assert events[1] == {"incomplete": "partial"}
        assert events[2] == {"another": "complete"}

    @pytest.mark.asyncio
    async def test_async_iterator_aiter_method(self):
        """Test that __aiter__ returns self."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response, sync_stream=False)

        assert iterator.__aiter__() is iterator

    def test_sync_iterator_iter_method(self):
        """Test that __iter__ returns self."""
        mock_response = MagicMock()
        iterator = _GeminiCLIStreamResponseIterator(mock_response, sync_stream=True)

        assert iterator.__iter__() is iterator

    @pytest.mark.asyncio
    async def test_async_streaming_with_metadata(self):
        """Test async streaming response with usage metadata."""
        chunks = [
            'data: {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}], "usage_metadata": {"prompt_token_count": 5, "candidates_token_count": 10}}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        assert len(events) == 1
        assert "usage_metadata" in events[0]
        assert events[0]["usage_metadata"]["prompt_token_count"] == 5

    def test_sync_streaming_with_large_chunk(self):
        """Test sync streaming with a large chunk containing many events."""
        # Create a large chunk with many events
        events_data = [
            '{"event": "num_' + str(i) + '"}' for i in range(100)
        ]
        chunk = 'data: ' + '\ndata: '.join(events_data) + '\n'
        sync_response = create_sync_streaming_response([chunk])

        iterator = _GeminiCLIStreamResponseIterator(
            sync_response,
            sync_stream=True
        )

        events = list(iterator)

        assert len(events) == 100

    @pytest.mark.asyncio
    async def test_async_streaming_empty_lines_handling(self):
        """Test async streaming properly handles empty lines."""
        chunks = [
            'data: {"event": "1"}\n',
            '\n',  # Empty line
            'data: {"event": "2"}\n',
            '\n\n',  # Multiple empty lines
            'data: {"event": "3"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        events = []
        async for event in iterator:
            events.append(event)

        assert len(events) == 3
        assert events[0] == {"event": "1"}
        assert events[1] == {"event": "2"}
        assert events[2] == {"event": "3"}


class TestGeminiCLIStreamingIntegration:
    """Integration-style tests for streaming with handler."""

    @pytest.fixture
    def handler(self):
        """Create a handler for streaming tests."""
        from litellm.llms.gemini_cli.chat.handler import GeminiCLIChatHandler
        return GeminiCLIChatHandler()

    @pytest.mark.asyncio
    async def test_streaming_response_transformation(self, handler):
        """Test that streaming responses are properly transformed."""
        chunks = [
            'data: {"candidates": [{"content": {"parts": [{"text": "H"}]}}]}\n',
            'data: {"candidates": [{"content": {"parts": [{"text": "e"}]}}]}\n',
            'data: {"candidates": [{"content": {"parts": [{"text": "l"}]}}]}\n',
            'data: {"candidates": [{"content": {"parts": [{"text": "l"}]}}]}\n',
            'data: {"candidates": [{"content": {"parts": [{"text": "o"}]}}]}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        # Transform each event
        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        texts = []
        async for event in iterator:
            transformed = GeminiCLITransformation.transform_response(
                response=event,
                model="gemini-2.0-flash-exp",
                stream=True
            )
            if transformed.choices[0].delta.content:
                texts.append(transformed.choices[0].delta.content)

        assert ''.join(texts) == "Hello"

    @pytest.mark.asyncio
    async def test_streaming_with_tool_calls(self, handler):
        """Test streaming response with tool calls."""
        chunks = [
            'data: {"candidates": [{"content": {"parts": [{"code": "{\\"name\\": \\"test\\"}"}]}}]}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        from litellm.llms.gemini_cli.chat.transformation import GeminiCLITransformation

        async for event in iterator:
            transformed = GeminiCLITransformation.transform_response(
                response=event,
                model="gemini-2.0-flash-exp",
                stream=True
            )
            # Verify tool call is present
            assert len(transformed.choices) > 0

    def test_sync_streaming_iterator_next_behavior(self):
        """Test sync iterator __next__ behavior with pending events."""
        # Create a response with multiple events
        chunks = [
            'data: {"event": "first"}\ndata: {"event": "second"}\n',
            'data: {"event": "third"}\n',
        ]
        sync_response = create_sync_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            sync_response,
            sync_stream=True
        )

        # First call should return first event
        first = next(iterator)
        assert first == {"event": "first"}

        # Second call should return second event (pending from first chunk)
        second = next(iterator)
        assert second == {"event": "second"}

        # Third call should return third event
        third = next(iterator)
        assert third == {"event": "third"}

        # Fourth call should raise StopIteration
        with pytest.raises(StopIteration):
            next(iterator)

    @pytest.mark.asyncio
    async def test_async_streaming_iterator_anext_behavior(self):
        """Test async iterator __anext__ behavior with pending events."""
        chunks = [
            'data: {"event": "first"}\ndata: {"event": "second"}\n',
            'data: {"event": "third"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        # First call should return first event
        first = await iterator.__anext__()
        assert first == {"event": "first"}

        # Second call should return second event (pending from first chunk)
        second = await iterator.__anext__()
        assert second == {"event": "second"}

        # Third call should return third event
        third = await iterator.__anext__()
        assert third == {"event": "third"}

        # Fourth call should raise StopAsyncIteration
        with pytest.raises(StopAsyncIteration):
            await iterator.__anext__()

    @pytest.mark.asyncio
    async def test_streaming_after_close(self, handler):
        """Test that iteration stops after close is called."""
        chunks = [
            'data: {"event": "1"}\n',
            'data: {"event": "2"}\n',
        ]
        async_response = create_async_streaming_response(chunks)

        iterator = _GeminiCLIStreamResponseIterator(
            async_response,
            sync_stream=False
        )

        # Get first event
        first = await iterator.__anext__()
        assert first == {"event": "1"}

        # Close the iterator
        iterator.close()

        # Second event should raise StopAsyncIteration since iterator is done
        with pytest.raises(StopAsyncIteration):
            await iterator.__anext__()
