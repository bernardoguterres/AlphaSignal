"""Tests for sentiment extraction."""

import json
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from alphasignal.generation import SentimentResult
from alphasignal.generation.sentiment import SentimentExtractor
from alphasignal.ingestion import Chunk


@pytest.fixture
def test_config():
    """Provide test configuration."""
    return {"generation": {"model": "gpt-4o-mini", "sentiment_cache_hours": 24}}


@pytest.fixture
def test_chunk():
    """Create a test chunk."""
    return Chunk(
        chunk_id="aapl_10k_test_0001",
        ticker="AAPL",
        text="Apple Inc. reported strong revenue growth driven by exceptional iPhone sales and robust demand across all product categories.",
        token_count=50,
        doc_type="10-K",
        source="SEC EDGAR",
        section="item_7",
        date=date(2024, 10, 31),
        url=None,
        chunk_index=0,
        total_chunks=1,
    )


@pytest.fixture
def test_chunks():
    """Create test chunks with various dates."""
    today = date.today()
    return [
        Chunk(
            chunk_id=f"aapl_test_{i:04d}",
            ticker="AAPL",
            text=f"Apple revenue analysis for period {i}.",
            token_count=50,
            doc_type="10-K",
            source="SEC EDGAR",
            section="item_7",
            date=today - timedelta(days=i * 30),  # Spread across months
            url=None,
            chunk_index=i,
            total_chunks=15,
        )
        for i in range(15)
    ]


def test_sentiment_extractor_handles_json_error(test_config, test_chunk):
    """Test that sentiment extraction handles JSON parse errors."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        # Mock OpenAI response with invalid JSON
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Sorry, I can't do that."

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        # Should return default result without raising
        assert isinstance(result, SentimentResult)
        assert result.score == 0.0
        assert result.confidence == 0.0
        assert result.summary == "Parse error"


def test_sentiment_extractor_infinity_score_does_not_clamp_silently(
    test_config, test_chunk
):
    """Same regression as the NaN case, for +Infinity - clamping
    +Infinity to 1.0 happens to look "correct" numerically, but it still
    masks a genuine provider malfunction as a legitimate strong-buy score
    rather than flagging it."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            '{"score": Infinity, "confidence": 0.9, "key_positive": [], '
            '"key_negative": [], "summary": "test"}'
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert result.score == 0.0
        assert result.confidence == 0.0
        assert result.summary == "Invalid score from provider"


def test_sentiment_extractor_nan_score_is_unreliable(test_config, test_chunk):
    """The NaN-guard fallback result must also be flagged unreliable."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            '{"score": NaN, "confidence": 0.9, "key_positive": [], '
            '"key_negative": [], "summary": "test"}'
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert result.reliable is False


def test_sentiment_extractor_api_exception_is_unreliable(test_config, test_chunk):
    """An unhandled provider exception during extraction must also produce
    an unreliable fallback result, not a genuine-looking neutral one."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("provider down")
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert result.score == 0.0
        assert result.reliable is False


def test_extract_ticker_sentiment_propagates_reliable_flag(test_config, test_chunk):
    """extract_ticker_sentiment's SentimentSignal output must carry the
    per-chunk reliable flag through from the SentimentResult."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "unparseable garbage"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        signals = extractor.extract_ticker_sentiment("AAPL", [test_chunk])

        assert len(signals) == 1
        assert signals[0].reliable is False


def test_extract_ticker_sentiment_returns_most_recent(test_config, test_chunks):
    """Test that extract_ticker_sentiment returns at most 10 most recent chunks."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        # Mock OpenAI response
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 0.6,
                "confidence": 0.8,
                "key_positive": ["revenue growth"],
                "key_negative": [],
                "summary": "Positive outlook.",
            }
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)

        # Extract sentiment for 15 chunks (should only process 10)
        signals = extractor.extract_ticker_sentiment("AAPL", test_chunks)

        # Should return at most 10 signals
        assert len(signals) <= 10

        # Should be sorted by date descending
        dates = [s.date for s in signals]
        assert dates == sorted(dates, reverse=True)

        # All should be for AAPL
        assert all(s.ticker == "AAPL" for s in signals)


def test_sentiment_positive_keywords_extracted(test_config, test_chunk):
    """Test that positive keywords are correctly extracted."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        # Mock response with specific positive keywords
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 0.85,
                "confidence": 0.9,
                "key_positive": [
                    "exceptional iPhone sales",
                    "strong revenue growth",
                    "robust demand",
                ],
                "key_negative": [],
                "summary": "Highly positive financial results.",
            }
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        # Should contain specific positive keywords
        assert "exceptional iPhone sales" in result.key_positive
        assert "strong revenue growth" in result.key_positive
        assert "robust demand" in result.key_positive
        assert len(result.key_positive) <= 3  # Max 3 as per spec


@pytest.mark.parametrize("answer", ["[" * 100_000, '{"score": 1' + "0" * 5000 + "}"])
def test_model_answer_json_refuses_to_decode_is_a_parse_error(test_config, answer):
    """These raise RecursionError and ValueError, not JSONDecodeError."""
    with patch("alphasignal.generation.sentiment.OpenAI"):
        extractor = SentimentExtractor(test_config)
    assert extractor._parse_sentiment_json(answer) == ({}, False)
