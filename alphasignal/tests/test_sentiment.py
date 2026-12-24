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


def test_sentiment_extractor_returns_valid_score(test_config, test_chunk):
    """Test that sentiment extraction returns valid scores."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        # Mock OpenAI response with valid JSON
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 0.75,
                "confidence": 0.85,
                "key_positive": [
                    "strong revenue growth",
                    "exceptional iPhone sales",
                    "robust demand",
                ],
                "key_negative": [],
                "summary": "Positive sentiment driven by strong sales performance.",
            }
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        # Should return valid SentimentResult
        assert isinstance(result, SentimentResult)
        assert -1.0 <= result.score <= 1.0
        assert 0.0 <= result.confidence <= 1.0
        assert result.score == 0.75
        assert result.confidence == 0.85
        assert len(result.key_positive) == 3
        assert "strong revenue growth" in result.key_positive


def test_sentiment_extractor_caches_results(test_config, test_chunk):
    """Test that sentiment extraction caches results."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        # Mock OpenAI response
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 0.5,
                "confidence": 0.7,
                "key_positive": ["growth"],
                "key_negative": [],
                "summary": "Neutral to positive sentiment.",
            }
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)

        # First call
        result1 = extractor.extract_sentiment(test_chunk)

        # Second call
        result2 = extractor.extract_sentiment(test_chunk)

        # OpenAI should only be called once
        assert mock_client.chat.completions.create.call_count == 1

        # Results should be identical
        assert result1.score == result2.score
        assert result1.confidence == result2.confidence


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


def test_sentiment_extractor_nan_score_does_not_clamp_to_max_bullish(
    test_config, test_chunk
):
    """Regression test: NaN score/confidence from the LLM provider must
    NOT silently clamp to 1.0 (max bullish) - Python's max()/min() don't
    special-case NaN, so max(-1.0, min(1.0, nan)) previously evaluated to
    1.0, turning a provider malfunction into a false maximum-bullish
    signal. Must fail safe to neutral instead, like a JSON parse error."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        # json.dumps can't emit NaN in strict mode, but Python's json module
        # (used by _parse_sentiment_json) accepts the bare NaN/Infinity
        # tokens by default - exactly what a malformed provider response
        # could contain.
        mock_response.choices[0].message.content = (
            '{"score": NaN, "confidence": 0.9, "key_positive": [], '
            '"key_negative": [], "summary": "test"}'
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert isinstance(result, SentimentResult)
        assert result.score == 0.0
        assert result.confidence == 0.0
        assert result.summary == "Invalid score from provider"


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


def test_sentiment_extractor_out_of_range_score_is_unreliable(test_config, test_chunk):
    """An out-of-range finite score cannot become an actionable prediction."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 1.5,
                "confidence": 0.9,
                "key_positive": [],
                "key_negative": [],
                "summary": "test",
            }
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert result.score == 0.0
        assert result.reliable is False
        assert result.summary == "Invalid score from provider"


def test_sentiment_extractor_genuine_neutral_is_reliable(test_config, test_chunk):
    """A zero score supported by balanced evidence is reliable."""
    from dataclasses import replace

    test_chunk = replace(
        test_chunk, text="Sales rose and margins fell.", content_hash=""
    )
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 0.0,
                "confidence": 0.55,
                "key_positive": ["Sales rose"],
                "key_negative": ["margins fell"],
                "summary": "Balanced, no clear directional sentiment.",
            }
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert result.score == 0.0
        assert result.reliable is True


def test_sentiment_extractor_json_parse_failure_is_unreliable(test_config, test_chunk):
    """A provider response that can't be parsed as JSON must be flagged
    unreliable, not presented as an equally-valid neutral prediction."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not json at all"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        result = extractor.extract_sentiment(test_chunk)

        assert result.score == 0.0
        assert result.reliable is False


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


def test_sentiment_signal_score_range(test_config, test_chunks):
    """Test that all sentiment signals have scores in valid range."""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        # Mock varying scores
        scores = [0.8, -0.3, 0.5, -0.7, 0.2, 0.9, -0.1, 0.4, -0.5, 0.6]

        def make_response(score):
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = json.dumps(
                {
                    "score": score,
                    "confidence": 0.8,
                    "key_positive": ["positive"],
                    "key_negative": ["negative"],
                    "summary": f"Sentiment score: {score}",
                }
            )
            return mock_response

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            make_response(s) for s in scores
        ]
        MockOpenAI.return_value = mock_client

        extractor = SentimentExtractor(test_config)
        signals = extractor.extract_ticker_sentiment("AAPL", test_chunks[:10])

        # All scores should be in [-1, 1] range
        assert all(-1.0 <= s.score <= 1.0 for s in signals)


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


def test_sentiment_cache_keyed_by_content_not_time(test_config, test_chunk, tmp_path):
    """The score cache is persistent and keyed by (content hash, ticker, model,
    prompt version): unchanged text is never re-scored; changed text under
    the same chunk_id is. (Replaces the in-memory 24h TTL cache.)"""
    with patch("alphasignal.generation.sentiment.OpenAI") as MockOpenAI:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(
            {
                "score": 0.5,
                "confidence": 0.7,
                "key_positive": [],
                "key_negative": [],
                "summary": "Neutral sentiment.",
            }
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client
        cfg = {**test_config, "sentiment": {"cache_path": str(tmp_path / "c.json")}}
        extractor = SentimentExtractor(cfg)

        extractor.extract_sentiment(test_chunk)
        extractor.extract_sentiment(test_chunk)
        assert mock_client.chat.completions.create.call_count == 1

        from dataclasses import replace

        changed = replace(
            test_chunk, text=test_chunk.text + " Updated.", content_hash=""
        )
        extractor.extract_sentiment(changed)
        assert mock_client.chat.completions.create.call_count == 2


@pytest.mark.parametrize("answer", ["[" * 100_000, '{"score": 1' + "0" * 5000 + "}"])
def test_model_answer_json_refuses_to_decode_is_a_parse_error(test_config, answer):
    """These raise RecursionError and ValueError, not JSONDecodeError."""
    with patch("alphasignal.generation.sentiment.OpenAI"):
        extractor = SentimentExtractor(test_config)
    assert extractor._parse_sentiment_json(answer) == ({}, False)
