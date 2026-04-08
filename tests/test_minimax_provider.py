"""Unit and integration tests for MiniMax provider support via LiteLLM."""
import os

import pytest
from llama_index.llms.base import BaseLLM

from autollm.auto.llm import AutoLiteLLM
from autollm.utils.constants import MINIMAX_API_BASE, MINIMAX_DEFAULT_MODEL, MINIMAX_MODELS

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY")


# ---------------------------------------------------------------------------
# Unit tests — no network calls, no API key required
# ---------------------------------------------------------------------------

class TestMiniMaxConstants:
    def test_api_base_is_international(self):
        assert MINIMAX_API_BASE == "https://api.minimax.io/v1"

    def test_default_model(self):
        assert MINIMAX_DEFAULT_MODEL == "openai/MiniMax-M2.7"

    def test_model_list(self):
        assert "openai/MiniMax-M2.7" in MINIMAX_MODELS
        assert "openai/MiniMax-M2.7-highspeed" in MINIMAX_MODELS
        assert len(MINIMAX_MODELS) == 2


class TestAutoLiteLLMMiniMax:
    def test_creates_instance_with_minimax_params(self):
        llm = AutoLiteLLM.from_defaults(
            model=MINIMAX_DEFAULT_MODEL,
            api_base=MINIMAX_API_BASE,
            api_key="test-key",
            temperature=1.0,
        )
        assert isinstance(llm, BaseLLM)

    def test_api_key_accepted(self):
        """Ensure api_key parameter is forwarded into additional_kwargs."""
        llm = AutoLiteLLM.from_defaults(
            model=MINIMAX_DEFAULT_MODEL,
            api_base=MINIMAX_API_BASE,
            api_key="test-minimax-key",
        )
        assert llm.additional_kwargs.get("api_key") == "test-minimax-key"

    def test_api_base_accepted(self):
        """Ensure api_base parameter is forwarded into additional_kwargs."""
        llm = AutoLiteLLM.from_defaults(
            model=MINIMAX_DEFAULT_MODEL,
            api_base=MINIMAX_API_BASE,
            api_key="test-key",
        )
        assert llm.additional_kwargs.get("api_base") == MINIMAX_API_BASE

    def test_temperature_one_accepted(self):
        """MiniMax requires temperature in (0.0, 1.0]; verify 1.0 is accepted."""
        llm = AutoLiteLLM.from_defaults(
            model=MINIMAX_DEFAULT_MODEL,
            api_base=MINIMAX_API_BASE,
            api_key="test-key",
            temperature=1.0,
        )
        assert llm.temperature == 1.0

    def test_highspeed_model_accepted(self):
        llm = AutoLiteLLM.from_defaults(
            model="openai/MiniMax-M2.7-highspeed",
            api_base=MINIMAX_API_BASE,
            api_key="test-key",
        )
        assert llm.model == "openai/MiniMax-M2.7-highspeed"


# ---------------------------------------------------------------------------
# Integration tests — require MINIMAX_API_KEY in environment
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not MINIMAX_API_KEY, reason="MINIMAX_API_KEY not set")
class TestMiniMaxIntegration:
    def test_basic_chat(self):
        from llama_index.llms import ChatMessage, ChatResponse

        llm = AutoLiteLLM.from_defaults(
            model=MINIMAX_DEFAULT_MODEL,
            api_base=MINIMAX_API_BASE,
            api_key=MINIMAX_API_KEY,
            temperature=1.0,
            max_tokens=32,
        )
        message = ChatMessage(role="user", content='Reply with the single word "pong".')
        response = llm.chat([message])
        assert isinstance(response, ChatResponse)
        assert response.message.content

    def test_highspeed_model_chat(self):
        from llama_index.llms import ChatMessage, ChatResponse

        llm = AutoLiteLLM.from_defaults(
            model="openai/MiniMax-M2.7-highspeed",
            api_base=MINIMAX_API_BASE,
            api_key=MINIMAX_API_KEY,
            temperature=1.0,
            max_tokens=32,
        )
        message = ChatMessage(role="user", content='Reply with the single word "pong".')
        response = llm.chat([message])
        assert isinstance(response, ChatResponse)
        assert response.message.content
