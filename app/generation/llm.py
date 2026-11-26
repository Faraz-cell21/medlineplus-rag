"""Groq chat client wrapper."""

import re
from functools import lru_cache

import groq

from app.config import settings

# Some reasoning models (e.g. Qwen) put their thinking inside the answer text.
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class GenerationError(RuntimeError):
    """The LLM call failed. The message is safe to show to a user."""


@lru_cache(maxsize=1)
def get_client() -> groq.Groq:
    """Create the Groq client once and reuse it."""
    if not settings.groq_api_key:
        raise GenerationError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
    return groq.Groq(api_key=settings.groq_api_key, timeout=30, max_retries=2)


def complete(messages: list[dict]) -> str:
    """Send chat messages to Groq and return the answer text."""
    extra = {}
    if "gpt-oss" in settings.groq_model:
        extra["reasoning_effort"] = settings.llm_reasoning_effort

    try:
        response = get_client().chat.completions.create(
            model=settings.groq_model,
            messages=messages,
            temperature=settings.llm_temperature,
            max_completion_tokens=settings.llm_max_tokens,
            **extra,
        )
    except groq.AuthenticationError as e:
        raise GenerationError("Groq rejected the API key. Check GROQ_API_KEY in .env.") from e
    except groq.RateLimitError as e:
        raise GenerationError("Groq rate limit reached. Wait a minute and try again.") from e
    except groq.APIConnectionError as e:
        raise GenerationError("Could not reach Groq. Check your internet connection.") from e
    except groq.APIStatusError as e:
        raise GenerationError(f"Groq returned an error ({e.status_code}): {e.message}") from e

    choice = response.choices[0]
    text = THINK_BLOCK.sub("", choice.message.content or "").strip()
    if not text:
        reason = " (ran out of tokens, raise LLM_MAX_TOKENS)" if choice.finish_reason == "length" else ""
        raise GenerationError(f"The model returned an empty answer{reason}.")
    return text
