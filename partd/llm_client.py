"""
llm_client.py

A reusable LLM client for the Tata Play Retention Co-pilot.
Supports offline mock mode and optional live OpenRouter mode.
"""

import os
import time
import warnings

import requests
import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the configured LLM.

    Uses mock_llm by default. Set LLM_MODE=live to use OpenRouter.
    Retries only HTTP 429 responses, with exponential backoff.
    Returns the assistant's response text.
    """

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "mock":
        url = mock_llm.URL
        api_key = os.getenv("OPENROUTER_API_KEY", "mock-key")
        post_function = mock_llm.post

    elif mode == "live":
        url = os.getenv(
            "OPENROUTER_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is missing. Set it before using live mode."
            )

        post_function = requests.post

    else:
        raise ValueError(
            "Invalid LLM_MODE. Choose 'mock' or 'live'."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):

        try:
            response = post_function(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )

        except requests.RequestException as error:
            raise RuntimeError(
                f"LLM request failed: {error}"
            ) from error

        if response.status_code == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM rate limit exceeded after 3 retries."
            )

        if response.status_code == 400:
            raise RuntimeError(
                f"LLM returned HTTP 400: Bad request. Details: {response.text}"
            )

        if response.status_code == 401:
            raise RuntimeError(
                "LLM returned HTTP 401: Unauthorized. Check your API key."
            )

        if response.status_code == 404:
            raise RuntimeError(
                f"LLM returned HTTP 404: Endpoint or model not found. Details: {response.text}"
            )

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: "
                f"{response.text}"
            )

        try:
            result = response.json()
            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")

        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "LLM returned an unexpected response format."
            ) from error

        if finish_reason == "length":
            warnings.warn(
                "LLM response was truncated because max_tokens was reached.",
                RuntimeWarning
            )

        return content

    raise RuntimeError("LLM request failed unexpectedly.")
