"""OpenRouter LLM client with cost tracking."""

import json
import logging
import re

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from jobfinder.config import settings
from jobfinder.storage.database import Database

log = logging.getLogger(__name__)


class OpenRouterClient:
    """Async client for OpenRouter API with built-in cost tracking."""

    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, db: Database) -> None:
        self.db = db

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    async def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> dict:
        """Send a chat completion request to OpenRouter.

        Args:
            model: Model identifier (e.g., "minimax/minimax-m2.1")
            messages: List of {"role": "system"|"user"|"assistant", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response

        Returns:
            The full API response as a dict

        Raises:
            ValueError: If openrouter_api_key is not configured
            httpx.HTTPError: On network/API errors
        """
        if not settings.openrouter_api_key:
            raise ValueError("OpenRouter API key not configured. Set OPENROUTER_API_KEY in .env")

        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/jobfinder-cli",
            "X-Title": "JobFinder CLI",
        }

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.API_URL, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        # Log cost if usage info is available
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        # OpenRouter may provide cost directly, otherwise estimate
        cost = data.get("usage", {}).get("cost") or self._estimate_cost(
            model, prompt_tokens, completion_tokens
        )

        self.db.log_llm_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=float(cost) if cost else 0.0,
        )

        log.info(
            "LLM call: model=%s, tokens=%d+%d, cost=$%.6f",
            model, prompt_tokens, completion_tokens, float(cost) if cost else 0.0,
        )

        return data

    @staticmethod
    def extract_content(response: dict) -> str:
        """Extract the text content from an OpenRouter response.

        Returns the content of the first choice's message.
        """
        choices = response.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")

    @staticmethod
    def extract_json(response: dict) -> dict:
        """Extract JSON from an OpenRouter response.

        Handles common LLM quirks:
        1. Response wrapped in ```json ... ``` markdown blocks
        2. Response is just raw JSON
        3. Response has text before/after the JSON

        Returns parsed dict, or empty dict on failure.
        """
        content = OpenRouterClient.extract_content(response)
        if not content:
            return {}

        # Try to find JSON in markdown code block
        md_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
        if md_match:
            content = md_match.group(1)

        # Try to find a JSON object or array
        # Check arrays first — LLM ranking responses are typically arrays
        for start_char, end_char in [('[', ']'), ('{', '}')]:
            start = content.find(start_char)
            if start != -1:
                end = content.rfind(end_char)
                if end > start:
                    try:
                        return json.loads(content[start:end + 1])
                    except json.JSONDecodeError:
                        pass

                # Handle truncated responses (e.g. max_tokens cut off the closing bracket)
                if start_char == '[' and end_char == ']':
                    fragment = content[start:]
                    # Find the last complete object by finding last '}'
                    last_brace = fragment.rfind('}')
                    if last_brace != -1:
                        repaired = fragment[:last_brace + 1] + ']'
                        try:
                            return json.loads(repaired)
                        except json.JSONDecodeError:
                            pass

        # Last resort: try parsing the whole thing
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            log.warning("Failed to extract JSON from LLM response: %s", content[:200])
            return {}

    @staticmethod
    def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Rough cost estimate when OpenRouter doesn't provide one.

        Very approximate pricing per 1M tokens:
        """
        # Rough rates per 1M tokens (input, output)
        rates = {
            "minimax/minimax-m2.1": (0.5, 1.0),
            "x-ai/grok-4-1-fast": (3.0, 15.0),
        }
        input_rate, output_rate = rates.get(model, (1.0, 2.0))
        cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
        return cost
