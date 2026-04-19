"""
core/llm.py — thin wrapper around LLM providers.

Supports:
  - OpenAI   (default): set OPENAI_API_KEY
  - Anthropic (Claude): set ANTHROPIC_API_KEY + provider="anthropic"

Usage:
    llm = LLM()
    response = llm.chat("You are helpful.", "Explain FAISS.")
"""

import os
import json
from typing import Optional


class LLM:
    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        temperature: float = 0.0,
    ):
        self.provider = provider
        self.temperature = temperature

        if provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            self.model = model or "gpt-4o-mini"

        elif provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            self.model = model or "claude-3-5-haiku-20241022"

        else:
            raise ValueError(f"Unknown provider: {provider!r}. Use 'openai' or 'anthropic'.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(self, system_prompt: str, user_message: str) -> str:
        """Single-turn chat; returns the assistant's text response."""
        if self.provider == "openai":
            return self._openai_chat(system_prompt, user_message)
        return self._anthropic_chat(system_prompt, user_message)

    def json_chat(self, system_prompt: str, user_message: str) -> dict:
        """Like chat(), but parses the response as JSON."""
        raw = self.chat(system_prompt, user_message)
        # Strip markdown code fences if present
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(cleaned)

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    def _openai_chat(self, system_prompt: str, user_message: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
        )
        return response.choices[0].message.content.strip()

    def _anthropic_chat(self, system_prompt: str, user_message: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text.strip()
