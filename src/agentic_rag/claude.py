"""One request to Claude. Swap this class to use another model or provider."""

from typing import Any

MODEL = "claude-opus-5-5"
# These models can decline a request and let another model answer it instead.
_WITH_FALLBACK = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}


class ModelError(RuntimeError):
    pass


class Claude:
    def __init__(self, model: str = MODEL, effort: str = "medium", client: Any = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort = client, model, effort

    def turn(self, system: str, messages: list[dict], tools: list[dict], last: bool) -> Any:
        """Return the reply. ``last`` means no more tool calls are allowed."""
        options: dict[str, Any] = {}
        if self.model in _WITH_FALLBACK:
            options = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        if "haiku-4-5" not in self.model:
            options["output_config"] = {"effort": self.effort}
        reply = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            tools=tools,
            tool_choice={"type": "none" if last else "auto"},
            cache_control={"type": "ephemeral"},  # every step resends the conversation
            **options,
        )
        if reply.stop_reason == "refusal":
            raise ModelError(f"{self.model} declined the request")
        if reply.stop_reason == "max_tokens":
            raise ModelError("the reply was cut off at the token limit")
        return reply
