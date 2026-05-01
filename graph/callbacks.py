import time
from typing import Any
from uuid import UUID

import structlog
from langchain_core.callbacks import BaseCallbackHandler

log = structlog.get_logger()

_RESULT_MAX_LEN = 300


def _truncate(text: str) -> str:
    if len(text) <= _RESULT_MAX_LEN:
        return text
    return text[:_RESULT_MAX_LEN] + "..."


class AgentCallbackHandler(BaseCallbackHandler):
    """Emits structured JSON log events for tool calls and LLM invocations."""

    def __init__(self) -> None:
        super().__init__()
        self._tool_start_times: dict[str, float] = {}
        self._llm_start_times: dict[str, float] = {}

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", "unknown")
        self._tool_start_times[str(run_id)] = time.monotonic()
        log.info("tool.start", tool=tool_name, input=_truncate(input_str))

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        tool_name = kwargs.get("name") or (
            output.tool if hasattr(output, "tool") else "unknown"
        )
        duration_ms = self._elapsed_ms(self._tool_start_times, str(run_id))
        # output is a ToolMessage — extract its text content
        if hasattr(output, "content"):
            raw = output.content
            result_str = raw if isinstance(raw, str) else str(raw)
        else:
            result_str = str(output)
        log.info(
            "tool.end",
            tool=tool_name,
            result=_truncate(result_str),
            duration_ms=duration_ms,
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        tool_name = kwargs.get("name", "unknown")
        duration_ms = self._elapsed_ms(self._tool_start_times, str(run_id))
        log.error(
            "tool.error",
            tool=tool_name,
            error=str(error),
            duration_ms=duration_ms,
        )

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        model = (serialized.get("kwargs") or {}).get("model") or serialized.get(
            "name", "unknown"
        )
        self._llm_start_times[str(run_id)] = time.monotonic()
        log.info("llm.start", model=model)

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        duration_ms = self._elapsed_ms(self._llm_start_times, str(run_id))
        token_usage: dict[str, int] = {}
        try:
            usage = response.llm_output.get("usage") or response.llm_output.get(
                "token_usage", {}
            )
            if usage:
                token_usage = {
                    "input_tokens": usage.get("prompt_tokens")
                    or usage.get("input_tokens", 0),
                    "output_tokens": usage.get("completion_tokens")
                    or usage.get("output_tokens", 0),
                }
        except Exception:
            pass
        log.info("llm.end", duration_ms=duration_ms, **token_usage)

    @staticmethod
    def _elapsed_ms(store: dict[str, float], key: str) -> int:
        start = store.pop(key, None)
        if start is None:
            return -1
        return round((time.monotonic() - start) * 1000)
