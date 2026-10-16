"""Middleware: the production control layer around the ReAct agent.

📚 COURSE: Sprint 3 · Part 2 "Middleware - production agent control"
    Middleware intercepts the agent loop at fixed points (hooks) so we can
    inspect, modify and decide, without touching the tools or the prompt.

    Hook used here       What we do with it
    ──────────────────   ──────────────────────────────────────────────────
    before_model         report "thinking" progress to the UI
    wrap_tool_call       audit trail (timing, args), error handling,
                         doom-loop detection, progress events

Plus built-in middleware assembled in `build_middleware()`:
    ToolCallLimitMiddleware   stops runaway loops (Sprint 3 · Part 1 "Runaway loops")
    ModelCallLimitMiddleware  caps LLM calls per question (cost control)
    PIIMiddleware             redacts emails in tool results and final output

Execution order reminder from the course: before_* hooks run first-to-last,
wrap_* hooks nest (the first one wraps all the others), after_* run last-to-first.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from feedback_lens.config import settings

# Same tool + same arguments this many times in one run = the agent is stuck.
# 📚 COURSE: Sprint 3 · Part 5 OpenCode "Doom loop detection ... The threshold of 3
# is intentional: some legitimate patterns involve calling the same tool twice".
DOOM_LOOP_THRESHOLD = 3

EventSink = Callable[[dict[str, Any]], None]


class AuditMiddleware(AgentMiddleware):
    """Records a trace of every step and keeps the agent out of trouble.

    One instance is created per user question, so `self.trace` only contains
    the steps of the current question.
    """

    def __init__(self, on_event: EventSink | None = None) -> None:
        super().__init__()
        self.on_event = on_event or (lambda event: None)
        self.trace: list[dict[str, Any]] = []
        self._call_counts: Counter[str] = Counter()
        self._model_calls = 0

    # --- hook 1: before every LLM call ------------------------------------
    def before_model(self, state, runtime) -> dict[str, Any] | None:
        self._model_calls += 1
        # The "Thought" step of ReAct: the model is deciding what to do next.
        self.on_event({"type": "thinking", "step": self._model_calls})
        return None  # None = do not change the state

    # --- hook 2: around every tool call -----------------------------------
    def wrap_tool_call(self, request: ToolCallRequest,
                       handler: Callable[[ToolCallRequest], ToolMessage | Command]) -> ToolMessage | Command:
        name = request.tool_call["name"]
        args = request.tool_call.get("args", {})
        call_id = request.tool_call["id"]

        # (a) Doom-loop detection: refuse the 3rd identical call.
        signature = name + json.dumps(args, sort_keys=True, default=str)
        self._call_counts[signature] += 1
        if self._call_counts[signature] >= DOOM_LOOP_THRESHOLD:
            self._record(name, args, 0.0, "blocked: repeated identical call")
            return ToolMessage(
                content=f"You already called {name} with these exact arguments "
                        f"{DOOM_LOOP_THRESHOLD - 1} times. Change your approach or answer with what you have.",
                tool_call_id=call_id, status="error")

        # (b) The "Action" step of ReAct: tell the UI what is happening.
        self.on_event({"type": "tool_start", "tool": name, "args": args})
        started = time.perf_counter()
        try:
            result = handler(request)  # run the actual tool (and inner middleware)
            status = "ok"
        except Exception as err:  # noqa: BLE001
            # (c) Error handling: a crashing tool must not crash the whole agent.
            # We hand the error to the LLM as an "Observation" so it can recover.
            result = ToolMessage(content=f"Tool '{name}' failed: {type(err).__name__}: {err}",
                                 tool_call_id=call_id, status="error")
            status = f"error: {err}"
        elapsed = (time.perf_counter() - started) * 1000

        # (d) The "Observation" step: record a short preview of what came back.
        self._record(name, args, elapsed, status, _preview(result))
        self.on_event({"type": "tool_end", "tool": name, "ms": round(elapsed), "status": status})
        return result

    def _record(self, tool: str, args: dict, ms: float, status: str, preview: str = "") -> None:
        self.trace.append({"tool": tool, "args": args, "ms": round(ms), "status": status,
                           "preview": preview[:400]})


def _preview(result: ToolMessage | Command) -> str:
    """Extract the text the LLM will read from a tool result."""
    if isinstance(result, ToolMessage):
        return str(result.content)
    if isinstance(result, Command) and isinstance(result.update, dict):
        for msg in result.update.get("messages", []):
            if isinstance(msg, ToolMessage):
                return str(msg.content)
    return ""


def build_middleware(on_event: EventSink | None = None,
                     max_tool_calls: int | None = None) -> tuple[list[AgentMiddleware], AuditMiddleware]:
    """Assemble the middleware stack. Returns (stack, audit) so the caller can read audit.trace."""
    audit = AuditMiddleware(on_event)
    stack: list[AgentMiddleware] = [
        audit,
        # exit_behavior="continue": further tool calls are refused with an error
        # message, so the model can still write a final answer with what it has.
        ToolCallLimitMiddleware(run_limit=max_tool_calls or settings.max_agent_tool_calls,
                                exit_behavior="continue"),
        ModelCallLimitMiddleware(run_limit=settings.max_model_calls, exit_behavior="end"),
        # 📚 COURSE: Sprint 3 · Part 2 "Built-in middleware: PIIMiddleware redacts
        # personally identifiable information". Database PII is already NULL
        # (database.py); this catches emails coming from anywhere else.
        PIIMiddleware("email", strategy="redact", apply_to_input=True,
                      apply_to_output=True, apply_to_tool_results=True),
    ]
    return stack, audit
