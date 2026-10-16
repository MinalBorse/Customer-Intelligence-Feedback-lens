"""A fake chat model for every LLM job in Feedback Lens (no API key, no cost, deterministic)."""

from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

NEG_WORDS = r"disappoint|enttäusch|déçu|rozczarow|never again|nie wieder|broke|kaputt|does nothing|cancel"


class LensFakeModel(BaseChatModel):
    drop_one_id: bool = False        # classifier "forgets" an item in big batches (tests retry)
    invent_citation_first: bool = False  # agent cites a non-retrieved id on its first try
    calls: dict = {}

    @property
    def _llm_type(self) -> str:
        return "lens-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
        if system.startswith("You label customer feedback"):
            msg = self._classify(messages)
        elif system.startswith("You name clusters"):
            msg = AIMessage(content="", tool_calls=[{"id": "n", "name": "ThemeName",
                                                     "args": {"label": "Fake theme", "description": "Fake."}}])
        else:
            msg = self._ask(messages)
        self.calls[msg.tool_calls[0]["name"] if msg.tool_calls else "text"] = \
            self.calls.get(msg.tool_calls[0]["name"] if msg.tool_calls else "text", 0) + 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _classify(self, messages):
        batch = str(messages[-1].content)
        reviews = re.findall(r'<review id="(\d+)" stars="[^"]*">(.*?)</review>', batch)
        items = []
        for i, (rid, text) in enumerate(reviews):
            if self.drop_one_id and len(reviews) > 5 and i == 0:
                continue  # simulate a model that skips an item in a long batch
            neg = re.search(NEG_WORDS, text.lower())
            items.append({"id": int(rid), "language": "en", "sentiment": "negative" if neg else "positive",
                          "sentiment_score": -0.6 if neg else 0.6, "topics": ["other"], "urgency": "low",
                          "summary_en": text[:60], "suspicious": "instructions" in text.lower()})
        items.append({"id": 99_999_999, "language": "en", "sentiment": "positive", "sentiment_score": 1,
                      "topics": ["other"], "urgency": "low", "summary_en": "invented", "suspicious": False})
        return AIMessage(content="", tool_calls=[{"id": "b", "name": "BatchLabels", "args": {"items": items}}])

    def _ask(self, messages):
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        fixing = any(isinstance(m, HumanMessage) and "citation problems" in str(m.content) for m in messages)
        if not tool_msgs:
            return AIMessage(content="", tool_calls=[{"id": "s1", "name": "search_feedback", "args": {
                "query": "pay button app", "topic": "payment_checkout", "date_from": "2026-03-10",
                "date_to": "2026-03-17"}}])
        first = re.search(r"\[#(\d+)\][^:]*\): (.+)", str(tool_msgs[-1].content))
        fid, text = first.group(1), first.group(2)
        quote = " ".join(text.split()[:5])
        if self.invent_citation_first and not fixing:
            return AIMessage(content=f'Customers could not pay in the app [#{fid}] and "the app ate my money" [#424242].')
        return AIMessage(content=f'Customers could not pay in the app: "{quote}" [#{fid}].')
