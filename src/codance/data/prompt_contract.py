"""Parse a model-generated event rewrite for video inference."""

import json
from dataclasses import dataclass

EVENT_CONTRACT = "future_event_v1"


@dataclass(frozen=True)
class PromptContract:
    name: str = EVENT_CONTRACT
    max_words: int = 256

    def source_event(self, source_prompt: str) -> str:
        return source_prompt.strip()

    def compose(self, source_prompt: str, event: str) -> str:
        return event

    def parse(self, text: str) -> str:
        cleaned = text.replace("<|im_end|>", "").split("</think>")[-1].strip()
        if cleaned.startswith("```") and cleaned.endswith("```"):
            cleaned = cleaned[3:-3].removeprefix("json").strip()
        payload = json.loads(cleaned)
        event = " ".join(payload["rewritten_event"].split())
        if set(payload) != {"rewritten_event"} or not event or len(event.split()) > self.max_words:
            raise ValueError(f"rewrite requires one rewritten_event of 1–{self.max_words} words")
        if event[-1] not in ".!?":
            raise ValueError("rewrite requires complete future-event sentences")
        return event

    def messages(self, source_prompt: str, system_prompt: str, duration_seconds: float) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt.rstrip("\n")},
            {
                "role": "user",
                "content": (
                    f"Source prompt (authoritative):\n{source_prompt.strip()}\n\n"
                    f"Available continuation: {duration_seconds:.6f} seconds.\n"
                    'Continue from the attached starting image. Return {"rewritten_event":"..."}.'
                ),
            },
        ]


CONTRACTS = {EVENT_CONTRACT: PromptContract()}
