"""Stand-in for the Ollama client: replays queued replies and records calls."""

import json


class FakeOllama:
    def __init__(self, *replies) -> None:
        """Each reply is a dict (sent as JSON), a raw string, or an exception."""
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return {"message": {"content": content}}

    def prompt(self, index: int = 0) -> str:
        return "\n".join(m["content"] for m in self.calls[index]["messages"])
