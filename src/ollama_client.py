"""HTTP client for the native Ollama API (used here as the "judge" LLM,
hosted separately from the model under test, to avoid self-evaluation).

Contract confirmed directly against the server:

    POST /api/chat
    body: {"model": "gemma3:1b", "messages": [{"role": "user", "content": "..."}], "stream": false}
    resp: {
        "model": "gemma3:1b",
        "message": {"role": "assistant", "content": "..."},
        "done": true,
        ...
    }
"""

from dataclasses import dataclass
from typing import Optional

import requests


@dataclass
class ChatResult:
    content: str
    raw: dict


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def list_models(self) -> dict:
        resp = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def chat(self, prompt: str, model: Optional[str] = None) -> ChatResult:
        payload = {
            "model": model or self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        resp = requests.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        return ChatResult(content=content, raw=data)
