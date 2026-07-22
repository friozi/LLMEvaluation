"""HTTP client for the local LM Studio API.

Contract observed in the server logs:

    POST /api/v1/chat
    body: {"model": "<name>", "input": "<prompt>"}
    resp: {
        "model_instance_id": "...",
        "output": [
            {"type": "reasoning", "content": "..."},   # optional, "thinking" models
            {"type": "message", "content": "..."},     # final answer to the user
        ],
        "stats": {...},
        "response_id": "...",
    }

If the server's contract changes, only adjust `_parse_response` and the
methods below — the rest of the framework only depends on `ChatResult`.
"""

from dataclasses import dataclass
from typing import Optional

import requests


@dataclass
class ChatResult:
    content: str
    reasoning: Optional[str]
    stats: dict
    raw: dict


class LMStudioClient:
    def __init__(self, base_url: str, model: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, method: str, path: str, *, json: Optional[dict] = None) -> dict:
        resp = requests.request(
            method, f"{self.base_url}{path}", json=json, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def list_models(self) -> dict:
        return self._request("GET", "/api/v1/models")

    def load_model(self, model: Optional[str] = None) -> dict:
        return self._request(
            "POST", "/api/v1/models/load", json={"model": model or self.model}
        )

    def download_model(self, model: str) -> dict:
        return self._request("POST", "/api/v1/models/download", json={"model": model})

    def download_status(self, job_id: str) -> dict:
        return self._request("GET", f"/api/v1/models/download/status/{job_id}")

    def chat(self, prompt: str, model: Optional[str] = None) -> ChatResult:
        payload = {"model": model or self.model, "input": prompt}
        data = self._request("POST", "/api/v1/chat", json=payload)
        return self._parse_response(data)

    @staticmethod
    def _find_output(output: list, item_type: str, *, default=None):
        return next(
            (item.get("content", default) for item in output if item.get("type") == item_type),
            default,
        )

    @classmethod
    def _parse_response(cls, data: dict) -> ChatResult:
        output = data.get("output", [])
        return ChatResult(
            content=cls._find_output(output, "message", default=""),
            reasoning=cls._find_output(output, "reasoning"),
            stats=data.get("stats", {}),
            raw=data,
        )
