"""Adapts a local client (LMStudioClient, OllamaClient, ...) to the
DeepEvalBaseLLM interface.

This lets DeepEval's metrics (AnswerRelevancy, Faithfulness, Bias,
Toxicity, GEval, ...) use a local model as the "judge" instead of calling
the OpenAI API. Works with any client that exposes `.chat(prompt) ->
object with .content` and `.model` (duck typing), so the same adapter
serves both the model under test evaluating itself and a separate model
acting purely as judge.
"""

import asyncio
from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM


class DeepEvalLLMAdapter(DeepEvalBaseLLM):
    def __init__(self, client: Any):
        self.client = client

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        return self.client.chat(prompt).content

    async def a_generate(self, prompt: str) -> str:
        # self.generate() makes a synchronous HTTP call (requests).
        # Running that directly inside a coroutine would block the whole
        # event loop, defeating any concurrency DeepEval tries to do
        # internally (assert_test uses asyncio.gather across several
        # metrics/cases). to_thread moves the blocking call to a separate
        # thread.
        return await asyncio.to_thread(self.generate, prompt)

    def get_model_name(self) -> str:
        return self.client.model
