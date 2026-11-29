"""Minimal OpenAI-compatible chat client with retry, timing and token accounting, plus a fake client for tests.

    python -m eval.llm --list qwen3-27b        # list models the provider offers (checks key and model id)
    python -m eval.llm --ping gpt-oss-20b      # one tiny call
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "models" / "config.yaml"
THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is used up. The run must stop instead of logging failed calls as results."""


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None
    retries: int = 0      # number of retried calls (rate limit or server error); their waiting time is not in latency_s


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def strip_think(text: str) -> str:
    text = THINK.sub("", text)
    if "</think>" in text:  # opening tag was consumed by the chat template
        text = text.split("</think>", 1)[1]
    return text.strip()


class OpenAICompatClient:
    def __init__(self, name: str, config: dict[str, Any] | None = None):
        config = config or load_config()
        self.name = name
        self.cfg = config["models"][name]
        self.defaults = config.get("defaults", {})
        key_env = self.cfg.get("api_key_env")
        self.api_key = os.environ.get(key_env, "") if key_env else ""
        local = "localhost" in self.cfg["base_url"] or "127.0.0.1" in self.cfg["base_url"]
        if key_env and not self.api_key and not local:
            raise RuntimeError(f"{name}: environment variable {key_env} is not set")

    @staticmethod
    def _sleep(seconds: float) -> float:
        time.sleep(seconds)
        return seconds

    def chat(self, messages: list[dict[str, str]], params: dict[str, Any], variant: dict[str, Any]) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.cfg["model_id"],
            "messages": messages,
            "temperature": params.get("temperature", 0.0),
            "max_tokens": variant.get("max_tokens", params.get("max_tokens", 800)),
            "seed": self.defaults.get("seed", 7),
        }
        for key in ("reasoning_effort", "response_format"):
            if key in variant:
                payload[key] = variant[key]
        payload.update(variant.get("request_overrides", {}))
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        retries = int(self.defaults.get("max_retries", 6))
        start = time.perf_counter()
        last_error = "unknown"
        slept = 0.0
        for attempt in range(retries):
            try:
                r = httpx.post(url, json=payload, headers=headers, timeout=float(self.defaults.get("timeout_s", 120)))
            except httpx.HTTPError as e:
                last_error = f"{type(e).__name__}: {e}"
                slept += self._sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 429 and ("per day" in r.text or "(TPD)" in r.text or "(RPD)" in r.text):
                raise QuotaExhausted(f"{self.name}: daily quota reached: {r.text[:300]}")
            if r.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {r.status_code}"
                wait = float(r.headers.get("retry-after", 0) or 0) or min(2 ** attempt, 30)
                slept += self._sleep(wait + 0.5)
                continue
            if r.status_code != 200:
                return LLMResult("", latency_s=time.perf_counter() - start - slept, error=f"HTTP {r.status_code}: {r.text[:300]}", retries=attempt)
            body = r.json()
            msg = body["choices"][0]["message"]
            text = msg.get("content") or ""
            if variant.get("strip_think_tags", True):
                text = strip_think(text)
            usage = body.get("usage", {})
            return LLMResult(text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                             time.perf_counter() - start - slept, retries=attempt)
        return LLMResult("", latency_s=time.perf_counter() - start - slept, retries=retries, error=f"gave up after {retries} tries: {last_error}")


class FakeClient:
    """Test double. `reply` receives the messages and returns the text of the answer."""

    def __init__(self, reply: Callable[[list[dict[str, str]]], str]):
        self.reply = reply
        self.name = "fake"
        self.calls = 0

    def chat(self, messages, params, variant) -> LLMResult:
        self.calls += 1
        text = self.reply(messages)
        return LLMResult(text, input_tokens=sum(len(m["content"]) // 4 for m in messages),
                         output_tokens=len(text) // 4, latency_s=0.001)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", metavar="MODEL", help="list the models the provider of MODEL offers")
    ap.add_argument("--ping", metavar="MODEL")
    args = ap.parse_args()
    cfg = load_config()
    if args.list:
        c = OpenAICompatClient(args.list, cfg)
        r = httpx.get(c.cfg["base_url"].rstrip("/") + "/models", headers={"Authorization": f"Bearer {c.api_key}"}, timeout=30)
        for m in r.json().get("data", []):
            print(m.get("id"))
    if args.ping:
        c = OpenAICompatClient(args.ping, cfg)
        res = c.chat([{"role": "user", "content": "Reply with the single word: ok"}], {"max_tokens": 200}, {})
        print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

