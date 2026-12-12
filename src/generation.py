"""OpenRouter generation and shared HTTP transport."""

import json
import threading
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "meta/muse-ember-1.1:free"
CHAT = "https://openrouter.ai/api/v1/chat/completions"


class RequestError(RuntimeError):
    def __init__(self, request, cause):
        self.status = getattr(cause, "code", None)
        super().__init__(f"{request.get_method()} {request.full_url}: "
                         f"{self.status or type(cause).__name__}")


def request(url, headers, payload=None, *, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data, {**headers, "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        raise RequestError(req, exc) from exc


@dataclass(frozen=True)
class Length:
    minimum: int
    target: int
    maximum: int

    def accepts(self, words):
        return self.minimum <= words <= self.maximum


PILOT_LENGTH = Length(270, 285, 300)
FAST_LENGTH = Length(145, 170, 190)
PENGUINS = {"instruction": "Write a factual paragraph about the lives of penguins.", "input": ""}


class OpenRouter:
    def __init__(self, key, *, interval=0, transport=request):
        self.headers = {"Authorization": f"Bearer {key}"}
        self.interval = interval
        self.transport = transport
        self.lock = threading.Lock()
        self.next_start = 0

    def generate(self, prefix="", *, prompt=PENGUINS, length=PILOT_LENGTH):
        instruction, context = prompt["instruction"], prompt.get("input")
        prompt = instruction + (f"\nInput: {context}" if context else "")
        prompt += (f"\nAnswer in one standalone English paragraph. Aim for {length.target} words "
                   f"({length.minimum}–{length.maximum} inclusive). No title, markup, or commentary.")
        if prefix:
            remaining = max(1, length.target - len(prefix.split()))
            prompt += (f"\nContinue this exact prefix in about {remaining} more words. "
                       "Output only the continuation; do not repeat or edit the prefix."
                       f"\n\n{prefix}")
        payload = {
            "model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 1.0, "reasoning": {"effort": "minimal"}, "max_tokens": 2048,
        }
        if self.interval:
            with self.lock:
                time.sleep(max(0, self.next_start - time.monotonic()))
                self.next_start = time.monotonic() + self.interval
        response = self.transport(CHAT, self.headers, payload, timeout=60)
        choice = response["choices"][0]
        content = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not isinstance(content, str):
            return ""
        suffix = " ".join(content.split())
        if not suffix or (prefix and (suffix == prefix or suffix.startswith(prefix + " "))):
            return ""
        return f"{prefix} {suffix}" if prefix else suffix
