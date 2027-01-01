"""Generation backends and shared HTTP transport."""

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
    req = Request(url, data, {
        "User-Agent": "pangram-rewrite-experiment/0.1",
        **headers,
        "Content-Type": "application/json",
    })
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
DATAGEN_SYSTEM_PROMPT = "Talk like a human. Answer briefly, within 250 words."
DATAGEN_MAX_TOKENS = 250


def paragraph_prompt(prompt, length, style="length"):
    instruction, context = prompt["instruction"], prompt.get("input")
    text = instruction + (f"\nInput: {context}" if context else "")
    if style == "plain":
        # No length or format rules: Inkling tends to restate them as planning notes in its answer
        # ("Need ~145-190 words; must answer one standalone paragraph"). The system prompt asks for brevity.
        return text
    return (
        text + f"\nAnswer in one standalone English paragraph. Aim for {length.target} words "
        f"({length.minimum}–{length.maximum} inclusive). No title, markup, or commentary."
    )


def inkling_visible_prefill(tokenizer):
    assistant, thinking, end, text = tokenizer.convert_tokens_to_ids(
        ["<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>"]
    )
    if (assistant, thinking, end, text) != (200001, 200008, 200010, 200004):
        raise RuntimeError("Unexpected Inkling control token IDs")
    return [assistant, thinking, end, assistant, text], thinking, end


def inkling_prefilled_prompt(tokenizer, messages, prefill, end):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    if not ids or ids[-1] != end:
        raise RuntimeError("Unexpected Inkling chat template ending")
    return ids + prefill


class OpenRouter:
    model = MODEL
    url = CHAT
    accepted_finishes = ("stop",)
    native_prefix = False

    def options(self):
        return {"reasoning": {"effort": "minimal"}, "max_tokens": 2048}

    def messages(self, prompt):
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def complete(self, prompt, prefix=""):
        payload = {
            "model": self.model, "messages": self.messages(prompt),
            "temperature": 1.0, **self.options(),
        }
        choice = self.transport(self.url, self.headers, payload, timeout=60)["choices"][0]
        return choice["finish_reason"], choice["message"]["content"]

    def __init__(self, key, *, interval=0, transport=request, system_prompt=""):
        self.headers = {"Authorization": f"Bearer {key}"}
        self.interval = interval
        self.transport = transport
        self.system_prompt = system_prompt
        self.prompt_style = "length"
        self.lock = threading.Lock()
        self.next_start = 0

    def generate(self, prefix="", *, prompt=PENGUINS, length=PILOT_LENGTH):
        prompt = paragraph_prompt(prompt, length, self.prompt_style)
        if prefix and not self.native_prefix:
            remaining = max(1, length.target - len(prefix.split()))
            prompt += (f"\nContinue this exact prefix in about {remaining} more words. "
                       "Output only the continuation; do not repeat or edit the prefix."
                       f"\n\n{prefix}")
        if self.interval:
            with self.lock:
                time.sleep(max(0, self.next_start - time.monotonic()))
                self.next_start = time.monotonic() + self.interval
        finish, content = self.complete(prompt, prefix if self.native_prefix else "")
        if finish not in self.accepted_finishes or not isinstance(content, str):
            return ""
        suffix = " ".join(content.split())
        if prefix and suffix.startswith(prefix + " ") and self.native_prefix:
            suffix = suffix[len(prefix) + 1:]
        if not suffix or (prefix and (suffix == prefix or suffix.startswith(prefix + " "))):
            return ""
        return f"{prefix} {suffix}" if prefix else suffix


class Tinker(OpenRouter):
    model = "thinkingmachines/Inkling-2-Mini"
    url = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"

    def options(self):
        return {"reasoning_effort": "none", "max_completion_tokens": 768}


class TinkerPrefill(Tinker):
    url = Tinker.url.replace("/chat/completions", "/completions")

    def __init__(self, key, *, interval=0, transport=request, system_prompt="", completion_tokens=None):
        from transformers import AutoTokenizer

        super().__init__(key, interval=interval, transport=transport, system_prompt=system_prompt)
        self.completion_tokens = 512 if completion_tokens is None else completion_tokens
        if completion_tokens is not None:
            self.accepted_finishes = ("stop", "length")
            self.native_prefix = True
        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        # Close an empty reasoning span and start the visible assistant answer.
        self.prefill, self.thinking, self.end = inkling_visible_prefill(self.tokenizer)

    def complete(self, prompt, prefix=""):
        ids = inkling_prefilled_prompt(
            self.tokenizer, self.messages(prompt), self.prefill, self.end
        )
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
        payload = {
            "model": self.model, "prompt": ids + prefix_ids, "temperature": 1.0,
            "max_tokens": self.completion_tokens, "stop_token_ids": [self.end],
            "return_token_ids": True,
        }
        choice = self.transport(self.url, self.headers, payload, timeout=60)["choices"][0]
        tokens = choice["token_ids"]
        if self.thinking in tokens:
            return choice["finish_reason"], None
        return choice["finish_reason"], self.tokenizer.decode(tokens, skip_special_tokens=True)

    def generate_tokens(self, prefix_tokens, *, prompt, length):
        # Cut and continue in Inkling's own tokens: the kept prefix is prefilled as-is and the answer is
        # decoded in one piece, so no text is re-encoded, re-spaced or joined at the seam.
        messages = self.messages(paragraph_prompt(prompt, length, self.prompt_style))
        ids = inkling_prefilled_prompt(self.tokenizer, messages, self.prefill, self.end)
        payload = {
            # the whole answer, prefix included, stays within the first answer's token cap
            "model": self.model, "prompt": ids + prefix_tokens, "temperature": 1.0,
            "max_tokens": max(1, self.completion_tokens - len(prefix_tokens)), "stop_token_ids": [self.end],
            "return_token_ids": True,
        }
        choice = self.transport(self.url, self.headers, payload, timeout=60)["choices"][0]
        new = [t for t in choice["token_ids"] if t != self.end]
        if choice["finish_reason"] not in self.accepted_finishes or self.thinking in new or not new:
            return "", None
        tokens = prefix_tokens + new
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip(), tokens
