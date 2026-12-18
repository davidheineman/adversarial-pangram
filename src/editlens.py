"""Local EditLens scoring for single-paragraph candidates."""

MODEL = "pangram/editlens_roberta-large"
REVISION = "f93e1ace74528cfb48f337ab2fe946fb71a728cb"
MAX_TOKENS = 512


def clean_paragraph(text):
    import emoji

    text = emoji.demojize(text)
    if "</think>" in text:
        text = text.split("</think>")[1]
    return " ".join(text.lower().split())


def summarize(probabilities):
    # Upstream inference: bucket 0 is human, the last bucket is AI.
    last = len(probabilities) - 1
    return {
        "bucket": max(range(last + 1), key=probabilities.__getitem__),
        "score": sum(i * prob for i, prob in enumerate(probabilities)) / last,
        "probabilities": probabilities,
    }


class EditLens:
    def __init__(self, device="auto"):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the local model dependencies with uv sync") from exc
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                arches = torch.cuda.get_arch_list()
                if any(f"sm_{major}{m}" in arches for m in range(minor + 1)):
                    device = "cuda"
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable; use --device cpu")
        self.device = device
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION, use_safetensors=True,
        ).eval().to(device)

    def __call__(self, text, *, truncate=False):
        # Match upstream cleaning for a single paragraph (no header paragraph).
        text = clean_paragraph(text)
        inputs = self.tokenizer(text, return_tensors="pt", verbose=False)
        tokens = inputs["input_ids"].shape[-1]
        if tokens > MAX_TOKENS:
            if not truncate:
                return {"tokens": tokens}
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
        with self.torch.inference_mode():
            logits = self.model(**inputs.to(self.device)).logits[0]
            probabilities = logits.float().cpu().softmax(dim=-1).tolist()
        return {"tokens": tokens, "truncated": tokens > MAX_TOKENS, **summarize(probabilities)}

    def score_batch(self, texts, batch_size=8):
        scores = []
        for start in range(0, len(texts), batch_size):
            batch = [clean_paragraph(text) for text in texts[start:start + batch_size]]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True,
                                    truncation=True, max_length=MAX_TOKENS)
            with self.torch.inference_mode():
                logits = self.model(**inputs.to(self.device)).logits
            scores.extend(summarize(row) for row in logits.float().cpu().softmax(dim=-1).tolist())
        return scores
