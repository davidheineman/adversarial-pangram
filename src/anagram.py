import importlib.util
from pathlib import Path

MODEL = "cal-data-audit/anagram-detector"
REVISION = "a29ce244492a6065471a55cbf74bfb9c097f25c1"
SCORE_LABEL = "Anagram score"


def load_runtime():
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        MODEL, revision=REVISION,
        allow_patterns=["*.py", "config.json", "crf.json", "head.safetensors",
                        "backbone/*", "tokenizer/*"],
    ))
    spec = importlib.util.spec_from_file_location("_anagram_inference", path / "inference.py")
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime, path


class Anagram:
    def __init__(self, device="auto"):
        import torch

        if device == "auto":
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        runtime, path = load_runtime()
        self.detector = runtime.Detector(model=str(path), device=device)
        self.device = device

    def __call__(self, text, *, truncate=False):
        result = self.detector.detect(text)
        if result["status"] != "assessed":
            return {"reason": result["status"], "eligible_words": result["word_count"]}
        return {"score": result["weighted_ai_fraction"], "tokens": result["token_length"],
                "posterior_ai_share": result["posterior_ai_share"], "verdict": result["verdict"]}
