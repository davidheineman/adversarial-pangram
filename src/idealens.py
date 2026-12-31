# IdeaLens 2 (ideadetector/IdeaLens-2, a LoRA on Inkling 2 Small) scored on Tinker with the authors' code.
# Setup: git clone https://github.com/miyyer/IdeaLens-2 .cache/idealens/IdeaLens-2, then import the adapter into
# your Tinker account (cd .cache/idealens && python IdeaLens-2/idealens.py import --model small), which writes
# the sampler path that .cache/idealens/idealens-small.tinker.json holds. Needs the tml-renderers package.
import importlib.util
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(os.environ.get("IDEALENS_CODE", ROOT / ".cache" / "idealens" / "IdeaLens-2"))
SAMPLER = Path(os.environ.get("IDEALENS_SAMPLER", ROOT / ".cache" / "idealens" / "idealens-small.tinker.json"))
MODEL = "ideadetector/IdeaLens-2"
REVISION = "d9ebc413643d03e2d728474d77953263f769303c"
SCORE_LABEL = "IdeaLens 2 prose score"


class IdeaLens:
    # Scoring is a network call, so the batch runner may call this from many threads at once.
    concurrent = True

    def __init__(self, device="auto"):
        # load the upstream idealens.py under another name (this module is also called idealens)
        spec = importlib.util.spec_from_file_location("_idealens_upstream", CODE / "idealens.py")
        il = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(il)
        self.il = il
        self.cfg = il.load_config("small")
        self.backend = il.Tinker(self.cfg, json.loads(SAMPLER.read_text())["sampler"])
        self.renderer = il.renderer(self.cfg)
        self.render_lock = threading.Lock()
        self.device = "tinker"

    def __call__(self, text, *, truncate=False):
        with self.render_lock:
            ids = self.il.prompt_ids(self.cfg, text, self.renderer)
        for attempt in range(6):
            try:
                scores = self.il.combine(*self.backend.letters(ids))
                break
            except Exception as exc:  # transient Tinker errors; give up after about a minute
                if attempt == 5:
                    raise
                print(f"IdeaLens retry {attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(2 ** attempt)
        # two scoring calls per text, each the prompt plus two letters
        return {"score": scores["prose"], "ideas": scores["ideas"], "tokens": len(ids)}
