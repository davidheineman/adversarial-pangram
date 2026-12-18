"""Refresh the score plot and a rolling replay while an experiment runs."""

import argparse
import fcntl
import json
import time
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from .. import anagram
from ..editlens import MODEL, REVISION, clean_paragraph
from .render_alpaca import font
from .report import plot, plot_extrapolation


def snapshot(path):
    # Ignore a record only if the writer has not finished its line yet.
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n") and line.strip()]


def curve_snapshot(cohort, usage):
    depth = min(len(scored) for _, scored in cohort)
    times = [entry["at"] for entry in usage]
    spend = [0, *accumulate((entry["prompt_tokens"] * .15 + entry["completion_tokens"] * .50)
                            / 1_000_000 for entry in usage)]
    costs = [spend[bisect_right(times, max(scored[i]["at"] for _, scored in cohort))]
             for i in range(depth)]
    return cohort, costs


def replay_gif(scored, output, tokenizer, detector_label="OpenPangram", clean=clean_paragraph):
    start = max(1, len(scored) - 12)
    parent = next(entry for entry in reversed(scored[:start]) if entry["accepted"])
    documents = [parent, *scored[start:]]
    positions = {}

    def tokens(text):
        if text not in positions:
            positions[text] = len(tokenizer.encode(clean(text), add_special_tokens=False))
        return positions[text]

    scale = max(tokens(entry["text"]) for entry in documents)
    frames, durations = [], []

    def draw_frame(entry, cut, visible, before, verdict=None):
        canvas = Image.new("RGB", (600, 600), "white")
        draw = ImageDraw.Draw(canvas)
        body, small = font(15), font(15)
        words = entry["text"].split()
        cut_at = tokens(" ".join(words[:cut])) if cut else 0
        end = min(visible, len(words))
        end_at = tokens(" ".join(words[:end]))
        color = "#167340" if verdict else "#b22222"
        x0, x1 = 46, 554
        width = x1 - x0
        draw.rectangle((x0, 36, x0 + width * cut_at / scale, 49), fill="#4477aa")
        draw.rectangle((x0 + width * cut_at / scale, 36, x0 + width * end_at / scale, 49),
                       fill=color if verdict is not None else "#4477aa")
        draw.line((x0, 68, x1, 68), fill="black")
        for i in range(5):
            x = x0 + width * i / 4
            draw.line((x, 68, x, 73), fill="black")
            draw.text((x, 79), str(round(scale * i / 4)), fill="black", font=small, anchor="mt")
        draw.text((300, 105), f"{detector_label} token position", fill="black", font=small, anchor="mt")
        for size in range(15, 7, -1):
            body = font(size)
            x, y = x0, 146
            layout = []
            space = draw.textlength(" ", font=body)
            for word in words:
                advance = draw.textlength(word, font=body)
                if x != x0 and x + advance > x1:
                    x, y = x0, y + size + 4
                layout.append((x, y))
                x += advance + space
            if y < 535:
                break
        for index, (word, point) in enumerate(zip(words[:end], layout)):
            draw.text(point, word, fill=color if verdict is not None and index >= cut else "black", font=body)
        label = f"Current {detector_label} score: {before:.2f}"
        draw.text((x0, 558), label, fill="black", font=small)
        if verdict is not None:
            after = entry["result"]["score"]
            draw.text((x0 + draw.textlength(label, font=small) + 9, 558),
                      f"→ {after:.2f} ({'accepted' if verdict else 'rejected'})", fill=color, font=small)
        return canvas

    for child in scored[start:]:
        cut = child["prefix_words"]
        words = len(child["text"].split())
        before = parent["result"]["score"]
        frames.extend([
            draw_frame(parent, cut, cut, before),
            draw_frame(child, cut, (words + cut) // 2, before),
            draw_frame(child, cut, words, before),
            draw_frame(child, cut, words, before, child["accepted"]),
        ])
        durations.extend([90, 100, 100, 210])
        if child["accepted"]:
            parent = child
    frames.append(draw_frame(parent, 0, len(parent["text"].split()), parent["result"]["score"]))
    durations.append(2000)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def refresh(directory, tokenizer, previous, expected, *, extrapolation=False, active=None,
            rewrites=None, classifier="editlens"):
    raw = directory / "outputs"
    runs = []
    skipped = 0
    for path in raw.glob("row-*.jsonl"):
        entries = snapshot(path)
        scored = [entry for entry in entries if entry["event"] == "scored"]
        skipped += sum(entry["event"] == "skipped" for entry in entries)
        if scored:
            runs.append((entries[0]["prompt"], scored))

    depth = max((len(scored) for _, scored in runs), default=0)
    # The browser plot reaches the deepest rewrite while averaging a fixed cohort across x.
    plot_runs = [run for run in runs if len(run[1]) == depth] if active is not None else runs

    def publish_status():
        if active is None:
            return
        assessed = sum(len(scored) for _, scored in runs)
        target = expected * (rewrites + 1) if expected is not None and rewrites is not None else None
        status = {"active": active, "assessed": assessed, "target": target, "skipped": skipped,
                  "baselines": len(runs), "prompts": expected, "plot_prompts": len(plot_runs),
                  "plot_rewrites": max(0, depth - 1),
                  "complete": target is not None and assessed >= target}
        with TemporaryDirectory(dir=directory) as temporary:
            path = Path(temporary) / "status.json"
            path.write_text(json.dumps(status))
            path.replace(directory / path.name)

    if not runs or (active is None and expected is not None and len(runs) < expected):
        publish_status()
        return previous
    if extrapolation:
        depth = min(len(scored) for _, scored in runs)
        version = len(runs), depth
        if depth <= 100 or version == previous:
            return previous
    usage_path = raw / "usage.jsonl"
    usage = sorted(snapshot(usage_path), key=lambda entry: entry["at"]) if usage_path.exists() else []
    cohort, costs = curve_snapshot(plot_runs, usage)
    if extrapolation:
        output = directory / "rewrite-scores-extrapolation.png"
        with TemporaryDirectory(dir=directory) as temporary:
            image = Path(temporary) / output.name
            plot_extrapolation(cohort, image, costs)
            image.replace(output)
        return version
    chosen, scored = max(runs, key=lambda run: (len(run[1]), -run[0]["row"]))
    replay_version = chosen["row"], len(scored)
    is_anagram = classifier == "anagram"
    with TemporaryDirectory(dir=directory) as temporary:
        root = Path(temporary)
        plot(cohort, root / "rewrite-scores.png", show_proposals=False, model_label="Inkling 2 Mini",
             costs=costs, expected=expected,
             score_label=anagram.SCORE_LABEL if is_anagram else "OpenPangram RoBERTa score")
        if len(scored) > 1 and replay_version != previous:
            if is_anagram:
                replay_gif(scored, root / "rewrite-replay.gif", tokenizer, "Anagram", str.strip)
            else:
                replay_gif(scored, root / "rewrite-replay.gif", tokenizer)
        for path in root.iterdir():
            path.replace(directory / path.name)
    publish_status()
    return replay_version


def running(lock):
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prompts", type=int,
                        help="expected cohort size (without --html, wait for all baselines)")
    parser.add_argument("--interval", type=float, default=25)
    parser.add_argument("--classifier", choices=("editlens", "anagram"), default="editlens")
    parser.add_argument("--html", action="store_true", help="publish a browser viewer and progress")
    parser.add_argument("--rewrites", type=int, help="target rewrites per prompt for viewer progress")
    parser.add_argument("--extrapolation", action="store_true",
                        help="render only the live log-x forecast comparison")
    args = parser.parse_args()
    if args.extrapolation and (args.classifier == "anagram" or args.html):
        parser.error("extrapolation is only supported for the EditLens plot viewer")
    if args.html:
        copyfile(Path(__file__).with_name("viewer.html"), args.directory / "view.html")
    tokenizer = None
    if not args.extrapolation:
        from transformers import AutoTokenizer

        if args.classifier == "anagram":
            from huggingface_hub import snapshot_download

            path = snapshot_download(anagram.MODEL, revision=anagram.REVISION, allow_patterns=["tokenizer/*"])
            tokenizer = AutoTokenizer.from_pretrained(Path(path) / "tokenizer")
        else:
            tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    previous = None
    while True:
        active = running(args.directory / ".batch.lock")
        previous = refresh(args.directory, tokenizer, previous, expected=args.prompts,
                           extrapolation=args.extrapolation, active=active if args.html else None,
                           rewrites=args.rewrites, classifier=args.classifier)
        if not active:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
