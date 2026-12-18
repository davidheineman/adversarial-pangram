"""Render an Alpaca pilot's score curves and a 15-second replay from its JSONL logs."""

import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..editlens import MODEL, REVISION, clean_paragraph
from .report import load_runs, plot

BG, INK, MUTED = "#101821", "#edf4fa", "#a0b2c4"
MINT, CORAL, PANEL, LINE = "#79edbd", "#ffa28d", "#182531", "#314353"


def cuts_preview(scored, output, start, end):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MaxNLocator
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    def tokens(words):
        return tokenizer(clean_paragraph(" ".join(words)), add_special_tokens=False)["input_ids"]

    def wrap_words(renderer, width, words, face):
        lines, x = [[]], .10
        space = renderer.get_text_width_height_descent(" ", face, False)[0] / width
        for i, word in enumerate(words):
            advance = renderer.get_text_width_height_descent(word, face, False)[0] / width
            if x > .10 and x + advance > .90:
                lines.append([])
                x = .10
            lines[-1].append((i, word, x))
            x += advance + space
        return lines

    parent = next(entry for entry in reversed(scored[:start]) if entry["accepted"])
    documents = [entry["text"].split() for entry in [parent, *scored[start:end + 1]]]
    tokenized = {tuple(words): tokens(words) for words in documents}
    limit = max(map(len, tokenized.values()))
    layouts = None
    frames = []
    for number, child in enumerate(scored[start:end + 1], start):
        original, revised = (entry["text"].split() for entry in (parent, child))
        cut = child["prefix_words"]
        if not 0 < cut < len(original) or original[:cut] != revised[:cut]:
            raise ValueError(f"Invalid cut in rewrite {number}")
        old_ids, new_ids = tokenized[tuple(original)], tokenized[tuple(revised)]
        prefix_ids = tokens(original[:cut])
        cut_token = len(prefix_ids)
        if old_ids[:cut_token] != prefix_ids or new_ids[:cut_token] != prefix_ids:
            raise ValueError(f"Cut in rewrite {number} does not align with RoBERTa tokens")
        before, after = (entry["result"]["score"] for entry in (parent, child))
        verdict_color = "#167340" if child["accepted"] else "#b22222"
        phases = ((0, 2, 1), (1, 2, 1), (2, 2, .33), (2, 2, .67), (2, 2, 1), (3, 5, 1))
        for phase, count, revealed in phases:
            fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=150)
            fig.subplots_adjust(left=.10, right=.90, bottom=.77, top=.91)
            blue, orange = "tab:blue", "tab:orange"
            if phase == 0:
                ax.barh(0, len(old_ids), height=.29, color=blue)
            else:
                ax.barh(0, cut_token, height=.29, color=blue)
                suffix_length = len(old_ids if phase == 1 else new_ids) - cut_token
                ax.barh(0, round(suffix_length * revealed), left=cut_token, height=.29,
                        color={1: ".88", 2: orange, 3: verdict_color}[phase])
                ax.vlines(cut_token, -.5, .28, color=".3", linestyles="--", linewidth=1)
                ax.text(cut_token, .34, str(cut_token), ha="center", va="bottom", fontsize=11)
            ax.set(xlim=(0, limit * 1.03), ylim=(-.5, .6), yticks=[], xlabel="OpenPangram token position")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.spines[["left", "right", "top"]].set_visible(False)
            suffix_color = {0: "black", 1: ".6", 2: "black", 3: verdict_color}[phase]
            if layouts is None:
                renderer = fig.canvas.get_renderer()
                for size in (12, 11, 10, 9, 8):
                    face = FontProperties(size=size)
                    leading = size / 72 / 7.2 * 1.33
                    layouts = {tuple(words): wrap_words(renderer, fig.bbox.width, words, face)
                               for words in documents}
                    if leading * max(map(len, layouts.values())) <= .56:
                        break
                else:
                    raise ValueError("Full paragraphs do not fit the replay layout")
            words = revised if phase >= 2 else original
            visible = cut + round((len(words) - cut) * revealed)
            for line_no, line in enumerate(layouts[tuple(words)]):
                for i, word, x in line:
                    if i < visible:
                        fig.text(x, .67 - leading * line_no, word, va="top", parse_math=False,
                                 fontproperties=face, color="black" if i < cut else suffix_color)
            score_text = f"Current OpenPangram score: {before:.2f}"
            if phase == 3:
                score_text += f"  →  {after:.2f}"
                score_width = fig.canvas.get_renderer().get_text_width_height_descent(
                    score_text, FontProperties(size=11), False,
                )[0] / fig.bbox.width
                verdict = "accepted" if child["accepted"] else "rejected"
                fig.text(.115 + score_width, .061, f"({verdict})", fontsize=11, color=verdict_color)
            fig.text(.10, .061, score_text, fontsize=11)
            fig.canvas.draw()
            image = Image.frombytes("RGBA", (1080, 1080), fig.canvas.buffer_rgba()).convert("RGB")
            frames.append((image, count))
            plt.close(fig)
        if child["accepted"]:
            parent = child
    frames[-1][0].save(output.with_suffix(".png"))
    buffers = ((image.tobytes(), count) for image, count in frames)
    encode(output, (buffer for buffer, count in buffers for _ in range(count)))


def encode(output, frames):
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1080x1080", "-r", "30", "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the replay")


def choose_replay(runs):
    candidates = []
    for prompt, scored in runs:
        parent = scored[0]
        for child in scored[1:]:
            delta = parent["result"]["score"] - child["result"]["score"]
            candidates.append((delta, prompt, parent, child))
            if child["accepted"]:
                parent = child
    return max(candidates, key=lambda item: item[0])[1:]


def font(size, bold=False):
    # DejaVu ships with Matplotlib, so renders do not depend on system font names.
    import matplotlib
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def wrap(draw, text, face, width):
    lines, line = [], ""
    for word in text.split():
        attempt = " ".join(part for part in (line, word) if part)
        if line and draw.textlength(attempt, font=face) > width:
            lines.append(line)
            line = word
        else:
            line = attempt
    if line:
        lines.append(line)
    return lines


def replay(runs, output, poster):
    prompt, parent, child = choose_replay(runs)
    cut = child["prefix_words"]
    old_words, new_words = parent["text"].split(), child["text"].split()
    if old_words[:cut] != new_words[:cut]:
        raise ValueError("Replay candidate does not preserve its parent's prefix")
    keep = ("… " if cut > 18 else "") + " ".join(old_words[max(0, cut - 18):cut])
    old, new = [" ".join(words[cut:cut + 21]) + (" …" if len(words) > cut + 21 else "")
                for words in (old_words, new_words)]
    before, after = (e["result"]["score"] for e in (parent, child))
    digits = 6 if abs(before - after) < .001 else 4
    fonts = {key: font(size, bold) for key, size, bold in (
        ("label", 22, True), ("small", 23, False), ("body", 34, False),
        ("title", 64, True), ("score", 53, True),
    )}

    def frame(t):
        image = Image.new("RGB", (1080, 1080), BG)
        draw = ImageDraw.Draw(image)

        def text(x, y, value, style="label", color=INK):
            draw.text((x, y), value, font=fonts[style], fill=color, anchor="lt")

        def block(x, y, value, color, reveal=1.0, strike=False):
            # Wrap the completed text first so partial lines do not jump while revealing.
            remaining = int(len(value) * max(0, min(1, reveal)))
            for i, line in enumerate(wrap(draw, value, fonts["body"], 826)):
                yy = y + i * 43
                text(x, yy, line[:max(0, remaining)], "body", color)
                if strike:
                    draw.line((x, yy + 15, x + draw.textlength(line, font=fonts["body"]), yy + 15),
                              fill=CORAL, width=3)
                remaining -= len(line) + 1

        phase = 0 if t < 4 else 1 if t < 7.5 else 2
        text(70, 55, "ALPACA PILOT   /   EDITLENS ROBERTA", color=MINT)
        titles = ["Generate", "Cut at a random word", "Regenerate the suffix"]
        text(70, 105, titles[phase], "title")
        text(70, 192, f"{prompt['label']}   /   train row {prompt['row']}   /   excerpt around the cut",
             "small", MUTED)
        for i, label in enumerate(("01  ORIGINAL", "02  RANDOM CUT", "03  REVISION")):
            x = 70 + i * 320
            draw.rectangle((x, 264, x + 298, 268), fill=MINT if phase >= i else LINE)
            text(x, 285, label, color=MINT if phase == i else MUTED)
        draw.rounded_rectangle((70, 340, 1010, 850), radius=24, fill=PANEL)
        text(116, 380, "ORIGINAL TEXT" if phase == 0 else "UNCHANGED PREFIX",
             color=MUTED if phase == 0 else MINT)
        block(116, 429, keep, INK, t / .65 if phase == 0 else 1.0)
        draw.line((116, 584, 964, 584), fill=MINT if phase else LINE, width=3)
        if phase == 0:
            block(116, 636, old, INK, (t - .56) / 1.1)
        elif phase == 1:
            text(116, 610, f"CUT AFTER WORD {cut}   /   OLD SUFFIX REMOVED", color=CORAL)
            block(116, 655, old, MUTED, strike=True)
        else:
            text(116, 610, "NEW SUFFIX", color=MINT)
            block(116, 655, new, INK, (t - 7.5) / 1.9)
        text(70, 890, "LOCAL EDITLENS SCORE   /   LOWER IS BETTER", color=MUTED)
        if t >= 10.2:
            text(70, 929, f"{before:.{digits}f}  →  {after:.{digits}f}", "score", MINT)
            text(735, 950, "REWRITE KEPT" if child["accepted"] else "REWRITE REJECTED",
                 color=MINT if child["accepted"] else CORAL)
        elif t >= 1.6:
            text(70, 929, f"{before:.{digits}f}", "score")
        draw.rectangle((70, 1031, 1010, 1035), fill=LINE)
        draw.rectangle((70, 1031, 70 + int(940 * t / 15), 1035), fill=MINT)
        return image

    frame(13).save(poster)
    encode(output, (frame(i / 30).tobytes() for i in range(15 * 30)))
    print(f"Replay: {prompt['label']}, scores {before:.4f} → {after:.4f}, cut after word {cut}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results/alpaca-50"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true", help="skip encoding a video")
    mode.add_argument("--cuts-preview", type=int, metavar="ROW", help="replay cuts at half a second each")
    parser.add_argument("--cuts-start", type=int, help="first rewrite to replay (default: last 15)")
    parser.add_argument("--cuts-end", type=int, default=0,
                        help="last rewrite to replay (zero selects the latest)")
    parser.add_argument("--video-output", type=Path, help="output MP4 path for a cut replay")
    args = parser.parse_args()
    runs = load_runs(args.directory)
    if args.cuts_preview is not None:
        for prompt, scored in runs:
            if prompt["row"] == args.cuts_preview:
                end = args.cuts_end or len(scored) - 1
                start = args.cuts_start if args.cuts_start is not None else max(1, end - 14)
                if not 1 <= start <= end < len(scored):
                    parser.error("The requested window must be within scored rewrites")
                output = args.video_output or args.directory / "random-cuts-preview.mp4"
                cuts_preview(scored, output, start, end)
                print(f"Rendered rewrites {start}–{end} for Alpaca row {prompt['row']}.")
                break
        else:
            parser.error("The selected row needs a baseline and at least one scored rewrite")
    elif not runs or (not args.plot_only and not any(len(scored) > 1 for _, scored in runs)):
        parser.error("No scored logs found (the video also requires a scored rewrite)")
    else:
        plot(runs, args.directory / "rewrite-scores.png")
        if not args.plot_only:
            replay(runs, args.directory / "rewrite-replay.mp4", args.directory / "rewrite-replay-poster.png")
