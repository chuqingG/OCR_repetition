"""Redraw the paper's EPS figures. Pass the TextOCR JPEG folder for the two illustrated figures."""

import argparse
import hashlib
import math
import re
import warnings
from base64 import a85encode
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

from prepare import DATA, read_csv
from reproduce import reproduce

ARM = [
    ("eos575", "UL + 5.75", "#a1381d", "o", "-"),
    ("rp575", "UL + 5.75 + RP", "#166850", "s", "--"),
    ("cont", "Cont", "#154f80", "^", "-."),
]


def normalize_eps(path, title):
    header, end, drawing = path.read_bytes().partition(b"%%EndComments")
    assert end
    header = re.sub(
        rb"(?m)^%%Title:.*$", b"%%Title: " + title.encode("ascii"), header, count=1
    )
    if b"%%HiResBoundingBox:" not in header:
        box = re.search(rb"(?m)^%%BoundingBox: (.*)$", header)
        a, b, c, d = map(float, box[1].split())
        bounds = f"{math.floor(a)} {math.floor(b)} {math.ceil(c)} {math.ceil(d)}"
        precise = " ".join(f"{v:.6f}" for v in (a, b, c, d))
        new = f"%%BoundingBox: {bounds}\n%%HiResBoundingBox: {precise}"
        header = header.replace(box[0], new.encode("ascii"))
    path.write_bytes(header + end + drawing)


def latency(data, out):
    rows = read_csv(DATA / "latency.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.65, 2.95))
    fig.subplots_adjust(left=0.092, right=0.978, top=0.758, bottom=0.205, wspace=0.39)
    legend = []
    ticks = [0.2, 0.5, 1, 2, 5, 10, 20]
    for j, (key, title, color, m, style) in enumerate(ARM):
        delays = sorted(
            float(r["total_ms"]) / 1000
            for r in rows
            if r["round"] == "0" and r["setting"] == key
        )
        x = np.arange(1, len(delays) + 1) / len(delays) * 100
        a.step(
            x, delays, where="pre", color=color, lw=1.25, linestyle=style, zorder=6 - j
        )
        legend.append(
            Line2D(
                [0],
                [0],
                color=color,
                lw=1.1,
                marker=m,
                markersize=3.8,
                linestyle=style,
                label=title,
            )
        )
        for i, rank in enumerate(["197", "595", "839"]):
            t = data["loops"][int(rank)][key]
            v = t["median_ms"] / 1000
            y = 2 - i + 0.212 * (1 - j)
            b.errorbar(
                v,
                y,
                xerr=[[v - t["min_ms"] / 1000], [t["max_ms"] / 1000 - v]],
                color=color,
                lw=1.05,
                capsize=2.1,
                markersize=3.5,
                fmt=m,
                zorder=5,
            )
            b.annotate(
                f"{v:.2f}",
                (v, y),
                xytext=(5, 0),
                textcoords="offset points",
                color=color,
                ha="left",
                va="center",
                fontsize=7.6,
            )
    a.set(
        xlim=(0, 101.8),
        ylim=(0.105, 27),
        yscale="log",
        xlabel="Request percentile",
        ylabel="Image-to-text latency (s)",
    )
    a.set_yticks(ticks)
    a.set_yticklabels([f"{v:g}" for v in ticks])
    a.set_xticks([0, 25, 50, 75, 100])
    a.yaxis.set_minor_locator(NullLocator())
    a.grid(axis="y", color="#dce3e6", lw=0.5)
    a.axvline(95, color="#74818b", ls=":", lw=0.9, zorder=0)
    a.text(94, 13, "P95", ha="right", va="center", color="#536573", fontsize=7.4)
    b.set(
        xscale="log",
        xlim=(0.12, 50),
        ylim=(-0.46, 2.46),
        xlabel="Median image-to-text latency (s)",
    )
    b.set_yticks([2, 1, 0])
    b.set_yticklabels(["197", "595", "839"])
    b.set_ylabel("Image rank")
    b.set_xticks(ticks)
    b.set_xticklabels([f"{v:g}" for v in ticks])
    b.xaxis.set_minor_locator(NullLocator())
    b.grid(axis="x", color="#dce3e6", lw=0.5)
    for y in [0.5, 1.5]:
        b.axhline(y, color="#dce3e6", lw=0.55)
    for ax, title in ((a, "(a)  All 128 requests"), (b, "(b)  Three verified loops")):
        ax.set_title(title, fontsize=9.1, fontweight="bold", pad=7.5, loc="left")
        ax.tick_params(length=2.6, width=0.6, pad=3.1)
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.535, 1.01),
        ncol=3,
        frameon=False,
        columnspacing=1.65,
        fontsize=8.8,
    )
    fig.savefig(out / "Fig4.eps", dpi=600, facecolor="white")
    normalize_eps(out / "Fig4.eps", "Measured image-to-text latency")
    plt.close(fig)


def coverage(raw, out):
    navy, grey, red = "#124e78", "#637480", "#a03d1d"
    fig, ax = plt.subplots(figsize=(6.25, 2.92))
    fig.subplots_adjust(top=0.81, bottom=0.20, left=0.27, right=0.96)
    ax.axvline(0, color=grey, lw=0.8, ls="--")
    ticks = []
    for y, (key, text) in enumerate(
        [
            ("height20", "≥4, box ≥20 px"),
            ("w5", "≥5 characters"),
            ("w4", "≥4 characters"),
            ("w3", "≥3 characters"),
        ]
    ):
        r = raw["coverage"][key]
        ticks.append(text + "\n" + str(r["images"]) + " images")
        for j, (color, symbol) in enumerate(((navy, "o"), (red, "s"))):
            point = r[("full", "shared")[j]]
            mid = point["pp"]
            lo, hi = point["ci"]
            ax.errorbar(
                mid,
                y + 0.10 - j * 0.20,
                xerr=[[mid - lo], [hi - mid]],
                fmt=symbol,
                markersize=4.4,
                lw=1.2,
                capsize=2,
                color=color,
                zorder=5,
            )
            ax.text(
                2.85 if j else 8.55,
                y + 0.10 - j * 0.20,
                "{:+.2f}".format(mid),
                ha="right",
                va="center",
                color=color,
                fontsize=8,
            )
    ax.set_yticks(range(4))
    ax.set_yticklabels(ticks, fontsize=8)
    ax.set_xlim(-2.05, 14.02)
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_ylim(-0.52, 3.52)
    ax.set_xlabel("Change in image-mean word coverage (percentage points)")
    ax.tick_params(axis="y", length=0, pad=9)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", lw=0.5, color="#d9dfe4")
    ax.legend(
        handles=[
            Line2D([0], [0], color=navy, marker="o", markersize=4, label="Full output"),
            Line2D(
                [0],
                [0],
                color=red,
                marker="s",
                markersize=4,
                label="Equal token budgets",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.44, 1.02),
        frameon=False,
        ncol=2,
    )
    fig.savefig(out / "Fig2.eps", dpi=600, facecolor="white")
    normalize_eps(out / "Fig2.eps", "Word coverage differences")
    plt.close(fig)
    c = raw["calibration"]
    fig, axs = plt.subplots(1, 2, figsize=(6.25, 2.88))
    fig.subplots_adjust(left=0.106, right=0.975, top=0.79, bottom=0.21, wspace=0.45)
    x = list(c["grid"])
    for k, (ax, field, label) in enumerate(
        zip(
            axs,
            ["coverage_pct", "tokens"],
            ["Word coverage (%)", "Total generated tokens"],
        )
    ):
        y = [d[field] for d in c["grid"].values()]
        ax.axhline(c["cont"][field], color="black", linestyle="--", linewidth=0.85)
        ax.plot(x, y, color=navy, lw=1.25, marker="o", ms=2.8)
        for choice, m, col in (
            ("cost_offset", "s", "#135f49"),
            ("coverage_offset", "^", red),
        ):
            j = x.index(float(c[choice]))
            ax.plot(x[j], y[j], marker=m, mec="white", mew=0.6, ms=7, color=col)
        ax.set_ylabel(label)
        ax.set_xlabel("Offset subtracted from EOS")
        ax.grid(axis="y", color="#d9dfe4", lw=0.5)
        ax.set_xticks(range(7))
        ax.set_xlim(-0.1, 6.16)
        ax.set_ylim(*((55, 75) if k == 0 else (1700, 7100)))
        ax.tick_params(axis="both", labelsize=8)
        ax.text(-0.21, 1.02, ("a", "b")[k], transform=ax.transAxes, weight="bold")
    fig.legend(
        handles=[
            Line2D([0], [0], color=navy, marker="o", ms=3, label="Offset sweep"),
            Line2D([0], [0], color="black", ls="--", lw=0.9, label="Continuation"),
            Line2D(
                [0],
                [0],
                color="#135f49",
                ls="",
                marker="s",
                ms=5,
                label="Closest length",
            ),
            Line2D(
                [0], [0], color=red, ls="", marker="^", ms=5, label="Closest coverage"
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        ncol=4,
        fontsize=8,
        handlelength=1.35,
        columnspacing=1.25,
    )
    fig.savefig(out / "Fig3.eps", dpi=600, facecolor="white")
    normalize_eps(out / "Fig3.eps", "EOS offset calibration")
    plt.close(fig)


INK, RED, TEAL, FAINT = "#172d41", "#a43819", "#106352", "#d4dfdf"
W, H = 6.90, 5.10
STADIUM_SHA = "0c9e94d8cea8ed29c717ff117fafb8bd388b6b10e95cbaabddea0c3721eb331e"
JPEG_SHA = "c7a0a52f45fc2e26fc262a5ff8362aa855bdeaffddfd4279c2b45dea4e3fa6da"


def embed_photo(eps, source, x, y, height, digest, px, py):
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    content = eps.read_bytes()
    # Matplotlib has translated the CTM to its lower-left bounding box origin.
    marker = b"showpage"
    before, command, after = content.rpartition(marker)
    assert command and b"%%HiResBoundingBox:" in before
    bbox = before.split(b"%%HiResBoundingBox:")[1].splitlines()[0]
    ox, oy, end_x, end_y = [float(v) for v in bbox.split()]
    h = (end_y - oy) * height
    w = h * px / py
    start = f"""
gsave
{x * (end_x - ox):.5f} {y * (end_y - oy):.5f} translate
{w:.5f} {h:.5f} scale
/DeviceRGB setcolorspace
/Data currentfile /ASCII85Decode filter def
/Picture Data /DCTDecode filter def
<< /ImageType 1 /Width {px} /Height {py} /BitsPerComponent 8
   /Decode [0 1 0 1 0 1] /ImageMatrix [{px} 0 0 -{py} 0 {py}]
   /DataSource Picture >> image
"""
    block = a85encode(raw, wrapcol=76) + b"~>\nData flushfile\ngrestore\n"
    eps.write_bytes(before + start.encode("ascii") + block + command + after)


def paddle(result, source, stadium, dest):
    grid = result["grid"]
    assert [x["offset"] for x in grid["base"]] == list(np.arange(0, 6, 0.25))
    fig = plt.figure(figsize=(W, H))

    def upper(y):
        return (1 + 2 * y) / 3

    fig.text(
        0.075,
        upper(0.949),
        "(a)  Response to an EOS delay",
        fontsize=10.2,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.516,
        upper(0.949),
        "(b)  The same bottle label",
        fontsize=10.2,
        weight="bold",
        color=INK,
    )
    fig.add_artist(
        Line2D(
            [0.49, 0.49],
            [upper(0.042), upper(0.985)],
            transform=fig.transFigure,
            color=FAINT,
            lw=0.7,
        )
    )

    handles = []
    for idx, (y, label, key) in enumerate(
        [(0.544, "Mean coverage (%)", "coverage"), (0.174, "Images at limit", "caps")]
    ):
        ax = fig.add_axes([0.092, upper(y), 0.363, 0.290 * 2 / 3])
        values = []
        for arm, name, color, style, marker in [
            ("base", "No penalty", RED, "-", "o"),
            ("rp", "Penalty 1.10", TEAL, "--", "s"),
        ]:
            x = [r["offset"] for r in grid[arm]]
            v = [r[key] for r in grid[arm]]
            values.extend(v)
            (line,) = ax.plot(
                x,
                v,
                label=name,
                c=color,
                linestyle=style,
                linewidth=1.2,
                marker=marker,
                markersize=2.5,
                markeredgewidth=0.5,
                markerfacecolor="white",
                zorder=5,
            )
            if idx == 0:
                handles.append(line)
        ax.set_xlim(-0.07, 5.86)
        ax.set_ylabel(label, fontsize=9.4, labelpad=4)
        ax.set_xticks([0, 1, 2, 3, 4, 4.75, 5.75])
        ax.set_xticklabels(["0", "1", "2", "3", "4", "4.75", "5.75"])
        ax.tick_params(length=2.1, pad=2.25, labelsize=8.5)
        ax.grid(axis="y", color=FAINT, lw=0.55)
        for v in (4.75, 5.75):
            ax.axvline(v, ls=":", lw=0.75, c="#798d98", zorder=0)
        if idx == 0:
            ax.tick_params(labelbottom=False)
            ax.set_ylim(max(0, min(values) - 1.5), min(100, max(values) + 1.5))
            ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        else:
            ax.set_ylim(-2, 132)
            ax.set_yticks([0, 32, 64, 96, 128])
            ax.set_xlabel(
                "Offset subtracted from the EOS score", fontsize=9.3, labelpad=3.0
            )
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.066, upper(0.931)),
        frameon=False,
        fontsize=8.8,
        handlelength=2.1,
        columnspacing=1.2,
        handletextpad=0.5,
        borderpad=0,
    )
    x = 0.702

    def line(y, text, style="normal", color=INK, size=9.35):
        fig.text(x, upper(y), text, weight=style, fontsize=size, color=color, va="top")

    def sep(y):
        fig.add_artist(
            Line2D(
                [x, 0.997],
                [upper(y), upper(y)],
                transform=fig.transFigure,
                color=FAINT,
                lw=0.6,
            )
        )

    line(0.873, "No offset", "bold")
    line(0.813, "EOS at the first step", color="#536573")
    sep(0.741)
    line(0.710, "Offset 4.75", "bold", RED)
    line(0.646, "100%   /   DOUBLE LOVE")
    line(0.586, "TROUBLE   /   [100%] × 202")
    line(0.522, "Limit at 1,024 tokens", color=RED, size=8.9)
    sep(0.459)
    line(0.427, "Offset 4.75 + penalty", "bold", TEAL)
    line(0.365, "100%   /   DOUBLE LOVE")
    line(0.306, "TROUBLE", size=9.35)
    line(0.242, "EOS at 11 tokens", color=TEAL, size=8.9)
    sep(0.179)
    line(0.151, "Offset 5.75 + penalty", "bold", TEAL)
    line(0.090, "203 copies of 100%, limit", color=RED, size=9.05)

    def hline(left, y, right):
        fig.add_artist(
            Line2D(
                [left, right], [y, y], transform=fig.transFigure, color=FAINT, lw=0.65
            )
        )

    hline(0.016, 0.335, 0.997)
    fig.text(
        0.373,
        0.282,
        "(c)  Two forms of unsupported continuation",
        weight="bold",
        fontsize=10.2,
        color=INK,
    )
    for pos, label in [
        (0.373, "Recognizer"),
        (0.553, "Offset 5.75"),
        (0.770, "Offset 5.75 + RP"),
    ]:
        fig.text(pos, 0.217, label, weight="bold", fontsize=9.1, color=INK)
    hline(0.37, 0.194, 0.997)
    for y, model, a, b in [
        (0.143, "GLM-OCR (UL)", "506 lines of G", "EOS before the run"),
        (0.078, "PaddleOCR-VL", "16, 17, …, 270", "2, 3, …, 281"),
    ]:
        fig.text(0.373, y, model, fontsize=9.1, color=INK)
        fig.text(0.553, y, a, fontsize=9.35, color=RED)
        fig.text(0.770, y, b, fontsize=9.35, color=TEAL if "EOS" in b else RED)
    hline(0.37, 0.048, 0.997)
    fig.savefig(dest, format="eps", facecolor="white", dpi=300)
    plt.close(fig)
    normalize_eps(dest, "PaddleOCR-VL-1.5 stopping response")
    embed_photo(dest, source, 0.521, upper(0.045), 0.84 * 2 / 3, JPEG_SHA, 395, 1024)
    embed_photo(dest, stadium, 0.016, 0.017, 0.300, STADIUM_SHA, 1024, 683)


def examples(images, out):
    # Abbreviated verbatim excerpts from the public backbone, with complete-copy counts.
    fig = plt.figure(figsize=(7, 2.18))
    cases = [
        (
            "(a)  Excessive repetition of visible text",
            "1057acabfa704a35",
            "7f75566b028fc51c3bc01d79f69388fd8af00ca1ea5262a15e16b8046408a3db",
            "[Diet Coke\n 12 CANS]  × 102\nDiet Coke",
            "3 of 3",
        ),
        (
            "(b)  Repetition of an unsupported phrase",
            "494f750973f9863e",
            "ee330af74fd87d8330336550b6ae7e0e2dfa8bcbe3a819b5d133478ae620d8f5",
            "Think ahead-\nGet Smith-Corona,\n[…]\n[ANY BRAND HERITAGE.]  × 95\nANY BR",
            "34 of 42",
        ),
    ]
    for i, (title, uid, digest, excerpt, hits) in enumerate(cases):
        path = images / (uid + ".jpg")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong illustration")
        x = 0.01 + 0.51 * i
        width = [0.265, 0.142][i]
        fig.text(x, 0.922, title, size=10.8, color=INK, weight="bold")
        ax = fig.add_axes([x, 0.17, width, 0.68])
        ax.imshow(plt.imread(path))
        ax.axis("off")
        left = x + width + 0.016
        fig.text(
            left, 0.796, "Original GLM-OCR", color="#245678", weight="bold", size=9.2
        )
        fig.text(left, 0.718, excerpt, va="top", size=8.8, linespacing=1.2, color=INK)
        fig.text(left, 0.195, "1,024 tokens (limit)", size=9, weight="bold", color=RED)
        fig.text(x, 0.042, hits + " eligible words matched", weight="bold", size=9.4)
        fig.text(x + 0.46, 0.042, "TextOCR", ha="right", size=9, color="#475B68")
        for y in (0.88, 0.14):
            fig.add_artist(
                Line2D(
                    [x, x + 0.46],
                    [y, y],
                    transform=fig.transFigure,
                    color=FAINT,
                    lw=0.7,
                )
            )
    fig.savefig(out / "Fig1.eps", dpi=400, facecolor="white")
    normalize_eps(out / "Fig1.eps", "Repetition loops in GLM-OCR")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, help="Original TextOCR JPEGs")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    family = "Times New Roman"
    try:
        for weight in ("normal", "bold"):
            findfont(
                FontProperties(family=[family], weight=weight),
                fallback_to_default=False,
            )
    except ValueError:
        family = "DejaVu Serif"
        warnings.warn("Times New Roman is unavailable. Using DejaVu Serif for preview.")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 8.5,
            "ps.fonttype": 42,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    _, stats = reproduce()
    args.out.mkdir(parents=True, exist_ok=False)
    coverage(stats["textocr"], args.out)
    latency(stats["timing"], args.out)
    if args.images:
        examples(args.images, args.out)
        paddle(
            stats["paddle"],
            args.images / "fbac42c3a2ee2a21.jpg",
            args.images / "03486477f41d883f.jpg",
            args.out / "Fig5.eps",
        )
    print("Created", sorted(p.name for p in args.out.glob("*.eps")))


if __name__ == "__main__":
    main()
