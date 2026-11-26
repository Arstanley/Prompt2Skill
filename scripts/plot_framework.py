"""Render the horizontal Prompt2Skill framework used by the paper experiments.

Run from any directory: python scripts/plot_framework.py
Outputs: figures/prompt2skill_framework.{pdf,svg,png}

PDF embeds TrueType fonts; SVG retains editable text. Only Matplotlib is needed.
All coordinates, wording, and colors are kept here for easy paper revisions.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Keep Matplotlib's cache outside the shared project's experiment directories.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "p2s-figure-mpl"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1600, 460
INK = "#203044"
MUTED = "#526276"
LINE = "#7A899A"
BORDER = "#CAD3DE"
BLUE = "#28649A"
BLUE_LIGHT = "#EFF6FC"
PURPLE = "#7653A2"
PURPLE_LIGHT = "#F5F0FA"
GREEN = "#207568"
GREEN_LIGHT = "#EDF7F3"
PANEL = "#F8FAFC"


class Diagram:
    def __init__(self):
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "prompt2skill-framework",
        })
        self.fig, self.ax = plt.subplots(figsize=(13, 13 * HEIGHT / WIDTH), dpi=160)
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.fig.patch.set_facecolor("white")
        self.ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.ax.axis("off")
        self.text_bounds = []

    def box(self, x, y, width, height, *, fill="white", edge=BORDER,
            radius=9, lw=0.9, zorder=2):
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill, edgecolor=edge, linewidth=lw, zorder=zorder,
        )
        self.ax.add_patch(patch)
        return patch

    def text(self, x, y, value, *, size=14.6, color=INK, weight="normal",
             align="center", max_width=None, background=None):
        artist = self.ax.text(
            x, y, value, ha=align, va="center", fontsize=size,
            color=color, fontweight=weight, linespacing=1.3, zorder=6,
            bbox=({"facecolor": background, "edgecolor": "none", "pad": 3}
                  if background else None),
        )
        if max_width is not None:
            self.text_bounds.append((artist, max_width))
        return artist

    def arrow(self, points, *, color=LINE, dashed=False, lw=1.15, head=10):
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        self.ax.add_patch(FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=head,
            linewidth=lw, edgecolor=color, facecolor=color,
            linestyle=(0, (4, 3)) if dashed else "-",
            capstyle="round", joinstyle="round", zorder=4,
        ))

    def stage(self, x, width, number, title, color):
        self.box(x, 18, 30, 30, fill=color, edge=color, radius=7, lw=0)
        self.text(x + 15, 33, number, size=12.4, color="white", weight="bold")
        self.text(x + 41, 33, title, size=16.7, weight="bold", align="left",
                  max_width=width - 41)
        self.box(x, 70, width, 332, fill=PANEL, edge=BORDER, radius=12, lw=0.8)

    def document(self, x, y, *, color=GREEN):
        # A folded page, drawn as vector paths instead of an external icon font.
        vertices = [(x, y), (x + 24, y), (x + 34, y + 10),
                    (x + 34, y + 44), (x, y + 44), (x, y)]
        self.ax.add_patch(PathPatch(
            MplPath(vertices, [MplPath.MOVETO] + [MplPath.LINETO] * 4 + [MplPath.CLOSEPOLY]),
            facecolor="white", edgecolor=color, lw=1.15, zorder=5,
        ))
        self.ax.plot([x + 24, x + 24, x + 34], [y, y + 10, y + 10],
                     color=color, lw=1.0, zorder=5)
        for dy, length in [(20, 20), (27, 20), (34, 13)]:
            self.ax.plot([x + 7, x + 7 + length], [y + dy, y + dy],
                         color=color, lw=0.9, zorder=5)

    def check_layout(self):
        """Catch clipped or oversized labels before exporting publication files."""
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        pixels_per_unit = self.ax.bbox.width / WIDTH
        for artist, available in self.text_bounds:
            used = artist.get_window_extent(renderer).width / pixels_per_unit
            if used > available:
                raise ValueError(f"Label too wide ({used:.1f} > {available}): {artist.get_text()}")
        for artist in self.ax.texts:
            bounds = artist.get_window_extent(renderer)
            if not self.fig.bbox.contains(bounds.x0, bounds.y0) or not self.fig.bbox.contains(bounds.x1, bounds.y1):
                raise ValueError(f"Label outside canvas: {artist.get_text()}")


def draw() -> Diagram:
    d = Diagram()
    d.stage(16, 218, "1", "Task setup", INK)
    d.stage(270, 245, "2", "Data agent", BLUE)
    d.stage(551, 741, "3", "Closed-loop skill refinement", PURPLE)
    d.stage(1328, 256, "4", "Export skill", GREEN)

    # 1. A natural-language request is converted to a task contract and seed.
    d.box(31, 94, 188, 112, fill="white")
    d.text(125, 117, "Task prompt", size=14.6, weight="bold", max_width=176)
    d.text(125, 151, "“I want …”", size=14.0, color=MUTED, max_width=174)
    d.text(125, 184, "(+ examples)", size=14.0, color=MUTED, max_width=173)
    d.arrow([(125, 209), (125, 231)])
    d.box(31, 236, 188, 142, fill="white")
    d.text(125, 259, "Task spec", size=15.2, weight="bold", max_width=174)
    d.text(125, 287, "Input / output", size=14.0, color=MUTED, max_width=173)
    d.text(125, 312, "Metric", size=14.0, color=MUTED, max_width=173)
    d.box(49, 337, 152, 29, fill="#EAF0F6", edge="#EAF0F6", radius=5, lw=0)
    d.text(125, 352, r"Seed $s_0$", size=15.0, max_width=140)

    # 2. Match real sources to the task, then reserve the different data uses.
    d.box(286, 94, 213, 92, fill=BLUE_LIGHT, edge="#B8CFDF")
    d.text(392.5, 115, "Acquire data", size=15.6, weight="bold", color=BLUE, max_width=195)
    d.text(392.5, 144, "Retrieve / adapt", size=14.0, max_width=195)
    d.text(392.5, 169, "Or generate", size=14.0, max_width=195)
    d.arrow([(392.5, 189), (392.5, 205)], color=BLUE, head=8)
    d.box(286, 210, 213, 91, fill="white", edge="#B8CFDF")
    d.text(392.5, 232, "Validate fit", size=15.6, weight="bold", color=BLUE, max_width=195)
    d.text(392.5, 262, "Format · labels", size=14.0, max_width=195)
    d.text(392.5, 286, "Deduplicate", size=14.0, max_width=195)
    d.arrow([(392.5, 304), (392.5, 320)], color=BLUE, head=8)
    d.box(286, 325, 213, 53, fill=BLUE_LIGHT, edge="#B8CFDF", radius=7)
    d.text(392.5, 342, "Data pool", size=14.6, weight="bold", color=BLUE, max_width=195)
    d.text(392.5, 365, "Split by use", size=14.0, color=MUTED, max_width=195)

    # High-level stage transitions, with detailed iteration inside stage 3.
    d.arrow([(237, 239), (266, 239)], color=INK)
    d.arrow([(518, 239), (547, 239)], color=INK)
    d.arrow([(1295, 239), (1324, 239)], color=INK)

    # 3. Distinct data access for reflection and fresh paired acceptance.
    d.box(568, 97, 205, 41, fill=BLUE_LIGHT, edge="#B8CFDF", radius=6)
    d.text(670.5, 118, "Reflection data", size=14.6, color=BLUE, max_width=190)
    d.arrow([(670.5, 141), (670.5, 165)], color=BLUE, head=9)
    d.box(1064, 97, 211, 41, fill=BLUE_LIGHT, edge="#B8CFDF", radius=6)
    d.text(1169.5, 118, "Fresh batch", size=14.6, color=BLUE, max_width=199)
    d.arrow([(1169.5, 141), (1169.5, 165)], color=BLUE, head=9)

    d.box(568, 170, 205, 137, fill="white", edge="#AFBDCC")
    d.text(670.5, 190, "TARGET SOLVER", size=12.4, color=MUTED, weight="bold", max_width=190)
    d.text(670.5, 221, "Execute", size=17.3, weight="bold", max_width=187)
    d.text(670.5, 253, r"Current skill $s_t$", size=14.8, max_width=187)
    d.text(670.5, 283, "Task feedback", size=14.0, color=MUTED, max_width=190)

    d.box(816, 170, 205, 137, fill=PURPLE_LIGHT, edge="#C5B2DB")
    d.text(918.5, 190, "REFLECTOR", size=12.4, color=PURPLE, weight="bold", max_width=190)
    d.text(918.5, 221, "Propose", size=17.3, color=PURPLE, weight="bold", max_width=190)
    d.text(918.5, 253, "Diagnose", size=14.3, max_width=190)
    d.text(918.5, 283, "Rewrite skill", size=14.3, max_width=190)

    d.box(1064, 170, 211, 137, fill=GREEN_LIGHT, edge="#A4CCBF")
    d.text(1169.5, 190, "TARGET SOLVER", size=12.4, color=GREEN, weight="bold", max_width=195)
    d.text(1169.5, 221, "Compare", size=17.3, color=GREEN, weight="bold", max_width=195)
    d.text(1169.5, 252, "Paired scores", size=14.0, max_width=198)
    d.text(1169.5, 282, r"$w > l,\quad z \geq \kappa$", size=17, color=GREEN, max_width=195)

    d.arrow([(777, 239), (812, 239)], color=PURPLE)
    d.arrow([(1025, 239), (1060, 239)], color=GREEN)
    d.arrow([(1169.5, 310), (1169.5, 350), (670.5, 350), (670.5, 310)],
            color=PURPLE, lw=1.2, head=10)
    d.text(920, 350, "Accept: update · Reject: retain", size=13.5,
           color=PURPLE, background=PANEL, max_width=446)
    d.text(920, 383, "Repeat with fresh data; solver weights stay fixed", size=13.2,
           color=MUTED, max_width=688)

    # 4. A frozen, terminal comparison can retain an initial skill.
    d.box(1344, 103, 224, 129, fill="white", edge="#A4CCBF")
    d.text(1456, 127, "Select once", size=16, weight="bold", color=GREEN, max_width=209)
    d.text(1456, 164, "Initial skills", size=14.0, max_width=208)
    d.text(1456, 191, "+ accepted edits", size=13.6, color=MUTED, max_width=208)
    d.text(1456, 215, "Frozen-set score", size=13.4, color=MUTED, max_width=208)
    d.arrow([(1456, 236), (1456, 262)], color=GREEN)
    d.box(1344, 267, 224, 93, fill=GREEN_LIGHT, edge="#A4CCBF")
    d.document(1364, 282)
    d.text(1479, 300, "SKILL.md", size=15.8, weight="bold", color=GREEN, max_width=148)
    d.text(1479, 333, r"Skill $s^{\star}$", size=14.8, max_width=154)
    d.text(1456, 384, "Deploy on solver", size=13.8, color=GREEN, max_width=238)

    # The dashed route enters the final-selection stage, bypassing refinement.
    d.arrow([(392.5, 404), (392.5, 437), (1456, 437), (1456, 405)],
            color=BLUE, dashed=True, lw=1.15, head=9)
    d.text(923, 437, "Frozen selection data · held out throughout refinement", size=13.4,
           color=BLUE, background="white", max_width=975)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--dpi", type=int, default=450, help="PNG resolution; PDF/SVG are vector")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    diagram = draw()
    diagram.check_layout()
    for extension in ("pdf", "svg", "png"):
        path = args.out_dir / f"prompt2skill_framework.{extension}"
        metadata = {"Creator": "Prompt2Skill: scripts/plot_framework.py"}
        if extension == "pdf":
            metadata.update({"Title": "Prompt2Skill framework", "CreationDate": None, "ModDate": None})
        elif extension == "svg":
            metadata.update({"Title": "Prompt2Skill framework", "Date": None,
                             "Description": "Task setup, data acquisition, paired skill refinement, and terminal skill selection."})
        diagram.fig.savefig(path, dpi=args.dpi, facecolor="white", metadata=metadata)
        print(path)
    plt.close(diagram.fig)


if __name__ == "__main__":
    main()
