"""
Create the three OVM Research figures shown in the reference images.

Requirements:
    pip install matplotlib numpy

Run:
    python create_research_figures.py

All chart data, labels, colours, and output settings are in the EDITABLE DATA
section below. The script does not need the Excel workbook.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# EDITABLE DATA — CHANGE VALUES AND LABELS HERE
# =============================================================================

OUTPUT_DIR = Path("research_figures")
SAVE_FORMATS = ["png"]       # e.g. ["png", "pdf", "svg"]
PNG_DPI = 300

# Shared colours
BLUE = "#299CF2"
GREEN = "#20DDA5"
YELLOW = "#FFB82E"
ORANGE = "#FFB21F"
PINK = "#F34F6B"

# Figure 1: Baseline agents vs Obs-ReAct
FIGURE_1 = {
    "title": "Discovery@1 and Interaction@1 Across Agents",
    "agents": ["ReAct", "ReflAct", "Obs-ReAct"],
    "discovery": [100.0, 98.3, 100.0],
    "interaction": [1.7, 3.3, 53.3],
}

# Figure 2: Decision model comparison (all metrics at k=1)
FIGURE_2 = {
    "title": "Obs-ReAct Performance Across Decision Models",
    "metrics": ["Discovery@1", "Identify@1", "Interaction@1"],
    "models": ["pplx-decider-v1.3", "elephant-1", "jev1.13"],
    "colors": [BLUE, GREEN, YELLOW],
    "values": {
        "pplx-decider-v1.3": [100.0, 83.3, 53.3],
        "elephant-1":        [98.3, 43.3, 26.7],
        "jev1.13":           [100.0, 11.7, 5.0],
    },
}

# Figure 3: Obs-ReAct(pplx-decider-v1.3), metric@k for k=1,...,10.
#
# The k=1 and k=10 values are taken from your results table.
# Intermediate values below are approximate readings from your supplied
# reference figure. Replace them with exact metric@k values if available.
FIGURE_3 = {
    "title": "Obs-ReAct (pplx-decider-v1.3): Performance Across k",
    "k": list(range(1, 11)),
    "y_min": 50,                   # Reference figure starts its y-axis at 50%.
    "y_max": 100,
    "series": {
        "Discovery@k":  [100.0, 100.0, 100.0, 100.0, 100.0,
                         100.0, 100.0, 100.0, 100.0, 100.0],
        "Identify@k":   [83.3, 93.7, 97.2, 98.7, 99.5,
                         99.8, 100.0, 100.0, 100.0, 100.0],
        "Interaction@k": [53.3, 77.0, 87.7, 93.0, 95.8,
                          97.7, 98.8, 99.5, 100.0, 100.0],
        "Pass@k":       [98.3, 100.0, 100.0, 100.0, 100.0,
                         100.0, 100.0, 100.0, 100.0, 100.0],
    },
    "colors": {
        "Discovery@k": BLUE,
        "Identify@k": GREEN,
        "Interaction@k": ORANGE,
        "Pass@k": PINK,
    },
}


# =============================================================================
# GENERAL PLOT SETTINGS
# =============================================================================

FIG_SIZE = (10, 6)
FONT_FAMILY = "DejaVu Sans"
TITLE_SIZE = 19
LABEL_SIZE = 12
TICK_SIZE = 11
VALUE_SIZE = 11


def set_style():
    """Set a consistent, clean style for all figures."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": TICK_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.titleweight": "bold",
        "axes.labelsize": LABEL_SIZE,
        "axes.labelweight": "bold",
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LABEL_SIZE,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig, filename):
    """Save a figure in each format listed in SAVE_FORMATS."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for extension in SAVE_FORMATS:
        path = OUTPUT_DIR / f"{filename}.{extension}"
        options = {"dpi": PNG_DPI} if extension.lower() == "png" else {}
        fig.savefig(path, **options)
        print(f"Saved: {path}")

    plt.show()
    plt.close(fig)


def add_bar_labels(ax, bars, decimals=1):
    """Write the value above each bar."""
    for bar in bars:
        value = bar.get_height()
        label = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=VALUE_SIZE,
            fontweight="bold",
        )


def format_percent_axis(ax, minimum=0, maximum=100):
    ax.set_ylim(minimum, maximum + (3 if maximum == 100 else 1))
    ax.set_ylabel("Score (%)")
    ax.set_yticks(np.linspace(minimum, maximum, 6))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)


# =============================================================================
# FIGURE 1 — DISCOVERY@1 AND INTERACTION@1 ACROSS AGENTS
# =============================================================================

def make_figure_1():
    data = FIGURE_1
    x = np.arange(len(data["agents"]))
    width = 0.34

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    discovery_bars = ax.bar(
        x - width / 2,
        data["discovery"],
        width,
        label="Discovery@1",
        color=BLUE,
    )
    interaction_bars = ax.bar(
        x + width / 2,
        data["interaction"],
        width,
        label="Interaction@1",
        color=GREEN,
    )

    add_bar_labels(ax, discovery_bars)
    add_bar_labels(ax, interaction_bars)

    ax.set_title(data["title"], pad=18)
    ax.set_xticks(x)
    ax.set_xticklabels(data["agents"])
    format_percent_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=2, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    fig.tight_layout()
    save_figure(fig, "figure_1_baseline_comparison")


# =============================================================================
# FIGURE 2 — Obs-ReAct PERFORMANCE ACROSS DECISION MODELS
# =============================================================================

def make_figure_2():
    data = FIGURE_2
    x = np.arange(len(data["metrics"]))
    width = 0.24

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    for i, model in enumerate(data["models"]):
        offset = (i - (len(data["models"]) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            data["values"][model],
            width,
            label=model,
            color=data["colors"][i],
        )
        add_bar_labels(ax, bars)

    ax.set_title(data["title"], pad=18)
    ax.set_xticks(x)
    ax.set_xticklabels(data["metrics"])
    format_percent_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=3, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    fig.tight_layout()
    save_figure(fig, "figure_2_decision_model_comparison")


# =============================================================================
# FIGURE 3 — PERFORMANCE ACROSS k
# =============================================================================

def make_figure_3():
    data = FIGURE_3
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    for metric, values in data["series"].items():
        ax.plot(
            data["k"],
            values,
            label=metric,
            color=data["colors"][metric],
            marker="o",
            markersize=9,
            linewidth=3,
        )

    ax.set_title(data["title"], pad=18)
    ax.set_xlabel("k")
    ax.set_xlim(1, 10)
    ax.set_xticks(data["k"])
    format_percent_axis(ax, data["y_min"], data["y_max"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=4, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    fig.tight_layout()
    save_figure(fig, "figure_3_performance_across_k")


# =============================================================================
# RUN ALL FIGURES
# =============================================================================

if __name__ == "__main__":
    set_style()

    make_figure_1()
    make_figure_2()
    make_figure_3()

    print(f"\nAll figures saved in: {OUTPUT_DIR.resolve()}")
