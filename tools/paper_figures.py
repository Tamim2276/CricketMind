"""More figures and one table for the paper: the dataset, the tuning runs,
the ensemble, the errors and the confidence of the final system.

Reads saved clips, training histories, reports and probabilities only.
Nothing here trains or scores a model.

    python -m tools.paper_figures
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.evaluate import per_class
from tools.paper_results import (FAMILIES, FIG_DIR, INK, MUTED, TAB_DIR,
                                 TEXT_WIDTH_IN, _runs_by_id, _top1,
                                 draw_matrix, gradcam_figure, paper_style,
                                 stream_confusion)

PROCESSED = os.path.join("data", "processed", "box")
TEST_PROBS = os.path.join("experiments", "G01_final__grouped", "test_probs")

# Okabe-Ito, safe for colour-blind readers
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
GREY = "#8C8C8C"

# one training clip per class, picked by eye from a contact sheet
EXAMPLES = [
    ("Cover Drive", "Cover Drive/vid228_35.avi"),
    ("Defensive", "Defensive/vid213_4.avi"),
    ("Down The Wicket", "Down The Wicket/vid431_6.avi"),
    ("Flick", "Flick/vid226_21.avi"),
    ("Hook", "Hook/vid122_3.avi"),
    ("Late Cut", "Late Cut/vid244_20.avi"),
    ("Lofted Legside", "Lofted Legside/vid320_19.avi"),
    ("Lofted Offside", "Lofted Offside/vid211_14.avi"),
    ("Pull", "Pull/vid335_32.avi"),
    ("Reverse Sweep", "Reverse Sweep/vid384_36.avi"),
    ("Scoop", "Scoop/vid358_32.avi"),
    ("Square Cut", "Square Cut/vid303_4.avi"),
    ("Straight Drive", "Straight Drive/vid19_4.avi"),
    ("Sweep", "Sweep/vid2_31.avi"),
    ("Upper Cut", "Upper Cut/vid366_13.avi"),
]

MEMBERS = {
    "C06": ["C06_mvitv2_s__grouped", "C06_mvitv2_s__grouped__seed1",
            "C06_mvitv2_s__grouped__seed2"],
    "F02": ["F02_multiscale_tf__grouped", "F02_multiscale_tf__grouped__seed1",
            "F02_multiscale_tf__grouped__seed2"],
}


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, colors=INK)


def _history(run):
    with open(os.path.join("experiments", run, "history.json"),
              encoding="utf-8") as fh:
        return json.load(fh)


def _series(history, key, scale=1.0):
    epochs = []
    values = []
    for row in history:
        epochs.append(row["epoch"])
        values.append(row[key] * scale)
    return epochs, values


# ---------------------------------------------------------------- dataset

def dataset_classes_figure(path):
    """Three frames (3, 8 and 13 of 15) of one training clip per class."""
    paper_style()
    cols = 3
    rows = 5
    frames = [2, 7, 12]
    gap = 0.1
    title_h = 0.17
    row_gap = 0.04
    panel_w = (TEXT_WIDTH_IN - gap * (cols - 1)) / cols
    tile = panel_w / len(frames)
    height = rows * (tile + title_h) + (rows - 1) * row_gap
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, height))
    for k in range(len(EXAMPLES)):
        name, clip = EXAMPLES[k]
        data = np.load(os.path.join(PROCESSED, clip[:-4] + ".npy"))
        r = k // cols
        c = k % cols
        top = height - r * (tile + title_h + row_gap) - title_h
        for f in range(len(frames)):
            left = c * (panel_w + gap) + f * tile
            ax = fig.add_axes([left / TEXT_WIDTH_IN, (top - tile) / height,
                               (tile - 0.02) / TEXT_WIDTH_IN,
                               (tile - 0.02) / height])
            # 160 px is plenty at this size and keeps the file small
            small = Image.fromarray(data[frames[f]]).resize((160, 160))
            ax.imshow(np.asarray(small))
            ax.set_axis_off()
        fig.text((c * (panel_w + gap)) / TEXT_WIDTH_IN, (top + 0.03) / height,
                 name, fontsize=7.5, color=INK, ha="left", va="bottom",
                 fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def _split_counts():
    """Clips per class and subset of the match-level split that survived
    preprocessing."""
    counts = {}
    for part in ("train", "val", "test"):
        path = os.path.join("data", "splits_grouped", part + ".csv")
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                clip = os.path.join(PROCESSED, row["clip"][:-4] + ".npy")
                if not os.path.exists(clip):
                    continue
                if row["class"] not in counts:
                    counts[row["class"]] = {"train": 0, "val": 0, "test": 0}
                counts[row["class"]][part] += 1
    return counts


def dataset_stats_figure(path):
    """(a) clips per class and subset, (b) how long the raw clips are."""
    counts = _split_counts()
    classes = list(counts)
    totals = {}
    for c in classes:
        totals[c] = counts[c]["train"] + counts[c]["val"] + counts[c]["test"]
    classes.sort(key=lambda c: totals[c])

    lengths = {}
    with open(os.path.join("data", "processed", "manifest.jsonl"),
              encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if "raw" in row:
                lengths[row["raw"]] = lengths.get(row["raw"], 0) + 1

    paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.75),
                             gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    left = np.zeros(len(classes))
    parts = [("train", "Training", BLUE), ("val", "Validation", ORANGE),
             ("test", "Test", GREY)]
    for key, label, colour in parts:
        values = []
        for c in classes:
            values.append(counts[c][key])
        ax.barh(range(len(classes)), values, left=left, color=colour,
                height=0.72, label=label, edgecolor="white", linewidth=0.4)
        left = left + np.array(values)
    for i in range(len(classes)):
        ax.text(left[i] + 12, i, f"{int(left[i]):,}", va="center",
                fontsize=6.5, color=INK)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Clips after preprocessing")
    ax.set_xlim(0, 1290)
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    ax.set_title("(a) Clips per class", loc="left", color=INK, pad=3)
    _clean(ax)

    ax = axes[1]
    keys = sorted(lengths)
    values = []
    for k in keys:
        values.append(lengths[k])
    ax.bar(keys, values, color=BLUE, width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Frames per raw clip")
    ax.set_ylabel("Clips (log scale)")
    ax.set_title("(b) Clip length", loc="left", color=INK, pad=3)
    for k in (24, 28, 49):
        if k in lengths:
            ax.text(k, lengths[k] * 1.25, f"{lengths[k]:,}", ha="center",
                    fontsize=6.5, color=INK)
    ax.set_ylim(0.8, 30000)
    _clean(ax)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- training

def _tuning_runs(first, last):
    """(id, label, run name) for the tuning runs first..last, in order."""
    labels = {}
    for family, members in FAMILIES:
        for exp_id, label in members:
            labels[exp_id] = label
    out = []
    for n in range(first, last + 1):
        exp_id = f"T{n:02d}"
        found = glob.glob(os.path.join("experiments", exp_id + "_*__grouped"))
        if not found:
            continue
        out.append((exp_id, labels.get(exp_id, exp_id),
                    os.path.basename(found[0])))
    return out


def tuning_figure(path, base_run, first, last, colour, base_name):
    """Validation accuracy per epoch of every single change, each against
    the untuned run. Accuracy, not loss: label smoothing and class weights
    change what the loss measures, so losses of different runs do not
    compare."""
    runs = _tuning_runs(first, last)
    base_epochs, base_acc = _series(_history(base_run), "val_top1", 100)
    base_best = max(base_acc)

    paper_style()
    cols = 3
    rows = (len(runs) + 1 + cols - 1) // cols
    # flat panels, so the figure can share its page with text
    fig, axes = plt.subplots(rows, cols, figsize=(TEXT_WIDTH_IN, 0.95 * rows + 0.3),
                             sharex=True, sharey=True)
    for k in range(rows * cols):
        ax = axes[k // cols][k % cols]
        if k >= len(runs):
            ax.set_axis_off()
            continue
        exp_id, label, run = runs[k]
        epochs, acc = _series(_history(run), "val_top1", 100)
        ax.plot(base_epochs, base_acc, color=GREY, linewidth=0.9)
        ax.plot(epochs, acc, color=colour, linewidth=1.1)
        ax.set_title(f"{exp_id}: {label}", fontsize=7, color=INK, loc="left",
                     pad=2)
        ax.text(0.97, 0.06, f"best {max(acc):.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.8, color=INK)
        ax.set_ylim(55, 90)
        ax.grid(axis="y", color="#e4e4e2", linewidth=0.4)
        ax.tick_params(labelsize=6.8)
        _clean(ax)
        if k % cols == 0:
            ax.set_ylabel("Val. accuracy (%)", fontsize=7)
        if k >= len(runs) - cols:
            ax.set_xlabel("Epoch", fontsize=7)

    # the legend sits in the first empty slot
    spare = axes[len(runs) // cols][len(runs) % cols]
    spare.plot([], [], color=colour, linewidth=1.1, label="with the change")
    spare.plot([], [], color=GREY, linewidth=0.9,
               label=f"{base_name}, best {base_best:.2f}")
    spare.legend(frameon=False, loc="center", fontsize=7)
    fig.tight_layout(w_pad=0.4, h_pad=0.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def seeds_figure(path):
    """Loss and validation accuracy of the three runs of each member."""
    colours = [BLUE, ORANGE, GREEN]
    seeds = ["seed 42", "seed 1", "seed 2"]
    names = [("C06", "MViTv2-S (C06)"), ("F02", "Multi-scale hybrid (F02)")]
    letters = ["a", "b", "c", "d"]
    paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.0))
    for r in range(2):
        key, title = names[r]
        loss_ax = axes[r][0]
        acc_ax = axes[r][1]
        for s in range(3):
            history = _history(MEMBERS[key][s])
            epochs, train_loss = _series(history, "train_loss")
            epochs, val_loss = _series(history, "val_loss")
            epochs, val_acc = _series(history, "val_top1", 100)
            loss_ax.plot(epochs, train_loss, color=colours[s], linewidth=0.9,
                         linestyle="--")
            loss_ax.plot(epochs, val_loss, color=colours[s], linewidth=1.1)
            acc_ax.plot(epochs, val_acc, color=colours[s], linewidth=1.1,
                        label=seeds[s])
            best = int(np.argmax(val_acc))
            acc_ax.plot(epochs[best], val_acc[best], marker="o", markersize=3.5,
                        color=colours[s])
        loss_ax.set_title(f"({letters[2 * r]}) {title}: loss", loc="left",
                          color=INK, pad=3)
        acc_ax.set_title(f"({letters[2 * r + 1]}) {title}: validation accuracy",
                         loc="left", color=INK, pad=3)
        loss_ax.set_ylabel("Cross-entropy loss")
        acc_ax.set_ylabel("Accuracy (%)")
        acc_ax.set_ylim(60, 90)
        for ax in (loss_ax, acc_ax):
            ax.grid(axis="y", color="#e4e4e2", linewidth=0.4)
            _clean(ax)
            if r == 1:
                ax.set_xlabel("Epoch")
    axes[0][0].plot([], [], color=INK, linewidth=1.1, label="validation")
    axes[0][0].plot([], [], color=INK, linewidth=0.9, linestyle="--",
                    label="training")
    axes[0][0].legend(frameon=False, fontsize=6.5, loc="upper center")
    axes[0][1].legend(frameon=False, fontsize=6.5, loc="lower right",
                      title="dot: kept epoch", title_fontsize=6.3)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- ensemble

def _load_views(run, split):
    if split == "test":
        data = np.load(os.path.join(TEST_PROBS, run + ".npz"))
    else:
        data = np.load(os.path.join("experiments", run, "val_tta.npz"))
    return data["probs_plain"], data["probs_flip"], data["labels"]


def _acc(probs, labels):
    return float((probs.argmax(axis=1) == labels).mean() * 100)


def ensemble_steps(split):
    """Accuracy of each step: single runs (mean over seeds), with flip, three
    seeds, three seeds with flip, for each member and for the vote."""
    plain = {}
    flip = {}
    labels = None
    for key in ("C06", "F02"):
        plain[key] = []
        flip[key] = []
        for run in MEMBERS[key]:
            a, b, labels = _load_views(run, split)
            plain[key].append(a)
            flip[key].append((a + b) / 2)

    out = {}
    for key in ("C06", "F02"):
        single = []
        single_flip = []
        for s in range(3):
            single.append(_acc(plain[key][s], labels))
            single_flip.append(_acc(flip[key][s], labels))
        out[key] = [float(np.mean(single)), float(np.mean(single_flip)),
                    _acc(sum(plain[key]) / 3, labels),
                    _acc(sum(flip[key]) / 3, labels)]

    # the vote of matching seeds, averaged over the three pairs
    pair = []
    pair_flip = []
    for s in range(3):
        pair.append(_acc(plain["C06"][s] + plain["F02"][s], labels))
        pair_flip.append(_acc(flip["C06"][s] + flip["F02"][s], labels))
    out["vote"] = [float(np.mean(pair)), float(np.mean(pair_flip)),
                   _acc(sum(plain["C06"]) / 3 + sum(plain["F02"]) / 3, labels),
                   _acc(sum(flip["C06"]) / 3 + sum(flip["F02"]) / 3, labels)]
    return out


def _final_probs(split="test"):
    """Each member as it votes, and the vote, with the labels."""
    members = {}
    labels = None
    for key in ("C06", "F02"):
        total = None
        for run in MEMBERS[key]:
            a, b, labels = _load_views(run, split)
            if total is None:
                total = (a + b) / 2
            else:
                total = total + (a + b) / 2
        members[key] = total / 3
    vote = (members["C06"] + members["F02"]) / 2
    return members, vote, labels


def ensemble_figure(path):
    """(a) what each step adds on test, (b) where the members agree."""
    steps = ensemble_steps("test")
    members, vote, labels = _final_probs("test")
    right_c = members["C06"].argmax(axis=1) == labels
    right_f = members["F02"].argmax(axis=1) == labels
    right_v = vote.argmax(axis=1) == labels

    groups = [("Both right", right_c & right_f),
              ("Only MViTv2-S", right_c & ~right_f),
              ("Only F02", ~right_c & right_f),
              ("Neither", ~right_c & ~right_f)]

    paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.6),
                             gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    settings = ["Single\nrun", "+ flip", "3 seeds", "3 seeds\n+ flip"]
    series = [("MViTv2-S", steps["C06"], BLUE), ("F02", steps["F02"], ORANGE),
              ("Vote", steps["vote"], GREEN)]
    width = 0.26
    for k in range(len(series)):
        name, values, colour = series[k]
        xs = np.arange(len(settings)) + (k - 1) * width
        ax.bar(xs, values, width=width, color=colour, label=name)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.15, f"{v:.1f}", ha="center", fontsize=5.8,
                    color=INK, rotation=90)
    ax.axhline(75.23, color=MUTED, linewidth=0.8, linestyle=":",
               label="CricShotNet")
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels(settings, fontsize=6.8)
    ax.set_ylim(74, 89.5)
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=6.5)
    ax.set_title("(a) What each step adds", loc="left", color=INK, pad=3)
    _clean(ax)

    ax = axes[1]
    names = []
    totals = []
    saved = []
    for name, mask in groups:
        names.append(name)
        totals.append(int(mask.sum()))
        saved.append(int((mask & right_v).sum()))
    ys = np.arange(len(names))[::-1]
    ax.barh(ys, totals, color="#d9d9d6", height=0.6, label="test clips")
    ax.barh(ys, saved, color=GREEN, height=0.6, label="vote right")
    for y, t, s in zip(ys, totals, saved):
        ax.text(t + 25, y, f"{s:,} of {t:,}", va="center", fontsize=6.6,
                color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 2150)
    ax.set_xlabel("Test clips")
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    ax.set_title("(b) Agreement of the two models", loc="left", color=INK, pad=3)
    _clean(ax)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return steps


# ---------------------------------------------------------------- errors

def _member_matrices(classes):
    with open(os.path.join("experiments", "B01_effnetv2s__grouped",
                           "report_test.json"), encoding="utf-8") as fh:
        baseline = np.array(json.load(fh)["confusion"])
    return {
        "CricShotNet (rebuilt)": baseline,
        "MViTv2-S (C06)": stream_confusion("C06_mvitv2_s", classes),
        "Multi-scale hybrid (F02)": stream_confusion("F02_multiscale_tf", classes),
    }


def per_class_f1_figure(report, path):
    classes = report["classes"]
    matrices = _member_matrices(classes)
    matrices["Ensemble"] = np.array(report["confusion"])
    f1 = {}
    for name in matrices:
        f1[name] = per_class(matrices[name])["f1"]
    order = list(range(len(classes)))
    order.sort(key=lambda i: f1["Ensemble"][i])

    paper_style()
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 4.1))
    series = [("CricShotNet (rebuilt)", GREY), ("MViTv2-S (C06)", BLUE),
              ("Multi-scale hybrid (F02)", ORANGE), ("Ensemble", GREEN)]
    height = 0.2
    for k in range(len(series)):
        name, colour = series[k]
        values = []
        for i in order:
            values.append(f1[name][i])
        ys = np.arange(len(order)) + (1.5 - k) * height
        ax.barh(ys, values, height=height, color=colour, label=name)
    labels = []
    for i in order:
        labels.append(classes[i])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Test F1 score")
    ax.grid(axis="x", color="#e4e4e2", linewidth=0.4)
    ax.legend(frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), fontsize=6.5)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def draw_difference(ax, diff, classes, label_size, count_size):
    """A signed count matrix, shaded by whether the change helps: blue for
    more correct clips on the diagonal or fewer errors off it, red for the
    opposite, white for no change."""
    n = len(classes)
    better = diff.astype(float) * -1
    for i in range(n):
        better[i, i] = diff[i, i]
    limit = float(np.abs(better).max())
    ax.imshow(better, cmap="RdBu", vmin=-limit, vmax=limit)
    for i in range(n):
        for j in range(n):
            if diff[i, j] == 0:
                continue
            colour = INK
            if abs(better[i, j]) > 0.6 * limit:
                colour = "white"
            ax.text(j, i, f"{diff[i, j]:+d}", ha="center", va="center",
                    fontsize=count_size, color=colour)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=55, ha="right", rotation_mode="anchor",
                       fontsize=label_size)
    ax.set_yticklabels([])
    ax.set_xlabel("Predicted shot", fontsize=label_size + 1, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)


def confusion_compare_figure(report, path):
    """(a-c) the baseline and the two members, (d) ensemble minus baseline."""
    classes = report["classes"]
    matrices = _member_matrices(classes)
    ensemble = np.array(report["confusion"])
    names = list(matrices)
    letters = ["a", "b", "c", "d"]
    paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 5.45))
    for k in range(3):
        name = names[k]
        matrix = matrices[name]
        ax = axes[k // 2][k % 2]
        draw_matrix(ax, matrix, classes, count_size=5, label_size=6,
                    show_x=(k >= 2), show_y=(k % 2 == 0))
        accuracy = np.trace(matrix) / matrix.sum() * 100
        ax.set_title(f"({letters[k]}) {name}, {accuracy:.2f}%", fontsize=7,
                     color=INK, loc="left", pad=3)
    diff = ensemble - matrices["CricShotNet (rebuilt)"]
    draw_difference(axes[1][1], diff, classes, label_size=6, count_size=5)
    axes[1][1].set_title("(d) Ensemble minus CricShotNet", fontsize=7,
                         color=INK, loc="left", pad=3)
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def confusion_ensemble_figure(report, path):
    """The ensemble's test confusion matrix, large."""
    paper_style()
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 4.95))
    draw_matrix(ax, np.array(report["confusion"]), report["classes"],
                count_size=7, label_size=7.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- screening

def screening_scatter_figure(path):
    """Validation against test accuracy of every match-level run."""
    runs = _runs_by_id()
    groups = [
        ("Frozen features", ("P", "A", "D", "V"), GREY, "o"),
        ("Pose, bat and motion", ("E", "W"), GREEN, "s"),
        ("Fine-tuned image models", ("B", "R", "F"), BLUE, "^"),
        ("Fine-tuned video models", ("C",), ORANGE, "D"),
        ("Tuning runs", ("T",), VERMILLION, "x"),
    ]
    paper_style()
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.8, 3.6))
    xs_all = []
    ys_all = []
    marked = {}
    for name, letters, colour, marker in groups:
        xs = []
        ys = []
        for (exp_id, split), run in runs.items():
            if split != "grouped" or exp_id[0] not in letters:
                continue
            val = _top1(run, "val")
            test = _top1(run, "test")
            if val is None or test is None:
                continue
            xs.append(val)
            ys.append(test)
            if exp_id in ("B01", "C06", "F02"):
                marked[exp_id] = (val, test)
        xs_all.extend(xs)
        ys_all.extend(ys)
        ax.scatter(xs, ys, s=14, color=colour, marker=marker, label=name,
                   linewidths=0.8)
    ax.scatter([87.38], [84.82], s=60, color="black", marker="*",
               label="Ensemble")
    offsets = {"B01": (-40, 10), "C06": (-36, 16), "F02": (-42, -22)}
    for exp_id, (val, test) in marked.items():
        ax.annotate(exp_id, (val, test), xytext=offsets[exp_id],
                    textcoords="offset points", fontsize=6.8, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED,
                                "linewidth": 0.6})
    ax.annotate("ensemble", (87.38, 84.82), xytext=(-6, -34),
                textcoords="offset points", fontsize=6.8, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6})
    ax.plot([20, 90], [20, 90], color=MUTED, linewidth=0.7, linestyle=":")
    ax.set_xlim(20, 90)
    ax.set_ylim(20, 90)
    ax.set_xlabel("Validation accuracy (%)")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    ax.grid(color="#efefed", linewidth=0.4)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    r = float(np.corrcoef(xs_all, ys_all)[0, 1])
    return len(xs_all), r


# ---------------------------------------------------------------- confidence

def _ece(probs, labels, bins=10):
    conf = probs.max(axis=1)
    right = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    rows = []
    for b in range(bins):
        inside = (conf > edges[b]) & (conf <= edges[b + 1])
        if inside.sum() == 0:
            rows.append((edges[b], edges[b + 1], 0, None, None))
            continue
        acc = right[inside].mean()
        mean_conf = conf[inside].mean()
        total += abs(acc - mean_conf) * inside.sum() / len(labels)
        rows.append((edges[b], edges[b + 1], int(inside.sum()), acc, mean_conf))
    return total, rows


def reliability_figure(path):
    members, vote, labels = _final_probs("test")
    ece, rows = _ece(vote, labels)
    conf = vote.max(axis=1)
    right = vote.argmax(axis=1) == labels

    paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5))
    ax = axes[0]
    for lo, hi, n, acc, mean_conf in rows:
        if n == 0:
            continue
        ax.bar((lo + hi) / 2, acc, width=hi - lo, color=BLUE, edgecolor="white",
               linewidth=0.6)
        ax.plot([(lo + hi) / 2], [mean_conf], marker="_", markersize=9,
                color=VERMILLION)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.7, linestyle=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence (top probability)")
    ax.set_ylabel("Accuracy")
    ax.text(0.04, 0.9, f"ECE = {ece * 100:.2f}%", fontsize=6.8, color=INK)
    ax.set_title("(a) Reliability", loc="left", color=INK, pad=3)
    _clean(ax)

    ax = axes[1]
    edges = np.linspace(0, 1, 21)
    ax.hist(conf[right], bins=edges, color=GREEN, alpha=0.45,
            edgecolor=GREEN, linewidth=1.0, histtype="stepfilled",
            label=f"correct ({int(right.sum()):,})")
    ax.hist(conf[~right], bins=edges, color=VERMILLION, alpha=0.45,
            edgecolor=VERMILLION, linewidth=1.0, histtype="stepfilled",
            label=f"wrong ({int((~right).sum()):,})")
    ax.set_yscale("log")
    ax.set_xlabel("Confidence (top probability)")
    ax.set_ylabel("Test clips (log scale)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("(b) Confidence of right and wrong answers", loc="left",
                 color=INK, pad=3)
    _clean(ax)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return ece


# ---------------------------------------------------------------- metrics

def summary_metrics(matrix):
    """Accuracy, balanced accuracy, macro and weighted F1, Cohen's kappa and
    the multi-class Matthews correlation, from a confusion matrix."""
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.sum()
    scores = per_class(matrix.astype(int))
    true_counts = matrix.sum(axis=1)
    pred_counts = matrix.sum(axis=0)
    correct = np.trace(matrix)

    expected = 0.0
    for k in range(len(true_counts)):
        expected += true_counts[k] * pred_counts[k]
    expected = expected / (n * n)
    kappa = (correct / n - expected) / (1 - expected)

    top = correct * n - float(np.dot(true_counts, pred_counts))
    bottom = np.sqrt((n * n - float(np.dot(pred_counts, pred_counts))) *
                     (n * n - float(np.dot(true_counts, true_counts))))
    mcc = top / bottom

    weighted = 0.0
    for k in range(len(true_counts)):
        weighted += scores["f1"][k] * true_counts[k]
    return {
        "top1": correct / n * 100,
        "balanced": float(np.mean(scores["recall"])) * 100,
        "macro_f1": float(np.mean(scores["f1"])),
        "weighted_f1": weighted / n,
        "kappa": kappa,
        "mcc": mcc,
    }


def metrics_table(report, path):
    classes = report["classes"]
    matrices = _member_matrices(classes)
    matrices["Ensemble"] = np.array(report["confusion"])
    members, vote, labels = _final_probs("test")
    eces = {"MViTv2-S (C06)": _ece(members["C06"], labels)[0],
            "Multi-scale hybrid (F02)": _ece(members["F02"], labels)[0],
            "Ensemble": _ece(vote, labels)[0]}

    lines = []
    lines.append("% Written by tools/paper_figures.py from the test reports and probabilities.")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Further test metrics on the match-level split. "
                 "The members are scored as they vote (three runs, clip and "
                 "mirror image). ECE is the expected calibration error over "
                 "ten confidence bins; it needs probabilities, which were not "
                 "kept for the CricShotNet test run.}")
    lines.append("\\label{tab:metrics}")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    lines.append("\\begin{tabular}{@{}lccccccc@{}}")
    lines.append("\\toprule")
    lines.append("Model & Top-1 & Balanced & Macro & Weighted & Cohen's & MCC & ECE \\\\")
    lines.append(" & (\\%) & acc.\\ (\\%) & F1 & F1 & $\\kappa$ & & (\\%) \\\\")
    lines.append("\\midrule")
    for name in matrices:
        m = summary_metrics(matrices[name])
        if name in eces:
            ece = f"{eces[name] * 100:.2f}"
        else:
            ece = "--"
        cells = f"{m['top1']:.2f} & {m['balanced']:.2f} & {m['macro_f1']:.3f} & " \
                f"{m['weighted_f1']:.3f} & {m['kappa']:.3f} & {m['mcc']:.3f} & {ece}"
        if name == "Ensemble":
            lines.append(f"\\textbf{{{name}}} & {cells} \\\\")
        else:
            lines.append(f"{name} & {cells} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main

def main():
    with open(os.path.join("experiments", "G01_final__grouped",
                           "report_test.json"), encoding="utf-8") as fh:
        report = json.load(fh)
    os.makedirs(FIG_DIR, exist_ok=True)

    dataset_classes_figure(os.path.join(FIG_DIR, "fig_dataset_classes.pdf"))
    dataset_stats_figure(os.path.join(FIG_DIR, "fig_dataset_stats.pdf"))
    tuning_figure(os.path.join(FIG_DIR, "fig_tuning_c06.pdf"),
                  "C06_mvitv2_s__grouped", 1, 13, BLUE, "MViTv2-S, untuned")
    tuning_figure(os.path.join(FIG_DIR, "fig_tuning_f02.pdf"),
                  "F02_multiscale_tf__grouped", 14, 27, ORANGE, "F02, untuned")
    seeds_figure(os.path.join(FIG_DIR, "fig_seeds.pdf"))
    steps = ensemble_figure(os.path.join(FIG_DIR, "fig_ensemble_steps.pdf"))
    per_class_f1_figure(report, os.path.join(FIG_DIR, "fig_per_class_f1.pdf"))
    confusion_compare_figure(report, os.path.join(FIG_DIR, "fig_confusion_compare.pdf"))
    confusion_ensemble_figure(report, os.path.join(FIG_DIR, "fig_confusion_ensemble.pdf"))
    count, r = screening_scatter_figure(os.path.join(FIG_DIR, "fig_screening_scatter.pdf"))
    ece = reliability_figure(os.path.join(FIG_DIR, "fig_reliability.pdf"))
    metrics_table(report, os.path.join(TAB_DIR, "tab_metrics.tex"))

    for name, folder, label_rows in [
        ("fig_gradcam_cover.pdf", os.path.join("F02_multiscale_tf__grouped", "01.png"),
         ["Input", "Cover Drive\n(true, predicted)"]),
        ("fig_gradcam_flick.pdf", os.path.join("C06_mvitv2_s__grouped", "01.png"),
         ["Input", "Flick\n(true, predicted)"]),
    ]:
        gradcam_figure(os.path.join("notes", "figures", "gradcam", folder),
                       os.path.join(FIG_DIR, name), label_rows)

    print("test steps (single, +flip, 3 seeds, 3 seeds+flip):")
    for key in steps:
        print(" ", key, ["%.2f" % v for v in steps[key]])
    print("val steps:")
    val_steps = ensemble_steps("val")
    for key in val_steps:
        print(" ", key, ["%.2f" % v for v in val_steps[key]])
    print(f"screening scatter: {count} runs, Pearson r = {r:.3f}")
    print(f"ensemble ECE = {ece * 100:.2f}%")


if __name__ == "__main__":
    main()
