"""The paper's results: the final system's confusion matrix and per-class
table, and one table of every experiment on both splits.

Reads the reports the runs and tools.final already wrote. Nothing here
scores a model.

    python -m tools.paper_results
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORT = os.path.join("experiments", "G01_final__grouped", "report_test.json")
FIG_DIR = os.path.join("paper", "cricshot", "figures", "results")
TAB_DIR = os.path.join("paper", "cricshot", "tables")

INK = "#2b2a28"
MUTED = "#6b6a66"

# the paper's text block is 31 pc wide; figures are drawn at that size so
# their lettering prints at the size set here
TEXT_WIDTH_IN = 31 * 12 / 72.27


def paper_style():
    """Springer artwork rules: one sans-serif face, small but even lettering,
    fonts embedded, white background."""
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def draw_matrix(ax, matrix, classes, count_size, label_size,
                show_x=True, show_y=True):
    n = len(classes)

    # colour is the share of each true class, so small classes read the same
    shares = np.zeros(matrix.shape)
    for i in range(n):
        total = matrix[i].sum()
        if total:
            shares[i] = matrix[i] / total

    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)

    for i in range(n):
        for j in range(n):
            count = matrix[i, j]
            if count == 0:
                continue
            if shares[i, j] > 0.5:
                colour = "white"
            else:
                colour = INK
            ax.text(j, i, str(count), ha="center", va="center",
                    fontsize=count_size, color=colour)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if show_x:
        ax.set_xticklabels(classes, rotation=55, ha="right",
                           rotation_mode="anchor", fontsize=label_size)
        ax.set_xlabel("Predicted shot", fontsize=label_size + 1, color=INK)
    else:
        ax.set_xticklabels([])
    if show_y:
        ax.set_yticklabels(classes, fontsize=label_size)
        ax.set_ylabel("True shot", fontsize=label_size + 1, color=INK)
    else:
        ax.set_yticklabels([])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    # thin white lines between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)


def confusion_figure(report, path):
    plt.rcParams["font.family"] = "serif"
    fig, ax = plt.subplots(figsize=(5.1, 4.9))
    draw_matrix(ax, np.array(report["confusion"]), report["classes"],
                count_size=5.5, label_size=6.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def stream_confusion(stream, classes):
    """A member's test matrix: its three seeds averaged on the clip and its
    mirror, as it votes in the final system."""
    folder = os.path.join("experiments", "G01_final__grouped", "test_probs")
    names = [stream + "__grouped", stream + "__grouped__seed1",
             stream + "__grouped__seed2"]
    total = None
    labels = None
    for name in names:
        data = np.load(os.path.join(folder, name + ".npz"))
        probs = (data["probs_plain"] + data["probs_flip"]) / 2
        if total is None:
            total = probs
        else:
            total = total + probs
        labels = data["labels"]
    preds = total.argmax(axis=1)
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for true, pred in zip(labels, preds):
        matrix[true, pred] += 1
    return matrix


def members_figure(report, path):
    classes = report["classes"]
    with open(os.path.join("experiments", "B01_effnetv2s__grouped",
                           "report_test.json"), encoding="utf-8") as fh:
        baseline = json.load(fh)

    panels = [
        ("CricShotNet (rebuilt)", np.array(baseline["confusion"])),
        ("MViTv2-S (C06)", stream_confusion("C06_mvitv2_s", classes)),
        ("Multi-scale hybrid (F02)", stream_confusion("F02_multiscale_tf", classes)),
        ("Ensemble", np.array(report["confusion"])),
    ]
    letters = ["a", "b", "c", "d"]

    paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 5.45))
    for k in range(4):
        title, matrix = panels[k]
        ax = axes[k // 2][k % 2]
        draw_matrix(ax, matrix, classes, count_size=5, label_size=6,
                    show_x=(k >= 2), show_y=(k % 2 == 0))
        accuracy = np.trace(matrix) / matrix.sum() * 100
        ax.set_title(f"({letters[k]}) {title}, {accuracy:.2f}%", fontsize=7,
                     color=INK, loc="left", pad=3)

    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def per_class_table(report, path):
    classes = report["classes"]
    scores = report["per_class"]

    # hardest class first
    order = list(range(len(classes)))
    order.sort(key=lambda i: scores["f1"][i])

    # one row of cells per class, then the macro average
    rows = []
    for i in order:
        rows.append(f"{classes[i]} & {scores['support'][i]} & "
                    f"{scores['precision'][i]:.3f} & {scores['recall'][i]:.3f} & "
                    f"{scores['f1'][i]:.3f}")
    rows.append(f"Macro average & {report['clips']} & "
                f"{report['macro_precision']:.3f} & {report['macro_recall']:.3f} & "
                f"{report['macro_f1']:.3f}")

    # two blocks side by side, so the table is half as tall
    half = (len(rows) + 1) // 2
    left = rows[:half]
    right = rows[half:]

    lines = []
    lines.append("% Written by tools/paper_results.py from G01_final__grouped's test report.")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{The final system on the match-level test set, per class, "
                 "from the hardest to the easiest. $n$ is the number of test clips; "
                 "P, R and F1 are precision, recall and F1.}")
    lines.append("\\label{tab:per_class}")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3.5pt}")
    lines.append("\\begin{tabular}{@{}lrccc@{\\hspace{12pt}}lrccc@{}}")
    lines.append("\\toprule")
    lines.append("Shot & $n$ & P & R & F1 & Shot & $n$ & P & R & F1 \\\\")
    lines.append("\\midrule")
    for k in range(half):
        if k < len(right):
            lines.append(left[k] + " & " + right[k] + " \\\\")
        else:
            lines.append(left[k] + " & & & & & \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


TRAIN_COLOUR = "#2f6db5"
VAL_COLOUR = "#e0812a"


def training_curves_figure(path):
    """Loss and accuracy per epoch for the baseline and the two members,
    seed-42 runs on the grouped split. Solid is train, dashed validation,
    dotted the kept epoch, so it still reads in grey."""
    runs = [
        ("CricShotNet (rebuilt)", "B01_effnetv2s__grouped"),
        ("MViTv2-S (C06)", "C06_mvitv2_s__grouped"),
        ("Multi-scale hybrid (F02)", "F02_multiscale_tf__grouped"),
    ]
    letters = ["a", "b", "c"]
    paper_style()
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.6), sharex="col")

    for k in range(3):
        title, run = runs[k]
        with open(os.path.join("experiments", run, "history.json"),
                  encoding="utf-8") as fh:
            history = json.load(fh)
        epochs = []
        train_loss = []
        val_loss = []
        train_acc = []
        val_acc = []
        for row in history:
            epochs.append(row["epoch"])
            train_loss.append(row["train_loss"])
            val_loss.append(row["val_loss"])
            train_acc.append(row["train_top1"] * 100)
            val_acc.append(row["val_top1"] * 100)

        best = epochs[int(np.argmax(val_acc))]

        top = axes[0][k]
        top.plot(epochs, train_loss, color=TRAIN_COLOUR, linewidth=1.2,
                 label="Training")
        top.plot(epochs, val_loss, color=VAL_COLOUR, linewidth=1.2,
                 linestyle="--", label="Validation")
        top.set_title(f"({letters[k]}) {title}", color=INK, loc="left", pad=3)

        bottom = axes[1][k]
        bottom.plot(epochs, train_acc, color=TRAIN_COLOUR, linewidth=1.2)
        bottom.plot(epochs, val_acc, color=VAL_COLOUR, linewidth=1.2,
                    linestyle="--")
        bottom.set_xlabel("Epoch", color=INK)
        bottom.set_ylim(30, 101)

        for ax in (top, bottom):
            ax.axvline(best, color=MUTED, linewidth=0.7, linestyle=":")
            ax.tick_params(length=2, colors=INK)
            ax.grid(axis="y", color="#e4e4e2", linewidth=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    axes[0][0].set_ylabel("Loss", color=INK)
    axes[1][0].set_ylabel("Accuracy (%)", color=INK)
    axes[0][0].legend(frameon=False, loc="upper right", handlelength=2.2)

    fig.tight_layout(w_pad=0.8, h_pad=0.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _tile_boxes(image, background):
    """Where the photo tiles sit in a Grad-CAM sheet: runs of rows and of
    columns that differ from the sheet's background, kept if long enough."""
    diff = np.abs(image.astype(int) - np.array(background)).sum(axis=2) > 40

    def runs(profile, minimum):
        found = []
        start = None
        for i in range(len(profile)):
            if profile[i] and start is None:
                start = i
            if not profile[i] and start is not None:
                if i - start >= minimum:
                    found.append((start, i))
                start = None
        if start is not None and len(profile) - start >= minimum:
            found.append((start, len(profile)))
        return found

    rows = runs(diff.sum(axis=1) > image.shape[1] * 0.3, 60)
    cols = runs(diff.sum(axis=0) > image.shape[0] * 0.3, 60)
    return rows, cols


def gradcam_figure(source, path, row_labels):
    """The Grad-CAM sheet from tools.gradcam, rebuilt for print: the photo
    tiles only, relabelled at print size, no title, white background."""
    from PIL import Image

    sheet = np.array(Image.open(source).convert("RGB"))
    background = sheet[2, 2]
    rows, cols = _tile_boxes(sheet, background)
    frames = [1, 3, 5, 7, 9, 11, 13, 15]

    paper_style()
    tile = (TEXT_WIDTH_IN - 0.72) / len(cols)
    height = tile * len(rows) + 0.22
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, height))
    for r in range(len(rows)):
        for c in range(len(cols)):
            top, bottom = rows[r]
            left, right = cols[c]
            ax = fig.add_axes([
                (0.72 + c * tile) / TEXT_WIDTH_IN,
                1 - (0.2 + (r + 1) * tile - 0.03) / height,
                (tile - 0.04) / TEXT_WIDTH_IN,
                (tile - 0.04) / height,
            ])
            ax.imshow(sheet[top:bottom, left:right])
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(f"Frame {frames[c]}", fontsize=7, pad=2,
                             color=INK)
            if c == 0:
                ax.text(-0.08, 0.5, row_labels[r], transform=ax.transAxes,
                        ha="right", va="center", fontsize=7, color=INK)
    fig.savefig(path, pad_inches=0.01)
    plt.close(fig)


# every experiment, by family, in the paper's words
FAMILIES = [
    ("Linear probes on frozen features", [
        ("P01", "EfficientNetV2-S, ImageNet"),
        ("P02", "ConvNeXt-T, ImageNet"),
        ("P03", "R3D-18, Kinetics-400"),
        ("P04", "VideoMAE-B, Kinetics-400"),
        ("P05", "CLIP ViT-B/16"),
    ]),
    ("Temporal heads on frozen EfficientNetV2-S frames", [
        ("A01", "Mean pooling"),
        ("A02", "Max pooling"),
        ("A03", "GRU-128 (CricShotNet's head)"),
        ("A04", "GRU-64"),
        ("A05", "BiGRU-128"),
        ("A06", "LSTM-64"),
        ("A07", "BiLSTM-64"),
        ("A08", "Transformer, 2 layers, 4 heads"),
        ("A09", "Transformer, 4 layers, 8 heads"),
        ("A10", "Temporal convolution (TCN)"),
        ("A11", "Attention pooling"),
        ("A12", "NetVLAD"),
        ("A13", "GRU-128, layer-normalised input"),
        ("A14", "GRU-128 on averaged feature maps"),
    ]),
    ("Classical classifiers on frame-averaged features", [
        ("D01", "Logistic regression"),
        ("D02", "SVM, RBF kernel"),
        ("D03", "Random forest"),
        ("D04", "XGBoost"),
        ("D05", "k-nearest neighbours"),
        ("D06", "MLP"),
    ]),
    ("Frozen backbones with an MLP", [
        ("V01", "R3D-18"),
        ("V02", "MC3-18"),
        ("V03", "R(2+1)D-18"),
        ("V04", "S3D"),
        ("V05", "Video Swin-T"),
        ("V06", "MViTv2-S"),
        ("V07", "VideoMAE-B"),
        ("V08", "TimeSformer-B"),
        ("V09", "CLIP ViT-B/16, per frame"),
        ("V10", "DINOv2-B, per frame"),
    ]),
    ("Image backbones with GRU-128, fine-tuned", [
        ("B01", "EfficientNetV2-S (CricShotNet)"),
        ("B02", "EfficientNetV2-B3"),
        ("B03", "Xception"),
        ("B04", "ConvNeXt-T"),
        ("B05", "MobileNetV3-L"),
        ("B06", "ResNet-50"),
        ("B07", "RegNetY-16GF"),
        ("B08", "Swin-T"),
    ]),
    ("Video backbones, fine-tuned", [
        ("C01", "R(2+1)D-18"),
        ("C02", "R3D-18"),
        ("C03", "I3D, ResNet-50"),
        ("C04", "SlowFast, ResNet-50"),
        ("C05", "X3D-M"),
        ("C06", "MViTv2-S"),
        ("C07", "Video Swin-T"),
        ("C08", "VideoMAE-B"),
    ]),
    ("Reproduction of the dataset authors' method", [
        ("R01", "Their recipe on their preprocessing"),
        ("R02", "Their recipe on our preprocessing"),
        ("R03", "Our B01 on their preprocessing"),
    ]),
    ("Pose", [
        ("E01", "Keypoints with GRU-128"),
        ("E02", "ST-GCN on keypoints"),
        ("E03", "A09 and E01, averaged"),
        ("E04", "Cross-attention, pose and RGB"),
    ]),
    ("Bat, ball and motion", [
        ("W01", "Optical flow (RAFT), R3D-18"),
        ("W02", "Bat track, GRU-128"),
        ("W03", "Ball track, GRU-128"),
        ("W04", "Bat, ball and pose tracks"),
        ("W05", "Frame differences, R3D-18"),
    ]),
    ("Multi-scale and hybrid", [
        ("F01", "B01 with multi-scale features"),
        ("F02", "F01 with a transformer head"),
        ("F03", "C02 and W01, averaged"),
        ("F04", "B01 with a second resolution"),
        ("F05", "B01 with attention over GRU steps"),
    ]),
    ("Tuning C06, one change each", [
        ("T01", "Learning rate $3\\times10^{-5}$"),
        ("T02", "Learning rate $3\\times10^{-4}$"),
        ("T03", "Backbone learning rate $\\times0.1$"),
        ("T04", "Backbone learning rate $\\times0.5$"),
        ("T05", "Label smoothing 0.05"),
        ("T06", "Label smoothing 0.1"),
        ("T07", "Class-balanced loss"),
        ("T08", "Stochastic depth 0.4"),
        ("T09", "Head dropout 0.7"),
        ("T10", "AdamW, weight decay 0.05"),
        ("T11", "Colour jitter"),
        ("T12", "Random crop"),
        ("T13", "Time jitter, one frame"),
    ]),
    ("Tuning F02, one change each", [
        ("T14", "Learning rate $3\\times10^{-5}$"),
        ("T15", "Learning rate $3\\times10^{-4}$"),
        ("T16", "Backbone learning rate $\\times0.1$"),
        ("T17", "Backbone learning rate $\\times0.5$"),
        ("T18", "Label smoothing 0.05"),
        ("T19", "Label smoothing 0.1"),
        ("T20", "Class-balanced loss"),
        ("T21", "Stochastic depth 0.4"),
        ("T22", "Head dropout 0.3"),
        ("T23", "AdamW, weight decay 0.01"),
        ("T24", "Colour jitter"),
        ("T25", "Random crop"),
        ("T26", "Time jitter, one frame"),
        ("T27", "20 frames instead of 15"),
    ]),
]

# runs repeated with seeds 1 and 2; the table shows seed 42
REPEATED = ["C04", "C06", "F02", "T07", "T18", "T27"]


def _runs_by_id():
    """{(experiment ID, split): run name} for seed-42 runs in results.jsonl."""
    runs = {}
    with open(os.path.join("experiments", "results.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            name = row.get("name") or row["cfg"]["name"]
            if "__seed" in name or "__" not in name:
                continue
            exp, split = name.split("__", 1)
            runs[(exp.split("_")[0], split)] = name
    return runs


def _top1(run, part):
    """Top-1 in percent from a run's report, or None if it was not scored."""
    if run is None:
        return None
    path = os.path.join("experiments", run, f"report_{part}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["top1"] * 100


def _cell(value):
    if value is None:
        return "--"
    return f"{value:.2f}"


def all_results_table(final_report, path):
    runs = _runs_by_id()

    lines = []
    lines.append("% Written by tools/paper_results.py from every run's reports.")
    lines.append("{\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    # full text width: the model column takes what the others leave
    lines.append("\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.95cm}>{\\raggedright\\arraybackslash}p{\\dimexpr\\textwidth-6.15cm-10\\tabcolsep\\relax}*{4}{>{\\centering\\arraybackslash}p{1.3cm}}@{}}")
    lines.append("\\caption{Results of every experiment: top-1 accuracy (\\%) "
                 "on both splits. Single runs with seed 42, no test-time "
                 "augmentation. Test scores were stored for every run but "
                 "looked at only once, after the final system had been chosen "
                 "on match-level validation. Runs marked "
                 "$^{\\dagger}$ were repeated with two more seeds "
                 "(Table~\\ref{tab:main}).}\\label{tab:all_results}\\\\")
    header = []
    header.append("\\toprule")
    header.append(" & & \\multicolumn{2}{c}{Original split} & "
                  "\\multicolumn{2}{c}{Match-level split} \\\\")
    header.append("\\cmidrule(lr){3-4}\\cmidrule(l){5-6}")
    header.append("ID & Model & Val & Test & Val & Test \\\\")
    header.append("\\midrule")
    lines.extend(header)
    lines.append("\\endfirsthead")
    lines.append("\\multicolumn{6}{@{}l}{\\textit{Table~\\ref{tab:all_results}, "
                 "continued}} \\\\")
    lines.extend(header)
    lines.append("\\endhead")
    lines.append("\\bottomrule")
    lines.append("\\endlastfoot")

    for family, members in FAMILIES:
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{family}}}}} \\\\")
        for exp_id, label in members:
            author = runs.get((exp_id, "author"))
            grouped = runs.get((exp_id, "grouped"))
            mark = ""
            if exp_id in REPEATED:
                mark = "$^{\\dagger}$"
            lines.append(f"{exp_id}{mark} & {label} & "
                         f"{_cell(_top1(author, 'val'))} & "
                         f"{_cell(_top1(author, 'test'))} & "
                         f"{_cell(_top1(grouped, 'val'))} & "
                         f"{_cell(_top1(grouped, 'test'))} \\\\")
        lines.append("\\addlinespace")

    with open(os.path.join("experiments", "G01_final__grouped",
                           "report_choice.json"), encoding="utf-8") as fh:
        final_val = json.load(fh)["val"]["chosen"] * 100
    lines.append("\\midrule")
    lines.append(f"G01 & \\textbf{{Final: C06 + F02, 3 seeds, flip}} & -- & -- & "
                 f"\\textbf{{{final_val:.2f}}} & "
                 f"\\textbf{{{final_report['top1'] * 100:.2f}}} \\\\")
    lines.append("\\end{longtable}")
    lines.append("}")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def top_confusions(report, count=8):
    classes = report["classes"]
    matrix = np.array(report["confusion"])
    mistakes = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if i != j and matrix[i, j] > 0:
                mistakes.append((int(matrix[i, j]), classes[i], classes[j]))
    mistakes.sort(reverse=True)
    return mistakes[:count]


def main():
    with open(REPORT, encoding="utf-8") as fh:
        report = json.load(fh)
    os.makedirs(FIG_DIR, exist_ok=True)

    members_figure(report, os.path.join(FIG_DIR, "fig_confusion_members.pdf"))
    training_curves_figure(os.path.join(FIG_DIR, "fig_training_curves.pdf"))
    # a validation Pull that F02 called a Hook, from tools.gradcam's sheet
    gradcam_figure(
        os.path.join("notes", "figures", "gradcam", "F02_multiscale_tf__grouped", "07.png"),
        os.path.join(FIG_DIR, "fig_gradcam.pdf"),
        ["Input", "Hook\n(predicted)", "Pull\n(true)"])
    per_class_table(report, os.path.join(TAB_DIR, "tab_per_class.tex"))
    all_results_table(report, os.path.join(TAB_DIR, "tab_all_results.tex"))

    print("most common mistakes (true -> predicted)")
    for count, true, pred in top_confusions(report):
        print(f"  {true:16s} -> {pred:16s} {count}")


if __name__ == "__main__":
    main()
