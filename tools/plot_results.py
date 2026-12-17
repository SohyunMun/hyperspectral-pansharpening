"""보존된 검증 지표와 서버 로그 발췌로 한국어 그래프를 만듭니다."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PALETTE = {"Pavia": "#34648a", "Botswana": "#147f70", "Chikusei": "#ab4d37"}


def korean_font(font_path=None):
    """한글이 포함된 그래프에는 설치된 한글 폰트를 사용합니다."""
    if font_path:
        font_manager.fontManager.addfont(font_path)
        name = font_manager.FontProperties(fname=font_path).get_name()
    else:
        names = {item.name for item in font_manager.fontManager.ttflist}
        name = next((family for family in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
                     if family in names), None)
        if name is None:
            raise RuntimeError("한글 폰트를 설치하거나 --font로 파일을 지정하세요.")
    plt.rcParams.update({"font.family": name, "axes.unicode_minus": False})


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def polish(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5ebef")


def plot_stages(rows, output):
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=True, layout="constrained")
    for ax, (dataset, color) in zip(axes, PALETTE.items()):
        selected = [row for row in rows if row["dataset"] == dataset]
        if dataset == "Botswana":
            order = {"": 0, "v2": 1, "v3": 2, "v4": 3}
            selected.sort(key=lambda row: order[row["version"]])
            stages = [1, 1.65, 2.35, 3]
            labels = ["1단계", "2단계\nv2¹", "2단계\nv3", "3단계\nv4"]
        else:
            selected.sort(key=lambda row: int(row["stage"]))
            stages = [int(row["stage"]) for row in selected]
            labels = ["1단계", "2단계", "3단계"]
        scores = [float(row["psnr"]) for row in selected]
        ax.plot(stages, scores, "o-", color=color, linewidth=2.5)
        for stage, score in zip(stages, scores):
            ax.annotate(f"{score:.2f}", (stage, score), xytext=(0, 8),
                        textcoords="offset points", ha="center")
        if dataset == "Botswana":
            report_index = next(i for i, row in enumerate(selected) if row["version"] == "v2")
            ax.scatter(stages[report_index], scores[report_index], s=68, facecolor="white",
                       edgecolor=color, linewidth=1.7, zorder=3, label="주간보고서 기반¹")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
            ax.set(xlim=(0.7, 3.3), xticks=stages, xticklabels=labels)
        else:
            ax.set(xlim=(0.7, 3.3), xticks=[1, 2, 3], xticklabels=labels)
        ax.set(title=dataset, ylim=(30.3, 37))
        polish(ax)
    axes[0].set_ylabel("검증 PSNR (dB)")
    figure.suptitle("데이터셋별 단계 비교 · ¹ Botswana Stage 2 v2는 보고서 수치", fontweight="bold")
    figure.savefig(output / "stage_psnr_supplemented.png", dpi=165)
    plt.close(figure)


def plot_botswana(rows, output):
    rows = [row for row in rows if row["dataset"] == "Botswana"]
    labels = ["1단계", "2단계 v2", "2단계 v3", "3단계 v4"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, label in zip(axes, ("psnr", "sam", "rmse"),
                              ("검증 PSNR (dB)", "SAM (도)", "RMSE")):
        values = [float(row[key]) for row in rows]
        positions = list(range(len(labels)))
        ax.plot(positions, values, "o-", color=PALETTE["Botswana"], linewidth=2.5)
        ax.scatter(positions[1], values[1], s=75, facecolor="white",
                   edgecolor=PALETTE["Botswana"], linewidth=1.7, zorder=3,
                   label="주간보고서 기반")
        if key == "psnr":
            for position, value in zip(positions, values):
                ax.annotate(f"{value:.2f}", (position, value), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=8)
            ax.annotate("+1.13 dB", xy=(2, values[2]), xytext=(1.45, values[2] + 0.75),
                        arrowprops={"arrowstyle": "->", "color": "#59636a"},
                        ha="center", fontsize=8)
            ax.annotate("+0.11 dB\n추가 개선 제한", xy=(3, values[3]),
                        xytext=(2.55, values[3] - 0.62),
                        arrowprops={"arrowstyle": "->", "color": "#59636a"},
                        ha="center", fontsize=8)
            ax.set_ylim(30.5, 34.5)
        ax.set_xticks(positions, labels, rotation=15, ha="right")
        ax.set_ylabel(label)
        ax.legend(frameon=False)
        polish(ax)
    figure.suptitle("Botswana 단계별 검증 결과 · v2에서 v3로 여러 설정을 함께 변경", fontweight="bold")
    figure.savefig(output / "botswana_metrics_supplemented.png", dpi=165)
    plt.close(figure)


def plot_chikusei(rows, output):
    figure, (ax, loss_ax, lr_ax) = plt.subplots(
        3, 1, figsize=(8.6, 7.8), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": (2, 1.5, 1)},
    )
    epoch = [int(row["epoch"]) for row in rows]
    psnr = [float(row["psnr"]) for row in rows]
    ax.plot(epoch, psnr, color=PALETTE["Chikusei"], label="3단계 서버 검증")
    best = max(psnr)
    best_epoch = epoch[psnr.index(best)]
    ax.scatter(best_epoch, best, color=PALETTE["Chikusei"])
    ax.annotate(f"{best:.2f} dB · {best_epoch} 에폭", (best_epoch, best),
                xytext=(-12, -25), textcoords="offset points", ha="right")
    ax.set_title("Chikusei 3단계 학습과 검증", fontweight="bold")
    ax.set_ylabel("검증 PSNR (dB)")
    ax.legend(frameon=False)
    loss_ax.plot(epoch, [float(row["train_loss"]) for row in rows], color="#896749",
                 label="학습 손실 · 검증 에폭에서 추출")
    loss_ax.plot(epoch, [float(row["validation_loss"]) for row in rows], color="#416d8b",
                 label="검증 손실")
    loss_ax.set_ylabel("손실")
    loss_ax.legend(frameon=False)
    lr_ax.plot(epoch, [float(row["learning_rate"]) * 1e6 for row in rows], color="#63696d")
    lr_ax.set(xlabel="에폭", ylabel="학습률 (×10^-6)", ylim=(0, 6))
    for panel in (ax, loss_ax, lr_ax):
        polish(panel)
    figure.savefig(output / "chikusei_stage3_validation_recreated.png", dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    korean_font(args.font)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(ROOT / "results/experiment_metrics.csv")
    plot_stages(rows, args.output_dir)
    plot_botswana(rows, args.output_dir)
    plot_chikusei(read_csv(ROOT / "results/chikusei_stage3_validation.csv"), args.output_dir)


if __name__ == "__main__":
    main()
