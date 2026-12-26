"""Box plot, bar chart, line chart, örnek yollar ve eğitim eğrileri -> results/figures/"""
import os
import sys
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis.common import LEVEL_TR, METRICS, load
from envs.coverage_env import CoverageEnv
from envs.grid import LEVELS, generate_map
from envs.visualize import plot_path
from experiments.evaluate import load_policies, run_method
from metrics.metrics import T_GRID

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.9)


def boxplots(df, order):
    pal = dict(zip(order, sns.color_palette("tab10", len(order))))
    for met in ["coverage", "steps", "path_length", "repeat_rate", "turns", "time_s"]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
        for ax, lv in zip(axes, LEVELS):
            sns.boxplot(data=df[df.level == lv], x="method", y=met, hue="method", order=order,
                        palette=pal, ax=ax, fliersize=2, linewidth=0.9, legend=False)
            ax.set_title(f"{LEVEL_TR[lv]} (n={df[df.level==lv].seed.nunique()})")
            ax.set_xlabel(""); ax.set_ylabel(METRICS[met][0] if lv == "easy" else "")
            ax.tick_params(axis="x", rotation=40)
            for t in ax.get_xticklabels():
                t.set_ha("right")
            if met == "time_s":
                ax.set_yscale("log")
        fig.suptitle(f"Box plot – {METRICS[met][0]}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/box_{met}.png", dpi=140); plt.close(fig)


def barcharts(df, order):
    """Yöntem başına ortalama adım, yol ve hesaplama süresi. Gösterge şeklin altında (çubuklara binmez)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), layout="constrained")
    ylab = {"steps": "Adım sayısı", "path_length": "Yol uzunluğu (hareket)", "time_s": "Hesaplama süresi (sn)"}
    pal = dict(zip(order, sns.color_palette("tab10", len(order))))
    for ax, met in zip(axes, ["steps", "path_length", "time_s"]):
        sns.barplot(data=df, x="level", y=met, hue="method", hue_order=order, errorbar=("ci", 95),
                    ax=ax, palette=pal, capsize=0.05, err_kws={"linewidth": 0.8})
        ax.set_xticks(range(3)); ax.set_xticklabels([LEVEL_TR[l] for l in LEVELS])
        ax.set_xlabel(""); ax.set_ylabel(ylab[met])
        if met == "time_s":
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(order) // 2, fontsize=9, frameon=False)
    fig.suptitle("Yöntem başına ortalama adım, yol ve hesaplama süresi (çubuk: ortalama, hata çubuğu: %95 güven aralığı)")
    fig.savefig(f"{OUT}/bar_steps_path_time.png", dpi=140); plt.close(fig)


def linecharts(order):
    cv = pd.read_csv("results/curves.csv")
    cv["method"] = pd.Categorical(cv["method"], order, ordered=True)
    tcols = [c for c in cv.columns if c.startswith("t")]
    pal = dict(zip(order, sns.color_palette("tab10", len(order))))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), sharey=True, layout="constrained")
    for ax, lv in zip(axes, LEVELS):
        for m in order:
            sub = cv[(cv.level == lv) & (cv.method == m)][tcols].values
            mu = sub.mean(0)
            ax.plot(T_GRID, mu, label=m, color=pal[m], lw=1.8)
            ax.fill_between(T_GRID, np.percentile(sub, 25, 0), np.percentile(sub, 75, 0), color=pal[m], alpha=0.12)
        ax.set_title(LEVEL_TR[lv]); ax.set_xlabel("Normalize zaman (adım / serbest hücre sayısı)")
        ax.set_ylim(0, 102); ax.axhline(100, color="k", lw=0.5, ls=":")
    axes[0].set_ylabel("Kapsama oranı (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(order) // 2, fontsize=9, frameon=False)
    fig.suptitle("Kapsama oranının zamanla değişimi (çizgi: ortalama, gölge: çeyrekler arası aralık)")
    fig.savefig(f"{OUT}/line_coverage_time.png", dpi=140); plt.close(fig)


def example_paths(order, seed=0):
    pol = load_policies()
    env = CoverageEnv()
    fig, axes = plt.subplots(3, len(order), figsize=(2.6 * len(order), 8))
    from metrics.metrics import compute_metrics
    for i, lv in enumerate(LEVELS):
        gm = generate_map(lv, seed)
        for j, m in enumerate(order):
            path, _ = run_method(m, gm, pol, env)
            met, _ = compute_metrics(gm, path)
            plot_path(gm, path, axes[i, j], f"{m}\n%{met['coverage']:.0f} kapsama, {met['path_length']} hareket" if i == 0 or True else None)
        axes[i, 0].set_ylabel(LEVEL_TR[lv])
    fig.tight_layout(); fig.savefig(f"{OUT}/example_paths.png", dpi=130); plt.close(fig)


def train_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, lab in [("pure_ppo", "PPO"), ("pure_a2c", "A2C"), ("pure_dqn", "DQN"), ("pure_ddqn", "DDQN"), ("hybrid_ddqn", "Hibrit (DDQN+A*)")]:
        p = f"results/models/trainlog_{name}.csv"
        if os.path.exists(p):
            d = pd.read_csv(p)
            axes[0].plot(d.step, d.mean_coverage, label=lab)
            axes[1].plot(d.step, d.mean_return, label=lab)
    axes[0].set_ylabel("Eğitim kapsama (%) (son 100 bölüm)"); axes[1].set_ylabel("Eğitim bölüm ödülü")
    for ax in axes:
        ax.set_xlabel("Ortam adımı / karar"); ax.set_xscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/train_curves.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    df, order = load()
    boxplots(df, order); barcharts(df, order); linecharts(order); example_paths(order); train_curves()
    print("grafikler:", sorted(os.listdir(OUT)))
