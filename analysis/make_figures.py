"""
보고서 그림 생성 (figures/*.png)
입력: results/ 의 target_selection.csv, {LANE}_metrics.json, {LANE}_importance.csv,
      usage_summary.json, {LANE}_summoners.csv
"""
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

matplotlib.use("Agg")
# 이 파일이 있는 analysis 폴더의 상위 폴더(프로젝트 최상위)를 기준으로 경로를 잡는다.
# 그래서 PyCharm에서 이 파일을 바로 실행해도(작업 폴더가 analysis여도) 같은 폴더를 쓴다.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "results"))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(ROOT, "figures"))
LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]

# 한글 글꼴: 시스템에 있는 것 중 첫 번째
for name in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "AppleGothic"]:
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 150, "savefig.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.titlesize": 11,
                     "axes.titleweight": "bold", "font.size": 9, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "grid.color": "#e7e6e2", "grid.linewidth": 0.8})
TEXT = "#0b0b0b"
MUTED = "#52514e"
# 라인 색은 고정(색이 라인을 따라감): 범주형 팔레트 1~4번
LANE_COLOR = {"TOP": "#2a78d6", "JUNGLE": "#eb6834", "MIDDLE": "#1baf7a", "BOTTOM": "#eda100"}
MODEL_COLOR = {"Ridge": "#2a78d6", "GBDT": "#eb6834"}
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
FEAT_KO = {"f_cs": "ΔCS", "f_soloKill": "ΔSoloKill", "f_deaths": "ΔDeaths", "f_dmgTaken": "ΔDmgTaken",
           "f_dmgToChamp": "ΔDmgToChamp", "f_plates": "ΔPlates", "f_cc": "ΔCC", "f_eliteKA": "ΔEliteKA",
           "f_ka": "ΔKA", "f_wardPlaced": "ΔWardPlaced", "f_wardKill": "ΔWardKill", "f_botKill": "ΔBotKill",
           "minute": "t (분)"}


def lanes_present():
    return [l for l in LANES if os.path.exists(os.path.join(OUT_DIR, f"{l}_metrics.json"))]


def fig_target():
    t = pd.read_csv(os.path.join(OUT_DIR, "target_selection.csv"))
    names = {"y1": "y1 골드", "y2": "y2 골드+경험치", "y3": "y3 골드+피해량", "y4": "y4 셋 모두"}
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, when, title in zip(axes, ["end", "m15"], ["게임 종료 시점 격차", "15분 시점 격차"]):
        x = np.arange(len(LANES))
        w = 0.19
        for i, (k, c) in enumerate(zip(names, cols)):
            v = [t[(t.lane == l) & (t.when == when) & (t.target == k)].acc.iloc[0] * 100 for l in LANES]
            # 축이 0에서 시작하지 않으므로 막대 대신 점으로 표시
            ax.plot(x + (i - 1.5) * w, v, "o", color=c, markersize=8, label=names[k],
                    markeredgecolor="#fcfcfb", markeredgewidth=1.2)
        ax.set_xticks(x, LANES)
        ax.set_xlim(-0.6, len(LANES) - 0.4)
        ax.set_ylim(55, 95 if when == "end" else 65)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_ylabel("승패 예측 정확도 (%)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.22), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_target_selection.png"), bbox_inches="tight")
    plt.close(fig)


def fig_importance():
    lanes = lanes_present()
    fig, axes = plt.subplots(2, len(lanes), figsize=(3.1 * len(lanes), 6.2))
    axes = np.atleast_2d(axes).reshape(2, len(lanes))
    for j, lane in enumerate(lanes):
        imp = pd.read_csv(os.path.join(OUT_DIR, f"{lane}_importance.csv"))
        imp = imp[imp.feature != "minute"]
        for i, (col, title) in enumerate([("ridge_coef", "Ridge 계수"), ("gbdt_perm_importance", "GBDT 순열 중요도")]):
            ax = axes[i, j]
            s = imp.sort_values(col, key=np.abs)
            colors = [LANE_COLOR[lane] if v >= 0 else "#9a9993" for v in s[col]]
            ax.barh([FEAT_KO.get(f, f) for f in s.feature], s[col], color=colors, height=0.6)
            ax.axvline(0, color="#9a9993", linewidth=0.8)
            ax.set_title(f"{lane} · {title}", loc="left", color=TEXT, fontsize=10)
            ax.grid(axis="x")
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=8)
    fig.text(0.01, -0.01, "회색 막대는 음(-)의 계수. 순열 중요도는 피처를 섞었을 때 RMSE가 늘어난 양(타겟 y2 단위)",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_feature_importance.png"), bbox_inches="tight")
    plt.close(fig)


def fig_mci_winrate():
    u = json.load(open(os.path.join(OUT_DIR, "usage_summary.json"), encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ends = {}
    for lane in [l for l in LANES if l in u]:
        d = pd.DataFrame(u[lane]["deciles"])
        ax.plot(d.decile + 1, d.winrate * 100, color=LANE_COLOR[lane], linewidth=2, marker="o", markersize=5,
                label=lane)
        ends[lane] = d.winrate.iloc[-1] * 100
    # 끝 라벨이 겹치지 않도록 최소 간격 3%p로 벌린다
    placed = []
    for lane, v in sorted(ends.items(), key=lambda x: x[1]):
        y = v if not placed or v - placed[-1] >= 3 else placed[-1] + 3
        placed.append(y)
        ax.annotate(lane, (10, v), xytext=(10.25, y), textcoords="data", va="center", fontsize=8, color=TEXT)
    ax.axhline(50, color="#9a9993", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("MCI 10분위 (1 = 가장 낮음, 10 = 가장 높음)")
    ax.set_ylabel("승률 (%)")
    ax.set_title("경기 기여 지수(MCI) 구간별 승률", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlim(0.5, 11.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_mci_winrate.png"), bbox_inches="tight")
    plt.close(fig)


def fig_scatter():
    lanes = [l for l in LANES if os.path.exists(os.path.join(OUT_DIR, f"{l}_summoners.csv"))]
    fig, axes = plt.subplots(1, len(lanes), figsize=(3.4 * len(lanes), 3.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    sc = None
    for ax, lane in zip(axes, lanes):
        s = pd.read_csv(os.path.join(OUT_DIR, f"{lane}_summoners.csv"))
        s = s[s.games >= 30]
        sc = ax.scatter(s.mci_mean, s.mci_std, c=s.winrate * 100, cmap=cmap, vmin=40, vmax=65, s=22,
                        edgecolor="#fcfcfb", linewidth=0.6)
        ax.axvline(0, color="#9a9993", linewidth=0.8, linestyle="--")
        ax.set_title(f"{lane} (n={len(s)})", loc="left", color=TEXT)
        ax.set_xlabel("MCI 평균")
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MCI 표준편차 (기복)")
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("승률 (%)", color=MUTED)
    fig.savefig(os.path.join(FIG_DIR, "fig4_summoner_scatter.png"), bbox_inches="tight")
    plt.close(fig)


def fig_reliability():
    u = json.load(open(os.path.join(OUT_DIR, "usage_summary.json"), encoding="utf-8"))
    lanes = [l for l in LANES if l in u]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(lanes))
    a = [u[l]["reliability_mci"]["r_spearman_brown"] for l in lanes]
    b = [u[l]["reliability_win"]["r_spearman_brown"] for l in lanes]
    ax.bar(x - 0.18, a, 0.34, color="#2a78d6", label="MCI 평균", edgecolor="#fcfcfb")
    ax.bar(x + 0.18, b, 0.34, color="#eb6834", label="승률", edgecolor="#fcfcfb")
    for xi, v in zip(x - 0.18, a):
        ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    for xi, v in zip(x + 0.18, b):
        ax.text(xi, max(v, 0) + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, lanes)
    ax.set_ylabel("분할 신뢰도 (Spearman-Brown)")
    ax.set_ylim(0, 1)
    ax.set_title("소환사 실력 지표의 일관성: MCI vs 승률", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_reliability.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_target()
    if lanes_present():
        fig_importance()
    if os.path.exists(os.path.join(OUT_DIR, "usage_summary.json")):
        fig_mci_winrate()
        fig_scatter()
        fig_reliability()
    print("그림 저장:", sorted(os.listdir(FIG_DIR)))
