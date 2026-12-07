"""
보고서 4장: TCI 활용 분석
입력: results/{LANE}_oof.pkl (train_tci.py 출력, 경기 단위 out-of-fold TCI)
출력: results/usage_summary.json, results/{LANE}_summoners.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

# 이 파일이 있는 analysis 폴더의 상위 폴더(프로젝트 최상위)를 기준으로 경로를 잡는다.
# 그래서 PyCharm에서 이 파일을 바로 실행해도(작업 폴더가 analysis여도) 같은 폴더를 쓴다.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "results"))
SEED = 42
MIN_GAMES_PROFILE = 30     # 산점도·구간 프로필에 쓰는 최소 경기 수
MIN_GAMES_RELIAB = 20      # 분할 신뢰도 계산 최소 경기 수
PHASES = {"early": (5, 14), "mid": (15, 25), "late": (26, 40)}


def match_level(oof):
    g = oof.groupby(["matchId", "side"], observed=True)
    m = g.agg(mci=("tci", "mean"), win=("win", "first"), puuid=("puuid", "first"),
              isChallenger=("isChallenger", "first"), champ=("champ", "first")).reset_index()
    for ph, (lo, hi) in PHASES.items():
        sub = oof[(oof.minute >= lo) & (oof.minute <= hi)]
        m = m.merge(sub.groupby(["matchId", "side"], observed=True)["tci"].mean().rename(f"mci_{ph}").reset_index(),
                    on=["matchId", "side"], how="left")
    if "puuidSPT" in oof:
        spt = g.agg(puuidSPT=("puuidSPT", "first"), isChallengerSPT=("isChallengerSPT", "first")).reset_index()
        m = m.merge(spt, on=["matchId", "side"])
    return m


def player_rows(m, lane):
    """소환사 단위 분석 대상 행(챌린저만). BOTTOM은 ADC와 SPT 각각을 소환사로 본다(듀오 TCI 공유)."""
    cols = ["matchId", "mci", "win"] + [f"mci_{p}" for p in PHASES]
    if lane != "BOTTOM":
        r = m[m.isChallenger == 1][cols + ["puuid"]].copy()
        r["role"] = lane
        return r
    a = m[m.isChallenger == 1][cols + ["puuid"]].copy()
    a["role"] = "ADC"
    s = m[m.isChallengerSPT == 1][cols + ["puuidSPT"]].rename(columns={"puuidSPT": "puuid"}).copy()
    s["role"] = "SPT"
    return pd.concat([a, s], ignore_index=True)


def split_half(rows, value, min_games, reps=200):
    rng = np.random.default_rng(SEED)
    groups = [g[value].to_numpy() for _, g in rows.groupby(["puuid", "role"], observed=True) if len(g) >= min_games]
    rs = []
    for _ in range(reps):
        a, b = [], []
        for v in groups:
            p = rng.permutation(len(v))
            h = len(v) // 2
            a.append(v[p[:h]].mean())
            b.append(v[p[h:2 * h]].mean())
        rs.append(np.corrcoef(a, b)[0, 1])
    r = float(np.mean(rs))
    return {"n_summoners": len(groups), "r_half": r, "r_spearman_brown": 2 * r / (1 + r)}


def analyse(lane):
    oof = pd.read_pickle(os.path.join(OUT_DIR, f"{lane}_oof.pkl"))
    m = match_level(oof)
    res = {"lane": lane, "n_match_sides": int(len(m))}

    # 4.1 MCI 구간(10분위)별 승률
    m["decile"] = pd.qcut(m.mci, 10, labels=False)
    dec = m.groupby("decile").agg(mci=("mci", "mean"), winrate=("win", "mean"), n=("win", "size"))
    res["deciles"] = dec.reset_index().to_dict(orient="records")
    res["mci_win_corr"] = float(np.corrcoef(m.mci, m.win)[0, 1])
    res["mci_sign_win_acc"] = float(((m.mci > 0) == (m.win == 1)).mean())
    res["mci_std"] = float(m.mci.std())

    # 4.2 소환사 프로필
    rows = player_rows(m, lane)
    s = rows.groupby(["puuid", "role"], observed=True).agg(
        games=("mci", "size"), mci_mean=("mci", "mean"), mci_std=("mci", "std"), winrate=("win", "mean"),
        **{f"{p}_mean": (f"mci_{p}", "mean") for p in PHASES}).reset_index()
    s = s[s.games > 0]
    # 축소 추정: k = (경기 간 분산) / (소환사 간 참값 분산), 적률법
    within = float((rows.groupby(["puuid", "role"], observed=True)["mci"].var() *
                    (rows.groupby(["puuid", "role"], observed=True).size() - 1)).sum()
                   / (len(rows) - rows.groupby(["puuid", "role"], observed=True).ngroups))
    big = s[s.games >= MIN_GAMES_RELIAB]
    between = float(max(big.mci_mean.var() - (within / big.games).mean(), 1e-6))
    k = within / between
    mu = float(rows.mci.mean())
    s["mci_shrunk"] = (s.games / (s.games + k)) * s.mci_mean + (k / (s.games + k)) * mu
    s.to_csv(os.path.join(OUT_DIR, f"{lane}_summoners.csv"), index=False)
    prof = s[s.games >= MIN_GAMES_PROFILE]
    res["summoners_total"] = int(len(s))
    res["summoners_profile"] = int(len(prof))
    res["shrink_k"] = float(k)
    res["profile_corr_mean_winrate"] = float(np.corrcoef(prof.mci_mean, prof.winrate)[0, 1])
    res["profile_corr_std_winrate"] = float(np.corrcoef(prof.mci_std, prof.winrate)[0, 1])
    res["profile_corr_mean_std"] = float(np.corrcoef(prof.mci_mean, prof.mci_std)[0, 1])
    allp = s[s.games >= 5]
    res["corr_shrunk_winrate_ge5"] = float(np.corrcoef(allp.mci_shrunk, allp.winrate)[0, 1])
    res["corr_raw_winrate_ge5"] = float(np.corrcoef(allp.mci_mean, allp.winrate)[0, 1])
    res["n_ge5"] = int(len(allp))

    # 4.3 구간 프로필: 초반(라인전)과 후반의 상관과 유형 분포
    pp = prof.dropna(subset=["early_mean", "late_mean"])
    res["phase_corr_early_late"] = float(np.corrcoef(pp.early_mean, pp.late_mean)[0, 1])
    res["phase_corr_early_mid"] = float(np.corrcoef(pp.early_mean, pp.mid_mean)[0, 1])
    e, l = pp.early_mean > 0, pp.late_mean > 0
    res["phase_types"] = {"both_plus": int((e & l).sum()), "early_only": int((e & ~l).sum()),
                          "late_only": int((~e & l).sum()), "both_minus": int((~e & ~l).sum())}
    res["phase_type_winrate"] = {
        "both_plus": float(pp[e & l].winrate.mean()), "early_only": float(pp[e & ~l].winrate.mean()),
        "late_only": float(pp[~e & l].winrate.mean()), "both_minus": float(pp[~e & ~l].winrate.mean())}

    # 4.4 분할 신뢰도: TCI vs 승률
    res["reliability_mci"] = split_half(rows, "mci", MIN_GAMES_RELIAB)
    res["reliability_win"] = split_half(rows, "win", MIN_GAMES_RELIAB)
    return res


if __name__ == "__main__":
    lanes = sys.argv[1:] or ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
    path = os.path.join(OUT_DIR, "usage_summary.json")
    summary = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for lane in lanes:
        summary[lane] = analyse(lane)
        r = summary[lane]
        print(lane, {k: v for k, v in r.items() if k != "deciles"})
    json.dump(summary, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
