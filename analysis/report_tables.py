"""
results/ 의 JSON에서 보고서용 마크다운 표를 만든다 → results/report_tables.md
"""
import json
import os

# 이 파일이 있는 analysis 폴더의 상위 폴더(프로젝트 최상위)를 기준으로 경로를 잡는다.
# 그래서 PyCharm에서 이 파일을 바로 실행해도(작업 폴더가 analysis여도) 같은 폴더를 쓴다.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "results"))
LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]


def load(lane):
    with open(os.path.join(OUT_DIR, f"{lane}_metrics.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    M = {l: load(l) for l in LANES if os.path.exists(os.path.join(OUT_DIR, f"{l}_metrics.json"))}
    out = []

    out.append("[표 3-0] 라인별 최종 하이퍼파라미터 (학습 경기 25%, 경기 단위 5-겹 교차검증 RMSE 기준)\n")
    out.append("| 라인 | Ridge $\\lambda$ | GBDT 학습률 | GBDT 최대 리프 수 | GBDT 나무 개수 | 교차검증 RMSE (Ridge / GBDT) |")
    out.append("|---|---|---|---|---|---|")
    for l, m in M.items():
        g = m["gbdt_params"]
        out.append(f"| {l} | {m['ridge_params']['alpha']} | {g['learning_rate']} | {g['max_leaf_nodes']} | "
                   f"{g['max_iter']} | {m['ridge_cv_rmse']:.3f} / {m['gbdt_cv_rmse']:.3f} |")

    out.append("\n[표 3-1] 라인별 모델 성능 (테스트 데이터, 경기 20%)\n")
    out.append("| 라인 | 모델 | RMSE | MSE | MAE | $R^2$ | 부호 일치 정확도 ($\\varepsilon=100$) |")
    out.append("|---|---|---|---|---|---|---|")
    for l, m in M.items():
        best = m["final_model"]
        for k in ("Ridge", "GBDT"):
            t = m["test"][k]
            row = (f"{t['RMSE']:.3f} | {t['RMSE']**2:.3f} | {t['MAE']:.3f} | {t['R2']:.3f} | "
                   f"{t['signAcc_gold']*100:.1f}%")
            if k == best:
                row = " | ".join(f"**{c.strip()}**" for c in row.split("|"))
            out.append(f"| {l} | {k} | {row} |")

    out.append("\n[표 3-2] 경기 시간 구간별 RMSE (테스트 데이터)\n")
    segs = list(next(iter(M.values()))["segments"].keys())
    out.append("| 라인 | 모델 | " + " | ".join(f"{s}분" for s in segs) + " |")
    out.append("|---|---|" + "---|" * len(segs))
    for l, m in M.items():
        for k in ("Ridge", "GBDT"):
            out.append(f"| {l} | {k} | " + " | ".join(f"{m['segments'][s][k]:.3f}" for s in segs) + " |")
    out.append("| (관측치 수) | | " + " | ".join(f"{next(iter(M.values()))['segments'][s]['n']:,}" for s in segs) + " |")

    out.append("\n[표 3-3] 미래 시점 예측: $t$분 피처로 $t+5$분 타겟 예측 (테스트 데이터)\n")
    out.append("| 라인 | 모델 | RMSE ($t+5$) | $R^2$ ($t+5$) | 부호 일치 정확도 ($t+5$) | 같은 행의 동시점 RMSE |")
    out.append("|---|---|---|---|---|---|")
    for l, m in M.items():
        for k in ("Ridge", "GBDT"):
            f = m["future"][k]
            out.append(f"| {l} | {k} | {f['RMSE']:.3f} | {f['R2']:.3f} | {f['signAcc_gold']*100:.1f}% | "
                       f"{f['same_time_RMSE_on_rows']:.3f} |")

    out.append("\n[OOF] 5-겹 out-of-fold 전체 성능\n")
    for l, m in M.items():
        o = m["oof"]
        out.append(f"- {l} ({m['final_model']}): RMSE {o['RMSE']:.3f}, R2 {o['R2']:.3f}, sign {o['signAcc_gold']*100:.1f}%")

    upath = os.path.join(OUT_DIR, "usage_summary.json")
    if os.path.exists(upath):
        U = json.load(open(upath, encoding="utf-8"))
        out.append("\n[표 4-1] MCI 10분위별 승률\n")
        out.append("| 라인 | " + " | ".join(f"{i}분위" for i in range(1, 11)) + " |")
        out.append("|---|" + "---|" * 10)
        for l in LANES:
            if l in U:
                out.append(f"| {l} | " + " | ".join(f"{d['winrate']*100:.1f}%" for d in U[l]["deciles"]) + " |")
        out.append("\n[표 4-2] 소환사 단위 분석 요약 (챌린저 소환사)\n")
        out.append("| 라인 | 소환사 수 (전체 / 30경기 이상) | 축소 계수 $k$ | MCI 평균–승률 상관 | 초반–후반 MCI 상관 | 분할 신뢰도 MCI | 분할 신뢰도 승률 | 신뢰도 계산 대상 (20경기 이상) |")
        out.append("|---|---|---|---|---|---|---|---|")
        for l in LANES:
            if l in U:
                u = U[l]
                out.append(f"| {l} | {u['summoners_total']} / {u['summoners_profile']} | {u['shrink_k']:.1f} | "
                           f"{u['profile_corr_mean_winrate']:.2f} | {u['phase_corr_early_late']:.2f} | "
                           f"{u['reliability_mci']['r_spearman_brown']:.2f} | {u['reliability_win']['r_spearman_brown']:.2f} | "
                           f"{u['reliability_mci']['n_summoners']} |")
        out.append("\n[표 4-3] 구간 프로필 유형 (30경기 이상 소환사, 유형별 소환사 수 / 평균 승률)\n")
        out.append("| 라인 | 초반+·후반+ | 초반+·후반− (라인전형) | 초반−·후반+ (후반형) | 초반−·후반− |")
        out.append("|---|---|---|---|---|")
        for l in LANES:
            if l in U:
                t, w = U[l]["phase_types"], U[l]["phase_type_winrate"]
                cell = lambda k: f"{t[k]}명 / {w[k]*100:.1f}%" if t[k] else "0명 / -"
                out.append(f"| {l} | {cell('both_plus')} | {cell('early_only')} | {cell('late_only')} | {cell('both_minus')} |")
        out.append("\n기타")
        for l in LANES:
            if l in U:
                u = U[l]
                out.append(f"- {l}: MCI-승리 상관 {u['mci_win_corr']:.3f}, MCI>0 승리 일치 {u['mci_sign_win_acc']*100:.1f}%, "
                           f"MCI 표준편차 {u['mci_std']:.2f}, 평균-기복 상관 {u['profile_corr_mean_std']:.2f}, "
                           f"기복-승률 상관 {u['profile_corr_std_winrate']:.2f}, 초반-중반 상관 {u['phase_corr_early_mid']:.2f}, "
                           f"분할 r(반) MCI {u['reliability_mci']['r_half']:.2f} / 승률 {u['reliability_win']['r_half']:.2f}")

    text = "\n".join(out)
    open(os.path.join(OUT_DIR, "report_tables.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
