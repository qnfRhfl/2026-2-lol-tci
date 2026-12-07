"""
보고서 3장: 라인별 TCI 지도학습 모델 학습과 평가
입력: features/{LANE}.csv (extract_features.py 출력)
출력(results/):
  {LANE}_metrics.json   : 표 3-1, 3-2, 미래 시점 실험, 하이퍼파라미터
  {LANE}_importance.csv : Ridge 계수, GBDT 순열 중요도
  {LANE}_oof.pkl        : 경기 단위 5-겹 교차 예측(out-of-fold) TCI → 4장 분석에 사용

사용법: python analysis/train_tci.py TOP JUNGLE MIDDLE BOTTOM
필요 라이브러리: numpy, pandas, scikit-learn (Anaconda 기본 포함)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit

# 이 파일이 있는 analysis 폴더의 상위 폴더(프로젝트 최상위)를 기준으로 경로를 잡는다.
# 그래서 PyCharm에서 이 파일을 바로 실행해도(작업 폴더가 analysis여도) 같은 폴더를 쓴다.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT_DIR = os.environ.get("FEAT_DIR", os.path.join(ROOT, "features"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "results"))
SEED = 42
CLIP = 5.0            # 분 단위 z-score 이후 ±5로 자름(극단값 완화)
EPS_GOLD = 100        # 부호 일치 정확도에서 제외할 골드 격차 크기(선행연구와 동일)
HORIZON = 5           # 미래 시점 예측 실험: t분 피처로 t+5분 타겟 예측

# 2.1절 결과: 네 라인 모두 y2 = z(ΔGold) + z(ΔXP)
TARGET_PARTS = ["y_gold", "y_xp"]
# 자기 참조 방지: 타겟 구성요소(골드, 경험치)와 같은 피처는 제외
EXCLUDE = {"f_xp"}
SEGMENTS = [(5, 10), (11, 20), (21, 30), (31, 40)]


def load_lane(lane):
    d = pd.read_csv(os.path.join(FEAT_DIR, f"{lane}.csv"),
                    dtype={"side": "category", "champ": "category", "puuid": "category",
                           "champSPT": "category", "puuidSPT": "category"})
    feats = [c for c in d.columns if c.startswith("f_") and c not in EXCLUDE]
    return d, feats


class MinuteScaler:
    """분 단위 z-score. 평균과 표준편차는 학습 데이터에서만 계산한다."""

    def fit(self, d, cols):
        g = d.groupby("minute")[cols]
        self.mean, self.std = g.mean(), g.std().replace(0, 1.0)
        self.cols = cols
        return self

    def transform(self, d):
        m = self.mean.reindex(d["minute"]).to_numpy()
        s = self.std.reindex(d["minute"]).to_numpy()
        z = (d[self.cols].to_numpy(dtype=float) - m) / s
        return np.nan_to_num(z)


def build_xy(d, feats, fx, fy):
    X = np.clip(fx.transform(d), -CLIP, CLIP)
    X = np.column_stack([X, d["minute"].to_numpy()])           # 시간 t를 입력으로 추가
    Y = fy.transform(d).sum(axis=1)                              # y2 = z(ΔGold) + z(ΔXP)
    return X, Y


def antisymmetric(d, pred):
    """TCI_blue = (f(x_blue) - f(x_red)) / 2 로 맞춰 블루와 레드의 TCI가 정확히 부호만 반대가 되게 한다."""
    s = pd.Series(pred, index=pd.MultiIndex.from_arrays([d["matchId"], d["side"].astype(str), d["minute"]]))
    opp = s.copy()
    opp.index = pd.MultiIndex.from_arrays([d["matchId"], np.where(d["side"].astype(str) == "blue", "red", "blue"),
                                           d["minute"]])
    opp = opp.reindex(s.index).to_numpy()
    opp = np.where(np.isnan(opp), -pred, opp)       # 상대 행이 없으면(데이터 누락) 자기 예측을 그대로 사용
    return (pred - opp) / 2


def metrics(d, y, tci):
    out = {"RMSE": float(np.sqrt(mean_squared_error(y, tci))),
           "MAE": float(mean_absolute_error(y, tci)),
           "R2": float(r2_score(y, tci))}
    blue = (d["side"].astype(str) == "blue").to_numpy()
    gold = d["y_gold"].to_numpy()
    mask = blue & (np.abs(gold) >= EPS_GOLD)
    out["signAcc_gold"] = float((np.sign(tci[mask]) == np.sign(gold[mask])).mean())
    out["n_rows"] = int(len(y))
    return out


def tune_models(d_tr, X_tr, Y_tr, groups):
    """학습 데이터의 25% 경기로 경기 단위 5-겹 교차검증 탐색."""
    rng = np.random.default_rng(SEED)
    ids = d_tr["matchId"].unique()
    sub = np.isin(d_tr["matchId"].to_numpy(), rng.choice(ids, size=len(ids) // 4, replace=False))
    cv = GroupKFold(n_splits=5)
    ridge = GridSearchCV(Ridge(), {"alpha": [0.1, 1, 10, 100, 1000]}, cv=cv,
                         scoring="neg_root_mean_squared_error").fit(X_tr[sub], Y_tr[sub], groups=groups[sub])
    gbdt = GridSearchCV(
        HistGradientBoostingRegressor(early_stopping=False, l2_regularization=1.0, random_state=SEED),
        {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63], "max_iter": [300, 600],
         "min_samples_leaf": [100]},
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1,
    ).fit(X_tr[sub], Y_tr[sub], groups=groups[sub])
    return ridge.best_params_, gbdt.best_params_, {
        "ridge_cv_rmse": float(-ridge.best_score_), "gbdt_cv_rmse": float(-gbdt.best_score_)}


def make_model(kind, params):
    if kind == "Ridge":
        return Ridge(**params)
    return HistGradientBoostingRegressor(early_stopping=False, l2_regularization=1.0, random_state=SEED, **params)


def future_pairs(d):
    """같은 경기·같은 팀에서 t분 행과 t+5분 행을 짝지은 인덱스."""
    key = d[["matchId", "side", "minute"]].copy()
    key["side"] = key["side"].astype(str)
    key["row"] = np.arange(len(d))
    fut = key.copy()
    fut["minute"] -= HORIZON
    m = key.merge(fut, on=["matchId", "side", "minute"], suffixes=("", "_fut"))
    return m["row"].to_numpy(), m["row_fut"].to_numpy()


def run_lane(lane):
    t0 = time.time()
    d, feats = load_lane(lane)
    print(f"[{lane}] {len(d):,}행, 피처 {feats}")
    groups_all = d["matchId"].to_numpy()

    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(d, groups=groups_all))
    d_tr, d_te = d.iloc[tr_idx].reset_index(drop=True), d.iloc[te_idx].reset_index(drop=True)
    fx, fy = MinuteScaler().fit(d_tr, feats), MinuteScaler().fit(d_tr, TARGET_PARTS)
    X_tr, Y_tr = build_xy(d_tr, feats, fx, fy)
    X_te, Y_te = build_xy(d_te, feats, fx, fy)

    ridge_p, gbdt_p, cv_scores = tune_models(d_tr, X_tr, Y_tr, d_tr["matchId"].to_numpy())
    print(f"[{lane}] 탐색 완료 Ridge {ridge_p}, GBDT {gbdt_p}, {cv_scores} ({time.time()-t0:.0f}s)")

    result = {"lane": lane, "features": feats + ["minute"], "n_matches": int(d["matchId"].nunique()),
              "n_rows": int(len(d)), "ridge_params": ridge_p, "gbdt_params": gbdt_p, **cv_scores,
              "test": {}, "segments": {}, "future": {}}
    models, preds = {}, {}
    for kind, params in (("Ridge", ridge_p), ("GBDT", gbdt_p)):
        m = make_model(kind, params).fit(X_tr, Y_tr)
        tci = antisymmetric(d_te, m.predict(X_te))
        models[kind], preds[kind] = m, tci
        result["test"][kind] = metrics(d_te, Y_te, tci)
        print(f"[{lane}] {kind} 테스트 {result['test'][kind]}")

    best = min(("Ridge", "GBDT"), key=lambda k: result["test"][k]["RMSE"])
    result["final_model"] = best
    minute = d_te["minute"].to_numpy()
    for lo, hi in SEGMENTS:
        mk = (minute >= lo) & (minute <= hi)
        result["segments"][f"{lo}-{hi}"] = {
            k: float(np.sqrt(mean_squared_error(Y_te[mk], preds[k][mk]))) for k in preds} | {"n": int(mk.sum())}

    # 미래 시점 예측: t분 피처 → t+5분 타겟
    a_tr, b_tr = future_pairs(d_tr)
    a_te, b_te = future_pairs(d_te)
    for kind, params in (("Ridge", ridge_p), ("GBDT", gbdt_p)):
        m = make_model(kind, params).fit(X_tr[a_tr], Y_tr[b_tr])
        sub = d_te.iloc[a_te].reset_index(drop=True)
        tci = antisymmetric(sub, m.predict(X_te[a_te]))
        fut = d_te.iloc[b_te].reset_index(drop=True)
        r = metrics(fut, Y_te[b_te], tci)
        r["same_time_RMSE_on_rows"] = float(np.sqrt(mean_squared_error(Y_te[a_te], preds[kind][a_te])))
        result["future"][kind] = r
        print(f"[{lane}] {kind} t+{HORIZON} {r}")

    # 피처 기여도
    names = feats + ["minute"]
    imp = pd.DataFrame({"feature": names, "ridge_coef": models["Ridge"].coef_})
    rng = np.random.default_rng(SEED)
    s = rng.choice(len(X_te), size=min(200_000, len(X_te)), replace=False)
    pi = permutation_importance(models["GBDT"], X_te[s], Y_te[s], n_repeats=3, random_state=SEED,
                                scoring="neg_root_mean_squared_error")
    imp["gbdt_perm_importance"] = pi.importances_mean
    imp.to_csv(os.path.join(OUT_DIR, f"{lane}_importance.csv"), index=False)

    # 4장용: 전체 경기에 대해 경기 단위 5-겹 out-of-fold TCI (자기 경기를 학습에 쓰지 않은 예측)
    params = ridge_p if best == "Ridge" else gbdt_p
    oof = np.zeros(len(d))
    y_all = np.zeros(len(d))
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(d, groups=groups_all)):
        da, db = d.iloc[a].reset_index(drop=True), d.iloc[b].reset_index(drop=True)
        sx, sy = MinuteScaler().fit(da, feats), MinuteScaler().fit(da, TARGET_PARTS)
        Xa, Ya = build_xy(da, feats, sx, sy)
        Xb, Yb = build_xy(db, feats, sx, sy)
        oof[b] = antisymmetric(db, make_model(best, params).fit(Xa, Ya).predict(Xb))
        y_all[b] = Yb
        print(f"[{lane}] OOF fold {k+1}/5")
    keep = ["matchId", "side", "minute", "gameDurationSec", "win", "puuid", "champ", "isChallenger", "y_gold"]
    keep += [c for c in ("puuidSPT", "champSPT", "isChallengerSPT") if c in d]
    out = d[keep].copy()
    out["tci"], out["y"] = oof, y_all
    out.to_pickle(os.path.join(OUT_DIR, f"{lane}_oof.pkl"))
    result["oof"] = metrics(d, y_all, oof)

    with open(os.path.join(OUT_DIR, f"{lane}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[{lane}] 완료 ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for lane in sys.argv[1:] or ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]:
        run_lane(lane)
