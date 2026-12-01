"""
보고서 2.1절 / 표 2-1: 라인별 타겟 변수 후보의 승패 예측력 비교
입력: features/match_level.csv (extract_features.py 출력)
출력: results/target_selection.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

FEAT_DIR = os.environ.get("FEAT_DIR", "features")
OUT_DIR = os.environ.get("OUT_DIR", "results")
LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
CANDIDATES = {
    "y1": ["gold"],
    "y2": ["gold", "xp"],
    "y3": ["gold", "dmg"],
    "y4": ["gold", "xp", "dmg"],
}
WHEN = {"end": "end", "m15": "m15"}


def z(s):
    return (s - s.mean()) / s.std()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ml = pd.read_csv(os.path.join(FEAT_DIR, "match_level.csv"))
    y = ml["blueWin"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for lane in LANES:
        if f"{lane}_end_gold" not in ml:
            continue
        for when in WHEN:
            for name, parts in CANDIDATES.items():
                # 여러 지표를 합칠 때는 각 지표를 z-score로 정규화한 뒤 더한다
                score = sum(z(ml[f"{lane}_{when}_{p}"]) for p in parts)
                X = score.values.reshape(-1, 1)
                res = cross_validate(LogisticRegression(), X, y, cv=cv, scoring=["accuracy", "roc_auc"])
                rows.append({"lane": lane, "when": when, "target": name,
                             "acc": res["test_accuracy"].mean(), "auc": res["test_roc_auc"].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "target_selection.csv"), index=False)
    print(out.pivot_table(index=["lane", "when"], columns="target", values=["acc", "auc"]).round(4))


if __name__ == "__main__":
    main()
