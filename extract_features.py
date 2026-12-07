"""
라인별 TCI 피처 추출 스크립트
- data_process_sample.py의 구조(get_default_match_data → 라인별 피처 추출)를 확장
- 모든 피처는 "라인 상대와의 누적 격차(내 값 - 상대 값)"로 통일
- 출력
  features/TOP.csv, JUNGLE.csv, MIDDLE.csv, BOTTOM.csv : (경기, 팀, 분) 단위 학습 데이터
  features/match_level.csv : 타겟 변수 선정용(표 2-1) 경기 단위 격차 + 승패

사용법 (lol_project 폴더에서)
  python extract_features.py --test           # match_0.json / timeline_0.json 으로 빠른 점검
  python extract_features.py                  # match_data 폴더 전체 처리
  python extract_features.py --workers 2      # 메모리가 부족하면 작업 프로세스 수를 줄인다
중간에 멈춰도 다시 실행하면 처리한 파일은 건너뛴다(features/done_files.txt).
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
MIN_DURATION = 20 * 60      # 20분 미만 경기 제외
MAX_DURATION = 40 * 60      # 40분 초과 경기 제외 (선행연구와 동일)
START_MINUTE = 5            # 0~4분 제외
RANKED_SOLO = 420           # 솔로랭크 queueId
TARGET_MINUTE = 15          # 타겟 선정 시 승패 예측에 쓰는 중간 시점
# UNDEFINED(스킬로 생기는 오브젝트 등)와 TEEMO_MUSHROOM은 시야 장악 행동이 아니므로 제외
WARD_TYPES = {"SIGHT_WARD", "YELLOW_TRINKET", "CONTROL_WARD", "BLUE_TRINKET"}

LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
POS_TO_LANE = {"TOP": ("TOP", None), "JUNGLE": ("JUNGLE", None), "MIDDLE": ("MIDDLE", None),
               "BOTTOM": ("BOTTOM", "ADC"), "UTILITY": ("BOTTOM", "SPT")}

# 라인별 피처 (보고서 2.2절과 동일한 순서). 모든 값은 상대와의 누적 격차
LANE_FEATURES = {
    "TOP":    ["cs", "xp", "soloKill", "deaths", "dmgTaken", "dmgToChamp", "plates", "cc", "eliteKA"],
    "JUNGLE": ["cs", "xp", "ka", "deaths", "dmgToChamp", "eliteKA", "wardPlaced", "wardKill"],
    "MIDDLE": ["cs", "xp", "soloKill", "deaths", "dmgTaken", "ka", "dmgToChamp", "plates"],
    "BOTTOM": ["cs", "xp", "botKill", "deaths", "dmgTaken", "dmgToChamp", "wardPlaced", "wardKill", "cc", "eliteKA"],
}
# BOTTOM 피처를 누구 값으로 계산할지: duo = ADC+SPT 합, ADC/SPT = 해당 포지션만
BOTTOM_SOURCE = {"cs": "duo", "xp": "duo", "deaths": "duo", "dmgTaken": "duo", "eliteKA": "duo",
                 "dmgToChamp": "ADC", "wardPlaced": "SPT", "wardKill": "SPT", "cc": "SPT"}
# 타겟 후보의 원재료(누적 격차). 정규화와 조합은 모델링 단계에서 한다
TARGETS = ["gold", "xp", "dmg"]


# ---------------------------------------------------------------------------
# 1. 경기 기본정보 (data_process_sample.get_default_match_data 를 확장)
# ---------------------------------------------------------------------------
def get_default_match_data(match, challengers):
    """라인 매핑과 경기 정보. 분석에 쓸 수 없는 경기면 (None, 제외 사유)를 반환한다."""
    info = match["info"]
    if info.get("queueId") != RANKED_SOLO:
        return None, "not_solo_rank"
    dur = info["gameDuration"]
    if dur > 100000:            # 아주 오래된 데이터는 ms 단위로 기록됨
        dur //= 1000
    if dur < MIN_DURATION:
        return None, "under_20min"
    if dur > MAX_DURATION:
        return None, "over_40min"
    if any(p.get("gameEndedInEarlySurrender") for p in info["participants"]):
        return None, "early_surrender"

    data = {"matchId": match["metadata"]["matchId"], "gameDurationSec": dur}
    p0 = info["participants"][0]
    data["blueWin"] = p0["win"] if p0["teamId"] == 100 else (not p0["win"])

    # lanes[lane][side] = {"pid":..., "puuid":..., "champ":..., "chall":...}  (BOTTOM은 ADC/SPT 하위 키)
    lanes = {lane: {"blue": {}, "red": {}} for lane in LANES}
    for p in info["participants"]:
        side = "blue" if p["teamId"] == 100 else "red"
        pos = p.get("teamPosition", "")
        if pos not in POS_TO_LANE:
            return None, "bad_position"
        lane, role = POS_TO_LANE[pos]
        slot = lanes[lane][side] if role is None else lanes[lane][side].setdefault(role, {})
        if "pid" in slot:
            return None, "duplicate_position"
        slot.update({
            "pid": p["participantId"],
            "puuid": p["puuid"],
            "champ": p["championName"],
            "chall": int(p["puuid"] in challengers),
            # 경기 종료 시점 값 (타겟 선정용)
            "endGold": p["goldEarned"],
            "endXp": p["champExperience"],
            "endDmg": p["totalDamageDealtToChampions"],
        })
    for side in ("blue", "red"):
        if len(lanes["BOTTOM"][side]) != 2:
            return None, "bad_position"
    data["lanes"] = lanes
    return data, None


# ---------------------------------------------------------------------------
# 2. 참가자별 분 단위 누적 시계열 (10명을 한 번에 계산)
# ---------------------------------------------------------------------------
def build_cumulative_series(timeline, lanes):
    """frames[i]의 이벤트는 (i-1분, i분] 구간에서 발생한 것이므로
    i번째 스냅샷과 같은 행에 누적해 넣는다(데이터로 확인함)."""
    frames = timeline["info"]["frames"]
    pids = [str(i) for i in range(1, 11)]
    keys = ["cs", "xp", "gold", "dmg", "dmgTaken", "cc", "kills", "deaths", "assists",
            "eliteKA", "plates", "wardPlaced", "wardKill"]
    S = {pid: {k: [] for k in keys} for pid in pids}
    cnt = {pid: {k: 0 for k in ["kills", "deaths", "assists", "eliteKA", "plates", "wardPlaced", "wardKill"]}
           for pid in pids}

    # 라인 대결용 솔로킬 / 봇 교전 킬
    top_mid_pairs = {}
    for lane in ("TOP", "MIDDLE"):
        b, r = lanes[lane]["blue"]["pid"], lanes[lane]["red"]["pid"]
        top_mid_pairs[lane] = (b, r)
    duo = {side: {lanes["BOTTOM"][side]["ADC"]["pid"], lanes["BOTTOM"][side]["SPT"]["pid"]}
           for side in ("blue", "red")}
    solo = {lane: {"blue": [], "red": []} for lane in ("TOP", "MIDDLE")}
    bot = {"blue": [], "red": []}
    solo_cnt = {lane: {"blue": 0, "red": 0} for lane in ("TOP", "MIDDLE")}
    bot_cnt = {"blue": 0, "red": 0}

    for fr in frames:
        for e in fr["events"]:
            typ = e["type"]
            if typ == "CHAMPION_KILL":
                killer, victim = e.get("killerId", 0), e.get("victimId", 0)
                assists = e.get("assistingParticipantIds") or []
                if 1 <= killer <= 10:
                    cnt[str(killer)]["kills"] += 1
                if 1 <= victim <= 10:
                    cnt[str(victim)]["deaths"] += 1
                for a in assists:
                    if 1 <= a <= 10:
                        cnt[str(a)]["assists"] += 1
                # 솔로킬: 어시스트 없이 같은 라인 상대를 처치
                if not assists:
                    for lane, (b, r) in top_mid_pairs.items():
                        if killer == b and victim == r:
                            solo_cnt[lane]["blue"] += 1
                        elif killer == r and victim == b:
                            solo_cnt[lane]["red"] += 1
                # 봇 교전 킬: 처치자, 어시스트 모두 한 듀오 안, 피해자는 상대 듀오
                for side, opp in (("blue", "red"), ("red", "blue")):
                    if killer in duo[side] and victim in duo[opp] and set(assists) <= duo[side]:
                        bot_cnt[side] += 1
            elif typ == "ELITE_MONSTER_KILL":
                ids = {e.get("killerId", 0)} | set(e.get("assistingParticipantIds") or [])
                for i in ids:
                    if 1 <= i <= 10:
                        cnt[str(i)]["eliteKA"] += 1
            elif typ == "TURRET_PLATE_DESTROYED":
                k = e.get("killerId", 0)
                if 1 <= k <= 10:
                    cnt[str(k)]["plates"] += 1
            elif typ == "WARD_PLACED":
                c = e.get("creatorId", 0)
                if 1 <= c <= 10 and e.get("wardType") in WARD_TYPES:
                    cnt[str(c)]["wardPlaced"] += 1
            elif typ == "WARD_KILL":
                k = e.get("killerId", 0)
                if 1 <= k <= 10:
                    cnt[str(k)]["wardKill"] += 1

        pf = fr["participantFrames"]
        for pid in pids:
            f = pf[pid]
            s = S[pid]
            s["cs"].append(f["minionsKilled"] + f["jungleMinionsKilled"])
            s["xp"].append(f["xp"])
            s["gold"].append(f["totalGold"])
            s["dmg"].append(f["damageStats"]["totalDamageDoneToChampions"])
            s["dmgTaken"].append(f["damageStats"]["totalDamageTaken"])
            s["cc"].append(f["timeEnemySpentControlled"])
            for k, v in cnt[pid].items():
                s[k].append(v)
        for lane in solo:
            for side in ("blue", "red"):
                solo[lane][side].append(solo_cnt[lane][side])
        for side in ("blue", "red"):
            bot[side].append(bot_cnt[side])

    for pid in pids:
        S[pid]["ka"] = [k + a for k, a in zip(S[pid]["kills"], S[pid]["assists"])]
        S[pid]["dmgToChamp"] = S[pid]["dmg"]
    return S, solo, bot


def lane_value(S, solo, bot, lanes, lane, side, feat, t):
    """특정 라인/팀의 t분 누적값. 격차는 호출하는 쪽에서 계산한다."""
    if feat == "soloKill":
        return solo[lane][side][t]
    if feat == "botKill":
        return bot[side][t]
    if lane != "BOTTOM":
        return S[str(lanes[lane][side]["pid"])][feat][t]
    src = BOTTOM_SOURCE.get(feat, "duo")
    adc, spt = str(lanes["BOTTOM"][side]["ADC"]["pid"]), str(lanes["BOTTOM"][side]["SPT"]["pid"])
    if src == "ADC":
        return S[adc][feat][t]
    if src == "SPT":
        return S[spt][feat][t]
    return S[adc][feat][t] + S[spt][feat][t]


def target_value(S, lanes, lane, side, key, t):
    """타겟 원재료. BOTTOM은 듀오 합."""
    if lane != "BOTTOM":
        return S[str(lanes[lane][side]["pid"])][key][t]
    return sum(S[str(lanes["BOTTOM"][side][r]["pid"])][key][t] for r in ("ADC", "SPT"))


# ---------------------------------------------------------------------------
# 3. 한 경기 → 라인별 행 + 경기 단위 행
# ---------------------------------------------------------------------------
def player_meta(lanes, lane, side):
    if lane != "BOTTOM":
        s = lanes[lane][side]
        return {"puuid": s["puuid"], "champ": s["champ"], "isChallenger": s["chall"]}
    a, p = lanes["BOTTOM"][side]["ADC"], lanes["BOTTOM"][side]["SPT"]
    return {"puuid": a["puuid"], "champ": a["champ"], "isChallenger": a["chall"],
            "puuidSPT": p["puuid"], "champSPT": p["champ"], "isChallengerSPT": p["chall"]}


def process_match(match, timeline, challengers):
    data, reason = get_default_match_data(match, challengers)
    if data is None:
        return None, reason
    frames = timeline["info"]["frames"]
    lanes = data["lanes"]
    try:
        S, solo, bot = build_cumulative_series(timeline, lanes)
    except KeyError:
        return None, "broken_timeline"
    last_full = len(frames) - 2          # 마지막 프레임은 1분 미만 구간이므로 제외
    if last_full < TARGET_MINUTE:
        return None, "short_timeline"

    rows = {lane: [] for lane in LANES}
    for lane in LANES:
        for side, opp in (("blue", "red"), ("red", "blue")):
            win = data["blueWin"] if side == "blue" else (not data["blueWin"])
            meta = player_meta(lanes, lane, side)
            for t in range(START_MINUTE, last_full + 1):
                row = {"matchId": data["matchId"], "side": side, "minute": t,
                       "gameDurationSec": data["gameDurationSec"], "win": int(win), **meta}
                for f in LANE_FEATURES[lane]:
                    row["f_" + f] = (lane_value(S, solo, bot, lanes, lane, side, f, t)
                                     - lane_value(S, solo, bot, lanes, lane, opp, f, t))
                for k in TARGETS:
                    row["y_" + k] = (target_value(S, lanes, lane, side, k, t)
                                     - target_value(S, lanes, lane, opp, k, t))
                rows[lane].append(row)

    # 경기 단위(블루 기준): 종료 시점은 매치 데이터, 15분은 타임라인
    mrow = {"matchId": data["matchId"], "gameDurationSec": data["gameDurationSec"],
            "blueWin": int(data["blueWin"])}
    for lane in LANES:
        def end_sum(side, key):
            if lane != "BOTTOM":
                return lanes[lane][side][key]
            return sum(lanes["BOTTOM"][side][r][key] for r in ("ADC", "SPT"))
        for key, name in (("endGold", "gold"), ("endXp", "xp"), ("endDmg", "dmg")):
            mrow[f"{lane}_end_{name}"] = end_sum("blue", key) - end_sum("red", key)
        for k in TARGETS:
            mrow[f"{lane}_m{TARGET_MINUTE}_{k}"] = (target_value(S, lanes, lane, "blue", k, TARGET_MINUTE)
                                                    - target_value(S, lanes, lane, "red", k, TARGET_MINUTE))
    return (rows, mrow), None


# ---------------------------------------------------------------------------
# 4. 파일 단위 처리 (작업 프로세스에서 실행)
# ---------------------------------------------------------------------------
def process_file_pair(match_path, timeline_path, challengers):
    with open(match_path, "r", encoding="utf-8") as f:
        matches = json.load(f)
    with open(timeline_path, "r", encoding="utf-8") as f:
        timelines = json.load(f)
    # 인덱스가 아닌 matchId로 짝을 맞춘다
    tl_by_id = {tl["metadata"]["matchId"]: tl for tl in timelines}
    del timelines
    out = {lane: [] for lane in LANES}
    mrows, skipped = [], {}
    for m in matches:
        mid = m["metadata"]["matchId"]
        tl = tl_by_id.get(mid)
        if tl is None:
            skipped["no_timeline"] = skipped.get("no_timeline", 0) + 1
            continue
        res, reason = process_match(m, tl, challengers)
        if res is None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        rows, mrow = res
        for lane in LANES:
            out[lane].extend(rows[lane])
        mrows.append(mrow)
    return out, mrows, skipped


# ---------------------------------------------------------------------------
# 5. 실행
# ---------------------------------------------------------------------------
def lane_columns(lane):
    meta = ["matchId", "side", "minute", "gameDurationSec", "win", "puuid", "champ", "isChallenger"]
    if lane == "BOTTOM":
        meta += ["puuidSPT", "champSPT", "isChallengerSPT"]
    return meta + ["f_" + f for f in LANE_FEATURES[lane]] + ["y_" + k for k in TARGETS]


def match_columns():
    cols = ["matchId", "gameDurationSec", "blueWin"]
    for lane in LANES:
        cols += [f"{lane}_end_{k}" for k in TARGETS] + [f"{lane}_m{TARGET_MINUTE}_{k}" for k in TARGETS]
    return cols


def find_pairs(data_dir):
    pairs = []
    for mp in glob.glob(os.path.join(data_dir, "match_*.json")):
        n = re.findall(r"match_(\d+)\.json$", mp)
        if not n:
            continue
        tp = os.path.join(data_dir, f"timeline_{n[0]}.json")
        if os.path.exists(tp):
            pairs.append((int(n[0]), mp, tp))
        else:
            print(f"[경고] timeline_{n[0]}.json 없음 → 건너뜀")
    return sorted(pairs)


def open_writers(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files, writers = {}, {}
    specs = {lane: lane_columns(lane) for lane in LANES}
    specs["match_level"] = match_columns()
    for name, cols in specs.items():
        path = os.path.join(out_dir, f"{name}.csv")
        new = not os.path.exists(path)
        fh = open(path, "a", newline="", encoding="utf-8")
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        files[name], writers[name] = fh, w
    return files, writers


def main():
    ap = argparse.ArgumentParser()
    # 이 파일이 있는 폴더(프로젝트 최상위)를 기준으로 경로를 잡아, 어디서 실행해도 같은 폴더를 쓴다
    root = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir", default=os.path.join(root, "match_data"))
    ap.add_argument("--out-dir", default=os.path.join(root, "features"))
    ap.add_argument("--challengers", default=os.path.join(root, "puuid_challengers.txt"))
    ap.add_argument("--workers", type=int, default=2,
                    help="동시에 처리할 파일 수. 파일 하나에 메모리 1~2GB 정도 쓴다")
    ap.add_argument("--test", action="store_true", help="match_0.json/timeline_0.json 만 처리")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N개 파일만 처리(점검용)")
    args = ap.parse_args()

    with open(args.challengers, "r", encoding="utf-8") as f:
        challengers = set(line.strip() for line in f if line.strip())

    if args.test:
        pairs = [(0, os.path.join(root, "match_0.json"), os.path.join(root, "timeline_0.json"))]
        args.out_dir = args.out_dir + "_test"
    else:
        pairs = find_pairs(args.data_dir)
    if args.limit:
        pairs = pairs[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    done_path = os.path.join(args.out_dir, "done_files.txt")
    seen_path = os.path.join(args.out_dir, "seen_match_ids.txt")
    done = set(open(done_path, encoding="utf-8").read().split()) if os.path.exists(done_path) else set()
    seen = set(open(seen_path, encoding="utf-8").read().split()) if os.path.exists(seen_path) else set()
    todo = [p for p in pairs if str(p[0]) not in done]
    print(f"파일 쌍 {len(pairs)}개 중 처리할 파일 {len(todo)}개, 작업 프로세스 {args.workers}개")

    files, writers = open_writers(args.out_dir)
    done_fh = open(done_path, "a", encoding="utf-8")
    seen_fh = open(seen_path, "a", encoding="utf-8")
    total_skip, n_match, n_dup, t0 = {}, 0, 0, time.time()

    def write_result(idx, result):
        nonlocal n_match, n_dup
        out, mrows, skipped = result
        keep = set()
        for mrow in mrows:
            if mrow["matchId"] in seen:       # 여러 챌린저 목록에 같은 경기가 중복될 수 있음
                n_dup += 1
                continue
            keep.add(mrow["matchId"])
            seen.add(mrow["matchId"])
            writers["match_level"].writerow(mrow)
        for lane in LANES:
            writers[lane].writerows(r for r in out[lane] if r["matchId"] in keep)
        for k, v in skipped.items():
            total_skip[k] = total_skip.get(k, 0) + v
        n_match += len(keep)
        for fh in files.values():
            fh.flush()
        if keep:
            seen_fh.write("\n".join(sorted(keep)) + "\n")
            seen_fh.flush()
        done_fh.write(f"{idx}\n")
        done_fh.flush()

    try:
        if args.workers <= 1:
            for k, (idx, mp, tp) in enumerate(todo, 1):
                write_result(idx, process_file_pair(mp, tp, challengers))
                print(f"[{k}/{len(todo)}] {os.path.basename(mp)} 완료 · 누적 {n_match}경기 · {time.time()-t0:.0f}s")
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(process_file_pair, mp, tp, challengers): (idx, mp) for idx, mp, tp in todo}
                for k, fut in enumerate(as_completed(futs), 1):
                    idx, mp = futs[fut]
                    try:
                        write_result(idx, fut.result())
                    except Exception as e:  # 깨진 파일 하나 때문에 전체가 멈추지 않도록
                        print(f"[오류] {os.path.basename(mp)}: {e!r} → 다음 실행 때 다시 시도")
                        continue
                    print(f"[{k}/{len(todo)}] {os.path.basename(mp)} 완료 · 누적 {n_match}경기 · {time.time()-t0:.0f}s")
    finally:
        for fh in list(files.values()) + [done_fh, seen_fh]:
            fh.close()

    print("\n=== 요약 ===")
    print(f"이번 실행에서 저장한 경기: {n_match}건, 중복으로 건너뛴 경기: {n_dup}건")
    for k, v in sorted(total_skip.items(), key=lambda x: -x[1]):
        print(f"제외 사유 {k}: {v}건")
    print(f"출력 폴더: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    sys.exit(main())
