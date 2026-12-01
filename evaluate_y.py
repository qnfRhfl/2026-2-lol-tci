import json

def main():
    with open("match_0.json", "r", encoding="utf-8") as f:
        match = json.load(f)

    to_extract = 'goldEarned'
    m = match[0]

    tbs, trs = 0, 0
    num_acc = 0
    if m['info']['participants'][0]['win']:
        bluewin = True if m['info']['participants'][0]['teamId'] == 100 else False
    else:
        bluewin = False if m['info']['participants'][0]['teamId'] == 100 else True
    for p in m['info']['participants']:
        if p['teamId'] == 100:
            tbs += p[to_extract]
        else:
            trs += p[to_extract]
        print(f"블루팀 총 골드: {tbs}, 레드팀 총 골드: {trs}, 골드 우위: {tbs > trs}, 블루팀 승리 여부: {bluewin}")
        num_acc += (tbs > trs) == bluewin
    print(f"{to_extract} 변수에 대한 예측정확도: {num_acc/len(match)}")

        # print(f"팀: {'블루' if p['teamId'] == 100 else '레드'}")
        # print(f"포지션: {p['teamPosition']}")
        # print(f"총 골드: {p['goldEarned']}")

if __name__ == "__main__":
    main()