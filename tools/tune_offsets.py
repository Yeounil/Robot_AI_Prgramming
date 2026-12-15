"""녹화 에피소드를 재생하다 '큐브를 잡는 순간'마다 멈춘다. (로봇이 움직인다!)

  python tune_offsets.py --episode 40

용도 1 — 카메라·큐브 위치 맞추기 (캘리브레이션이 녹화 때와 같을 때, 권장)
  멈춘 자세의 그리퍼 사이 = 녹화 때 큐브가 실제로 있던 자리. 큐브를 그리퍼 사이에 놓고,
  다른 창에서 align_camera.py --episode 40 --frame <멈춘 프레임> 을 켜서 팔·큐브가 학습 화면과 겹치도록
  위 카메라를 맞춘다. 팔을 뻗은 자세가 기준이라 휴식 자세보다 훨씬 정확하다.
용도 2 — 관절 보정값 (캘리브레이션이 녹화 때와 다를 때만)
  관절을 조금씩 움직여 그리퍼가 큐브를 감싸게 맞추고 joint_offsets.json 으로 저장.

멈춘 상태에서 쓰는 명령 (Enter 로 입력)
  p 1.5 / l -1 / e 0.5 / w 2 / r -3   관절 보정값을 그만큼 더한다 (°): p=shoulder_pan l=shoulder_lift
                                      e=elbow_flex w=wrist_flex r=wrist_roll. 바로 그 자세로 다시 움직인다.
  c / o        그리퍼 닫기 / 다시 열기 (잡히는지 시험)
  n            다음 잡기 순간까지 재생 계속 (큐브를 옮기는 동작 포함)
  s            joint_offsets.json 저장          show   현재 보정값 보기
  q            처음 자세(휴식)로 천천히 돌아가서 종료
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
KEYS = {"p": "shoulder_pan", "l": "shoulder_lift", "e": "elbow_flex", "w": "wrist_flex", "r": "wrist_roll"}
FPS = 30


def grasp_events(act, state):
    """잡기 순간 = 그리퍼가 '마지막으로' 닫히기 시작하는 프레임. 1초 뒤에도 큐브에 걸려 다 못 닫혔으면(5~25) 잡기.

    열린 구간(명령 > 20) 안에서 중간에 조금 좁혔다가(예: 57 → 38) 이동한 뒤 닫는 경우가 있으므로,
    구간 끝(닫힘) 직전의 정체 값 기준으로 마지막 하강 시작점을 찾는다.
    """
    g = act[:, 5]
    out, t = [], 0
    while t < len(g):
        if g[t] > 20:
            u = t
            while u < len(g) and g[u] > 20:
                u += 1
            if u >= len(g):
                break
            w = g[max(t, u - 60):max(t + 1, u - 5)]
            plateau = float(np.median(w))
            idx = np.where(g[t:u] >= plateau - 1.0)[0]
            tg = t + int(idx[-1]) if len(idx) else u - 1
            later = state[min(tg + 30, len(g) - 1), 5]
            if 5 <= later <= 25:
                out.append(tg)
            t = u
        else:
            t += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, default=40)
    ap.add_argument("--dataset-root", default=os.path.join(HERE, "..", "datasets", "final_cube_act"))
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--id", default="my_follower")
    ap.add_argument("--offsets", default=os.path.join(HERE, "joint_offsets.json"))
    args = ap.parse_args()

    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(args.dataset_root, "data", "*", "*.parquet"))))
    d = df[df.episode_index == args.episode].sort_values("frame_index")
    act = np.stack(d["action"].values).astype(np.float64)
    st = np.stack(d["observation.state"].values).astype(np.float64)
    events = grasp_events(act, st)
    print(f"에피소드 {args.episode}: {len(act)} 프레임, 잡기 순간 {events}")
    if not events:
        sys.exit("잡기 순간을 찾지 못했습니다. 다른 에피소드를 고르세요.")

    off = {m: 0.0 for m in MOTORS}
    if os.path.isfile(args.offsets):
        off.update({k: float(v) for k, v in json.load(open(args.offsets, encoding="utf-8")).items() if k in off})
        print("기존 보정값 불러옴:", {k: v for k, v in off.items() if v})

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
    robot.connect()

    def send(a, grip=None):
        a = np.array(a, dtype=np.float64)
        if grip is not None:
            a[5] = grip
        robot.send_action({f"{m}.pos": float(a[i] + off[m]) for i, m in enumerate(MOTORS)})

    def present():
        o = robot.get_observation()
        return np.array([o[f"{m}.pos"] - off[m] for m in MOTORS])

    def move_to(target, secs=2.5, grip=None):
        start = present()
        n = max(1, int(secs * FPS))
        for k in range(1, n + 1):
            t0 = time.perf_counter()
            send(start + (np.asarray(target) - start) * (k / n), grip)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))

    def play(t_from, t_to, hold_open_last=8):
        open_g = act[max(t_from, t_to - 30):t_to + 1, 5].max()
        for t in range(t_from, t_to + 1):
            t0 = time.perf_counter()
            send(act[t], open_g if t >= t_to - hold_open_last else None)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
        return open_g

    saved = {"v": None}

    def save():
        data = {m: round(off[m], 2) for m in MOTORS if m != "gripper"}
        data["_note"] = f"tune_offsets.py episode {args.episode}; command = model + offset, model state = robot - offset"
        json.dump(data, open(args.offsets, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        saved["v"] = dict(off)
        print("저장:", args.offsets, {k: v for k, v in data.items() if not k.startswith("_")})

    try:
        print("처음 자세로 천천히 이동...")
        move_to(act[0], 3.0)
        cur, ei = 0, 0
        while ei < len(events):
            te = events[ei]
            print(f"\n▶ 재생 {cur} → {te} (잡기 {ei + 1}/{len(events)})")
            open_g = play(cur, te)
            cur = te
            print(f"멈춤 (프레임 {te}): 그리퍼 사이가 녹화 때 큐브 자리입니다.\n"
                  f"  카메라 맞추기: 다른 창에서  python align_camera.py --episode {args.episode} --frame {te}\n"
                  "  명령: c 닫기, o 열기, n 다음, q 종료  (보정값이 필요할 때만: p/l/e/w/r <각도>, s 저장)")
            while True:
                try:
                    cmd = input("> ").strip().split()
                except EOFError:
                    cmd = ["q"]
                if not cmd:
                    continue
                k = cmd[0].lower()
                if k in KEYS and len(cmd) == 2:
                    try:
                        off[KEYS[k]] += float(cmd[1])
                    except ValueError:
                        print("숫자를 넣으세요. 예: p 1.5")
                        continue
                    move_to(act[te], 0.6, open_g)
                    print("  보정값:", {m: round(v, 2) for m, v in off.items() if v})
                elif k == "c":
                    move_to(act[te], 0.6, grip=float(act[min(te + 20, len(act) - 1), 5]))
                elif k == "o":
                    move_to(act[te], 0.6, open_g)
                elif k == "show":
                    print("  보정값:", {m: round(v, 2) for m, v in off.items()})
                elif k == "s":
                    save()
                elif k == "n":
                    move_to(act[te], 0.4, open_g)
                    ei += 1
                    break
                elif k == "q":
                    raise KeyboardInterrupt
                else:
                    print("명령: p/l/e/w/r <값>, c, o, n, s, show, q")
        print("\n모든 잡기 순간을 지났습니다. 남은 동작 재생...")
        play(cur, len(act) - 1, hold_open_last=-1)
    except KeyboardInterrupt:
        print("\n종료: 처음 자세로 돌아갑니다.")
    finally:
        try:
            move_to(act[0], 3.0)
            time.sleep(0.5)
        finally:
            robot.disconnect()
        if any(off[m] for m in MOTORS) and saved["v"] != off:
            print("⚠ 마지막 보정값이 저장되지 않았습니다:", {m: round(v, 2) for m, v in off.items() if v},
                  f"\n  저장하려면 {args.offsets} 에 직접 적거나, 다시 실행해서 같은 값을 넣고 s")


if __name__ == "__main__":
    main()
