"""카메라 구도·작업대 배치를 학습 데이터와 맞추는 실시간 정렬 도구 (로봇은 움직이지 않음).

  python align_camera.py                     # 위 카메라 0, 그리퍼 카메라 1
  python align_camera.py --top 2 --gripper 0

화면: 왼쪽 = 위 카메라, 오른쪽 = 그리퍼 카메라. 각 화면에 학습 데이터 기준 화면(ref/, 에피소드 8~61 시작 프레임의
중앙값)을 겹쳐 보여준다. 위 카메라의 노란 원 6개 = 학습 때 큐브를 놓던 자리 (2열 x 3행 격자, 보통 5칸 사용).
  1: 반투명 겹치기   2: 학습 화면 윤곽선(초록) + 큐브 자리(노란 원)   3: 실시간만   4: 학습 화면만
  5: 학습 때 큐브 위치 빈도(열지도)
  ←/→ 또는 마우스 휠: 겹치는 비율 조절,   q / Esc: 종료

맞추는 순서
  1) 로봇 팔을 접힌 휴식 자세로 둔다 (학습 에피소드 시작 자세).
  2) 위 카메라 높이·각도를 옮겨 팔 받침 위치와 화면 크기를 학습 화면과 맞춘다.
     화면 아래 '배율' 이 1.00 근처가 되게: 1 보다 크면 지금 화면이 확대된 것 → 카메라를 더 높이/뒤로.
  3) 바구니와 A4 용지를 학습 화면 윤곽선 위치로 옮긴다.
  3-1) 큐브를 노란 원 자리에 놓는다. 모델은 위 카메라로 큐브 위치를 정하고 그리퍼 카메라는 거의 안 쓴다.
       학습 때 없던 자리에 놓으면 외운 자리(빈 곳)를 집으러 간다.
  4) 조명도 학습 때와 비슷한 밝기로 (화면 아래 '밝기' 비교).
"""
import argparse
import json
import os
import platform
import threading
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import view_warp

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 640, 480


class Cam:
    def __init__(self, index):
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 {index} 를 열 수 없음")
        self.frame = None
        self.lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                f = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H))
                with self.lock:
                    self.frame = f
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def close(self):
        self.alive = False
        time.sleep(0.05)
        self.cap.release()


def edges(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    return cv2.dilate(cv2.Canny(g, 40, 120), np.ones((2, 2), np.uint8)) > 0


def estimate(ref_gray, live_rgb, orb, bf):
    """학습 화면 → 지금 화면의 대략적인 배율·회전·이동 (특징점 매칭)."""
    g = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2GRAY)
    k1, d1 = orb.detectAndCompute(ref_gray, None)
    k2, d2 = orb.detectAndCompute(g, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None
    m = sorted(bf.match(d1, d2), key=lambda x: x.distance)[:200]
    if len(m) < 12:
        return None
    p1 = np.float32([k1[x.queryIdx].pt for x in m])
    p2 = np.float32([k2[x.trainIdx].pt for x in m])
    A, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if A is None or inl is None or inl.sum() < 12:
        return None
    s = float(np.hypot(A[0, 0], A[1, 0]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    # 화면 중심이 어디로 옮겨졌는지
    c = A @ np.array([W / 2, H / 2, 1.0])
    return s, rot, c[0] - W / 2, c[1] - H / 2, int(inl.sum())


def episode_start_frames(dataset_root, episode, frame=5):
    """데이터셋 에피소드의 시작 프레임 (위 카메라, 그리퍼 카메라). 녹화 재생(lerobot-replay) 전에 큐브 배치를 똑같이 맞출 때."""
    import glob

    import av
    import pandas as pd

    epm = pd.concat(pd.read_parquet(f) for f in glob.glob(os.path.join(dataset_root, "meta", "episodes", "*", "*.parquet")))
    m = epm.set_index("episode_index").loc[episode]
    out = []
    for cam in ("observation.images.wrist", "observation.images.overhead"):   # wrist=위 카메라, overhead=그리퍼 카메라
        ci, fi = int(m[f"videos/{cam}/chunk_index"]), int(m[f"videos/{cam}/file_index"])
        t0 = float(m[f"videos/{cam}/from_timestamp"]) + frame / 30
        with av.open(os.path.join(dataset_root, "videos", cam, f"chunk-{ci:03d}", f"file-{fi:03d}.mp4")) as c:
            st = c.streams.video[0]
            c.seek(int(max(0.0, t0 - 1.0) / st.time_base), stream=st, backward=True)
            for fr in c.decode(st):
                if float(fr.pts * st.time_base) >= t0 - 1e-3:
                    out.append(fr.to_ndarray(format="rgb24"))
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=0, help="위 카메라 번호 (모델 입력 이름 wrist)")
    ap.add_argument("--gripper", type=int, default=1, help="그리퍼 카메라 번호 (모델 입력 이름 overhead)")
    ap.add_argument("--ref-dir", default=os.path.join(HERE, "ref"))
    ap.add_argument("--episode", type=int, default=None,
                    help="기준을 이 에피소드 시작 화면으로 (큐브 배치까지 똑같이 맞춰 lerobot-replay 할 때)")
    ap.add_argument("--frame", type=int, default=5,
                    help="--episode 와 함께: 그 에피소드의 몇 번째 프레임을 기준으로 (tune_offsets.py 가 멈춘 잡기 순간)")
    ap.add_argument("--dataset-root", default=os.path.join(HERE, "..", "datasets", "final_cube_act"))
    ap.add_argument("--no-warp", action="store_true", help="view_warp.json 시점 보정을 적용하지 않고 원본 화면으로")
    args = ap.parse_args()

    if args.episode is not None:
        refs = [cv2.resize(f, (W, H)) for f in episode_start_frames(args.dataset_root, args.episode, args.frame)]
    else:
        refs = [np.array(Image.open(os.path.join(args.ref_dir, n)).convert("RGB").resize((W, H)))
                for n in ("ref_top.png", "ref_gripper.png")]
    ref_edges = [edges(r) for r in refs]
    ref_gray0 = cv2.cvtColor(refs[0], cv2.COLOR_RGB2GRAY)
    spots_file = os.path.join(args.ref_dir, "cube_spots.json")
    spots = json.load(open(spots_file))["spots"] if os.path.isfile(spots_file) else []
    freq_file = os.path.join(args.ref_dir, "cube_freq.npy")
    heat = None
    if os.path.isfile(freq_file):
        f = np.load(freq_file).astype(np.float32)
        f = f / max(float(f.max()), 1e-6)
        heat = (cv2.applyColorMap((f * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1], (f * 0.7)[..., None])
    warp_m = None if args.no_warp else view_warp.make()
    cams = [Cam(args.top), Cam(args.gripper)]
    if warp_m is not None:
        print("[view_warp] 위 카메라 화면에 시점 보정 적용 (view_warp.json). 끄려면 --no-warp")
    titles = [f"위 카메라 #{args.top} (wrist)", f"그리퍼 카메라 #{args.gripper} (overhead)"]
    if args.episode is not None:
        spots, heat = [], None       # 에피소드 기준일 때는 그 에피소드의 실제 큐브를 윤곽선으로 맞춘다
        titles[0] += f"  — 기준: 에피소드 {args.episode} 프레임 {args.frame}"

    root = tk.Tk()
    root.title("카메라 정렬 — 학습 화면과 맞추기  (1 겹치기 / 2 윤곽선+큐브자리 / 3 실시간 / 4 학습화면 / 5 큐브열지도, ←→ 비율, q 종료)")
    canvas = tk.Label(root)
    canvas.pack()
    info = tk.Label(root, font=("Malgun Gothic", 11), justify="left", anchor="w")
    info.pack(fill="x")
    state = {"mode": 2, "alpha": 0.5, "est": None, "t_est": 0.0}
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def key(e):
        k = e.keysym.lower()
        if k in ("q", "escape"):
            root.destroy()
        elif k in ("1", "2", "3", "4", "5"):
            state["mode"] = int(k)
        elif k == "left":
            state["alpha"] = max(0.0, state["alpha"] - 0.1)
        elif k == "right":
            state["alpha"] = min(1.0, state["alpha"] + 0.1)

    def wheel(e):
        state["alpha"] = float(np.clip(state["alpha"] + (0.05 if e.delta > 0 else -0.05), 0, 1))

    root.bind("<Key>", key)
    root.bind("<MouseWheel>", wheel)

    def tick():
        panels, bright = [], []
        lives = [c.read() for c in cams]
        if warp_m is not None and lives[0] is not None:
            lives[0] = warp_m(lives[0])      # 모델이 보게 될 화면 그대로
        for i, live in enumerate(lives):
            if live is None:
                live = np.zeros((H, W, 3), np.uint8)
            ref = refs[i]
            m = state["mode"]
            if m == 1:
                v = cv2.addWeighted(live, 1 - state["alpha"], ref, state["alpha"], 0)
            elif m == 2:
                v = live.copy()
                v[ref_edges[i]] = (0, 255, 0)
            elif m == 3:
                v = live.copy()
            elif m == 5 and i == 0 and heat is not None:
                v = (live * (1 - heat[1]) + heat[0] * heat[1]).astype(np.uint8)
            else:
                v = ref.copy()
            if i == 0 and m in (2, 5):
                for k, (x, y) in enumerate(spots):
                    cv2.circle(v, (int(x), int(y)), 16, (255, 230, 0), 2)
                    cv2.putText(v, str(k + 1), (int(x) - 5, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 230, 0), 2)
            cv2.putText(v, ["", "blend", "edges", "live", "train", "cube heat"][m], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            panels.append(v)
            bright.append((live.mean(), ref.mean()))
        img = np.hstack(panels)
        photo = ImageTk.PhotoImage(Image.fromarray(img))
        canvas.configure(image=photo)
        canvas.image = photo

        now = time.time()
        if lives[0] is not None and now - state["t_est"] > 0.7:
            state["est"] = estimate(ref_gray0, lives[0], orb, bf)
            state["t_est"] = now
        est = state["est"]
        if est:
            s, rot, dx, dy, n = est
            hint = []
            if s > 1.05:
                hint.append("확대됨 → 카메라를 더 높이/뒤로")
            elif s < 0.95:
                hint.append("축소됨 → 카메라를 더 낮게/앞으로")
            if abs(rot) > 3:
                hint.append(f"카메라를 {'시계' if rot < 0 else '반시계'} 방향으로 약 {abs(rot):.0f}° 돌리기")
            est_txt = (f"위 카메라 차이(대략, 매칭 {n}점): 배율 {s:.2f}  회전 {rot:+.1f}°  중심 이동 ({dx:+.0f}, {dy:+.0f}) px"
                       f"   {' / '.join(hint) if hint else '✓ 거의 일치'}")
        else:
            est_txt = "위 카메라 차이: 계산 불가 (특징점 부족 — 윤곽선 모드로 눈으로 맞추세요)"
        info.configure(text=f"{titles[0]}   |   {titles[1]}\n{est_txt}\n"
                            f"밝기(지금/학습): 위 {bright[0][0]:.0f}/{bright[0][1]:.0f}   그리퍼 {bright[1][0]:.0f}/{bright[1][1]:.0f}"
                            f"   겹치기 비율 {state['alpha']:.2f}")
        root.after(33, tick)

    root.after(300, tick)
    try:
        root.mainloop()
    finally:
        for c in cams:
            c.close()


if __name__ == "__main__":
    main()
