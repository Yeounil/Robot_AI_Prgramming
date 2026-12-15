"""위 카메라 시점 보정값 만들기 (view_warp.json). 카메라를 옮겼으면 다시 해야 한다.

  python calib_view.py all --episode 40        # ⚠ 로봇이 움직인다. 아래 두 단계를 한 번에 (권장)

  1) 팔 층   record + fit : 녹화 에피소드를 재생하며 위 카메라를 찍고, 녹화 영상과 보라색 팔 영역이 겹치도록 맞춘다.
  2) 바닥 층 cubes        : 녹화 에피소드의 잡기 자세마다 팔을 멈추고 그리퍼 사이에 큐브를 놓게 한 뒤(= 녹화 때 실제 자리),
                            그 큐브가 녹화 시작 화면의 큐브 위치로 가도록 맞춘다.
왜 두 층인가: 카메라 위치가 녹화 때와 다르면 높이가 있는 팔과 바닥의 큐브가 화면에서 서로 다르게 옮겨진다(시차).
변환 하나로는 둘을 함께 맞출 수 없어서 view_warp.py 가 팔 영역과 나머지를 따로 변환해 합친다.
카메라는 대충 놓으면 된다: 팔 받침이 화면 아래 가운데, 바구니와 종이가 화면 안에 다 들어오게. 그 뒤로는 건드리지 않는다.
끝나면 큐브는 녹화 때의 실제 자리에 있다. 이후에는 align_camera.py 의 노란 원에 큐브를 놓으면 실제 위치도 맞는다.

  python calib_view.py record|fit|cubes|cubes-fit --episode 40    # 단계별로 따로
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W, H = 640, 480
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TOP_KEY = "observation.images.wrist"     # 데이터에서 위 카메라 이름 (이름이 바뀌어 녹화됨)


def arm_mask(bgr):
    """보라색 팔 영역. 팔은 검은 모터로 끊겨 보이므로 가까운 조각끼리 묶고, 가장 큰 묶음만 남긴다 (모니터 불빛 등 제거)."""
    m = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (118, 70, 40), (150, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((25, 25), np.uint8)))
    if n <= 1:
        return np.zeros_like(m)
    area = [int((m[lab == i] > 0).sum()) for i in range(1, n)]
    return np.where(lab == 1 + int(np.argmax(area)), m, 0).astype(np.uint8)


def episode_frames(root, episode, wanted):
    """데이터셋 에피소드의 위 카메라 프레임들 {번호: BGR}."""
    import av

    epm = pd.concat(pd.read_parquet(f) for f in glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")))
    m = epm.set_index("episode_index").loc[episode]
    ci, fi = int(m[f"videos/{TOP_KEY}/chunk_index"]), int(m[f"videos/{TOP_KEY}/file_index"])
    t0 = float(m[f"videos/{TOP_KEY}/from_timestamp"])
    wanted = sorted(set(int(w) for w in wanted if w >= 0))
    out = {}
    with av.open(os.path.join(root, "videos", TOP_KEY, f"chunk-{ci:03d}", f"file-{fi:03d}.mp4")) as c:
        st = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 1.0) / st.time_base), stream=st, backward=True)
        for fr in c.decode(st):
            k = int(round((float(fr.pts * st.time_base) - t0) * 30))
            if k in wanted and k not in out:
                out[k] = cv2.resize(fr.to_ndarray(format="bgr24"), (W, H))
            if k > wanted[-1]:
                break
    return out


def load_actions(root, episode):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet"))))
    d = df[df.episode_index == episode].sort_values("frame_index")
    return np.stack(d["action"].values).astype(np.float64)


def record(args):
    from align_camera import Cam
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    act = load_actions(args.dataset_root, args.episode)
    out = os.path.join(HERE, "calib", f"ep{args.episode}")
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*.jpg")):
        os.remove(f)
    cam = Cam(args.top)
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
    robot.connect()

    def send(a):
        robot.send_action({f"{m}.pos": float(a[i]) for i, m in enumerate(MOTORS)})

    def present():
        o = robot.get_observation()
        return np.array([o[f"{m}.pos"] for m in MOTORS])

    def move_to(target, secs):
        start = present()
        n = max(1, int(secs * 30))
        for k in range(1, n + 1):
            t0 = time.perf_counter()
            send(start + (np.asarray(target) - start) * (k / n))
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))

    try:
        print(f"에피소드 {args.episode} ({len(act)} 프레임, {len(act) / 30:.0f}초) 재생하며 위 카메라 #{args.top} 촬영. Ctrl+C 로 중단")
        move_to(act[0], 3.0)
        time.sleep(0.5)
        n = 0
        for t in range(len(act)):
            t0 = time.perf_counter()
            send(act[t])
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))
            if t % args.step == 0:
                f = cam.read()
                if f is not None:
                    cv2.imwrite(os.path.join(out, f"{t:05d}.jpg"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    n += 1
        print(f"{n} 장 저장: {out}\n다음: python calib_view.py fit --episode {args.episode}")
    except KeyboardInterrupt:
        print("\n중단")
    finally:
        try:
            move_to(act[0], 3.0)
            time.sleep(0.5)
        finally:
            robot.disconnect()
            cam.close()


# ---------- fit ----------
S = 320.0     # 좌표 정규화 (매개변수 크기를 비슷하게)
T = np.array([[1 / S, 0, -W / 2 / S], [0, 1 / S, -H / 2 / S], [0, 0, 1]])
TI = np.linalg.inv(T)


def to_h(p):
    p = np.asarray(p, dtype=np.float64)
    if len(p) == 4:      # 닮음: 회전·배율·이동
        a, b, tx, ty = p
        hn = np.array([[1 + a, -b, tx], [b, 1 + a, ty], [0, 0, 1]])
    elif len(p) == 6:    # 아핀
        hn = np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [0, 0, 1]])
    else:                # 호모그래피
        hn = np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [p[6], p[7], 1]])
    return TI @ hn @ T


def from_h(m, n):
    hn = T @ m @ TI
    hn = hn / hn[2, 2]
    if n == 6:
        return [hn[0, 0] - 1, hn[0, 1], hn[0, 2], hn[1, 0], hn[1, 1] - 1, hn[1, 2]]
    return [hn[0, 0] - 1, hn[0, 1], hn[0, 2], hn[1, 0], hn[1, 1] - 1, hn[1, 2], hn[2, 0], hn[2, 1]]


def warp_pts(m, pts):
    q = np.c_[pts, np.ones(len(pts))] @ m.T
    return q[:, :2] / q[:, 2:3]


def lookup(dt, pts, clip=60.0):
    """점들의 '상대 팔 영역까지 거리' 평균. 화면 밖으로 나간 점은 비교할 수 없으므로 뺀다 (절반 넘게 나가면 벌점)."""
    inb = (pts[:, 0] >= 0) & (pts[:, 0] <= W - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= H - 1)
    if inb.sum() < len(pts) * 0.5:
        return clip
    q = pts[inb].astype(np.float32)
    d = cv2.remap(dt, q[:, 0].reshape(-1, 1), q[:, 1].reshape(-1, 1), cv2.INTER_LINEAR)
    return float(np.minimum(d, clip).mean())


def prep(mask, rng, npts=500):
    dt = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(mask)
    sel = rng.choice(len(xs), min(npts, len(xs)), replace=False)
    return dt, np.c_[xs[sel], ys[sel]].astype(np.float64)


def cost_h(m, pairs):
    try:
        mi = np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return 1e3
    c = 0.0
    for (dl, pl), (dt_, pt) in pairs:
        c += lookup(dt_, warp_pts(m, pl)) + lookup(dl, warp_pts(mi, pt))
    return c / (2 * len(pairs))


def iou(m, live_masks, train_masks):
    v = []
    for a, b in zip(live_masks, train_masks):
        a = cv2.warpPerspective(a, m, (W, H), flags=cv2.INTER_NEAREST) > 0
        b = b > 0
        v.append((a & b).sum() / max(1, (a | b).sum()))
    return float(np.mean(v))


def solve(live, train, verbose=True):
    """live/train: {프레임: BGR} (같은 키). 반환 (H 지금→학습, 보고서 dict)."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(0)
    keys = sorted(live)
    lm = [arm_mask(live[k]) for k in keys]
    tm = [arm_mask(train[k]) for k in keys]
    ok = [i for i in range(len(keys)) if (lm[i] > 0).sum() > 2000 and (tm[i] > 0).sum() > 2000]
    lm, tm = [lm[i] for i in ok], [tm[i] for i in ok]
    pairs = [(prep(a, rng), prep(b, rng)) for a, b in zip(lm, tm)]
    eye = np.eye(3)
    rep = {"frames": len(pairs), "cost_before": float(cost_h(eye, pairs)), "iou_before": iou(eye, lm, tm)}
    opt = dict(method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxiter": 4000})
    r4 = minimize(lambda p: cost_h(to_h(p), pairs), np.zeros(4), **opt)
    m4 = to_h(r4.x)
    r6 = minimize(lambda p: cost_h(to_h(p), pairs), from_h(m4, 6), **opt)
    m6 = to_h(r6.x)
    r6 = minimize(lambda p: cost_h(to_h(p), pairs), r6.x, **opt)      # Powell 은 한 번 더 돌리면 조금 더 내려간다
    m6 = to_h(r6.x)
    r8 = minimize(lambda p: cost_h(to_h(p), pairs), from_h(m6, 8), **opt)
    r8 = minimize(lambda p: cost_h(to_h(p), pairs), r8.x, **opt)
    m8 = to_h(r8.x)
    rep.update(cost_similarity=float(r4.fun), cost_affine=float(r6.fun), cost_homography=float(r8.fun))
    a, b = r4.x[0], r4.x[1]
    rep.update(scale=float(np.hypot(1 + a, b)), rotation_deg=float(np.degrees(np.arctan2(b, 1 + a))),
               shift_px=[float(v) for v in (warp_pts(m4, np.array([[W / 2, H / 2]]))[0] - [W / 2, H / 2])])
    # 호모그래피가 아핀보다 뚜렷이 낫지 않으면 아핀 (원근 항은 점이 적을 때 바깥쪽을 크게 왜곡할 수 있다)
    best, kind = (m8, "homography") if r8.fun < r6.fun * 0.93 else (m6, "affine")
    if r6.fun > r4.fun * 0.93 and kind == "affine":
        best, kind = m4, "similarity"
    rep.update(model=kind, cost_after=float(cost_h(best, pairs)), iou_after=iou(best, lm, tm))
    if verbose:
        print(f"  프레임 {rep['frames']}장 | 팔 겹침(IoU) {rep['iou_before']:.2f} → {rep['iou_after']:.2f} | "
              f"팔 영역 평균 어긋남 {rep['cost_before']:.1f}px → {rep['cost_after']:.1f}px ({kind})")
    return best, rep


def fit(args):
    d = os.path.join(HERE, "calib", f"ep{args.episode}")
    files = sorted(glob.glob(os.path.join(d, "*.jpg")))
    if len(files) < 10:
        sys.exit(f"촬영 프레임 없음: {d}\n먼저: python calib_view.py record --episode {args.episode}")
    live = {int(os.path.basename(f)[:5]): cv2.imread(f) for f in files}
    live = {k: v for k, v in live.items() if k >= 15}       # 출발 직후는 팔이 따라오는 중
    keys = sorted(live)[::max(1, len(live) // args.max_frames)]
    best = None
    for shift in args.shifts:      # 촬영 프레임 t 가 녹화 프레임 t+shift 와 같은 순간 (카메라·모터 지연 차이)
        tr = episode_frames(args.dataset_root, args.episode, [k + shift for k in keys])
        ks = [k for k in keys if k + shift in tr]
        print(f"시간 차 {shift:+d} 프레임:")
        m, rep = solve({k: live[k] for k in ks}, {k: tr[k + shift] for k in ks})
        if best is None or rep["cost_after"] < best[1]["cost_after"]:
            best = (m, rep, shift, ks, tr)
    m, rep, shift, ks, tr = best
    print(f"\n선택: 시간 차 {shift:+d}, {rep['model']}")
    print(f"  카메라 차이(대략): 배율 {rep['scale']:.3f}, 회전 {rep['rotation_deg']:+.1f}°, 화면 중심 이동 "
          f"({rep['shift_px'][0]:+.0f}, {rep['shift_px'][1]:+.0f}) px")
    print(f"  팔 겹침(IoU) {rep['iou_before']:.2f} → {rep['iou_after']:.2f},  평균 어긋남 {rep['cost_before']:.1f}px → {rep['cost_after']:.1f}px")
    out = json.load(open(args.out, encoding="utf-8")) if os.path.isfile(args.out) else {}
    out.update({"H_arm": m.tolist(), "top_index": args.top, "episode": args.episode, "arm_fit": {"time_shift": shift, **rep}})
    out.setdefault("H", m.tolist())        # 바닥 층(cubes)을 아직 안 구했으면 임시로 같은 값
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print("저장 (팔 층 H_arm):", args.out, "\n다음: python calib_view.py cubes --episode", args.episode, " (바닥 층)")
    for k in ks[:: max(1, len(ks) // 4)][:4]:      # 확인용 그림: 위 = 보정 전, 아래 = 보정 후 (초록 = 녹화 때 팔 윤곽)
        edge = cv2.Canny(arm_mask(tr[k + shift]), 50, 150) > 0
        a, b = live[k].copy(), cv2.warpPerspective(live[k], m, (W, H), borderMode=cv2.BORDER_REPLICATE)
        for im in (a, b):
            im[cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 255, 0)
        cv2.imwrite(os.path.join(HERE, "calib", f"check_{k:05d}.png"), np.vstack([a, b]))
    print("확인 그림:", os.path.join(HERE, "calib", "check_*.png"), "(위 = 보정 전, 아래 = 보정 후, 초록 = 녹화 때 팔)")

# ---------- cubes: 테이블 면 기준 보정 ----------
def find_cubes(bgr):
    """색 큐브 중심 [(x, y), ...] (보라색 팔·나무 책상·흰 바구니 제외)."""
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = h[..., 0], h[..., 1], h[..., 2]
    m = ((sat > 120) & (val > 90) & ~((hue >= 116) & (hue <= 152))).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        a, w, hh = st[i, 4], st[i, 2], st[i, 3]
        if 150 <= a <= 1200 and 0.6 < w / hh < 1.6 and a > 0.55 * w * hh:
            out.append((float(cen[i][0]), float(cen[i][1])))
    return out


def fit_similarity(src, dst):
    """src→dst 닮음 변환(회전·배율·이동) 최소제곱. 3x3."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    a = np.zeros((2 * len(src), 4)); b = dst.reshape(-1)
    a[0::2] = np.c_[src[:, 0], -src[:, 1], np.ones(len(src)), np.zeros(len(src))]
    a[1::2] = np.c_[src[:, 1], src[:, 0], np.zeros(len(src)), np.ones(len(src))]
    p, q, tx, ty = np.linalg.lstsq(a, b, rcond=None)[0]
    return np.array([[p, -q, tx], [q, p, ty], [0, 0, 1.0]])


def cubes_fit(args, live_bgr=None):
    """녹화 때 실제 자리에 놓인 큐브(지금 화면)와 녹화 영상 시작 화면의 큐브를 짝지어 테이블 면 변환을 구한다."""
    d = os.path.join(HERE, "calib")
    if live_bgr is None:
        live_bgr = cv2.imread(os.path.join(d, f"cubes_live_ep{args.episode}.jpg"))
        if live_bgr is None:
            sys.exit(f"촬영 없음. 먼저: python calib_view.py cubes --episode {args.episode}")
    train = episode_frames(args.dataset_root, args.episode, [5])[5]
    lc, tc = np.array(find_cubes(live_bgr)), np.array(find_cubes(train))
    print(f"큐브 찾음: 지금 화면 {len(lc)}개, 녹화 화면 {len(tc)}개")
    if len(lc) < 3 or len(tc) < 3:
        sys.exit("큐브를 3개 이상 찾지 못했습니다. calib/cubes_live_*.jpg 를 확인하세요.")
    import view_warp
    d0 = view_warp.load_dict(args.out)[0] or {}       # 짝짓기용 초기값: 방금 구한 팔 층이 있으면 그것 (카메라를 옮긴 뒤의 옛 H 는 못 믿는다)
    m0 = np.array(d0.get("H_arm") or d0.get("H") or np.eye(3).tolist(), dtype=np.float64)
    w = warp_pts(m0, lc)                       # 지금 보정으로 옮긴 위치 → 가장 가까운 녹화 큐브와 짝
    pairs, used = [], set()
    for i in np.argsort([np.min(np.linalg.norm(tc - x, axis=1)) for x in w]):
        j = int(np.argmin([np.linalg.norm(tc[k] - w[i]) if k not in used else 1e9 for k in range(len(tc))]))
        if j not in used and np.linalg.norm(tc[j] - w[i]) < 80:
            used.add(j); pairs.append((i, j))
    src, dst = lc[[i for i, _ in pairs]], tc[[j for _, j in pairs]]
    before = np.linalg.norm(warp_pts(m0, src) - dst, axis=1)
    m = fit_similarity(src, dst)
    after = np.linalg.norm(warp_pts(m, src) - dst, axis=1)
    print(f"짝 {len(pairs)}쌍 | 지금 보정에서 큐브 어긋남(px): {before.round(1)} 평균 {before.mean():.1f}")
    print(f"           테이블 면 기준으로 다시 맞춘 뒤(px): {after.round(1)} 평균 {after.mean():.1f}")
    print(f"  배율 {np.hypot(m[0, 0], m[1, 0]):.3f}, 회전 {np.degrees(np.arctan2(m[1, 0], m[0, 0])):+.1f}°")
    if os.path.isfile(args.out):
        import shutil
        shutil.copy(args.out, os.path.join(d, "view_warp_before_cubes.json"))
    out = json.load(open(args.out, encoding="utf-8")) if os.path.isfile(args.out) else {}
    out.update({"H": m.tolist(), "top_index": args.top, "episode": args.episode,
                "table_fit": {"cube_error_before_px": float(before.mean()), "cube_error_after_px": float(after.mean()), "pairs": len(pairs)}})
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    if "H_arm" not in out:
        print("⚠ 팔 층(H_arm)이 없습니다. python calib_view.py record / fit 을 하면 팔도 따로 맞춥니다.")
    print("저장:", args.out, "(이전 값: calib/view_warp_before_cubes.json)")
    chk = np.hstack([view_warp.make(args.out)(live_bgr, rgb=False), train])
    cv2.imwrite(os.path.join(d, "check_cubes.png"), chk)
    print("확인 그림:", os.path.join(d, "check_cubes.png"), "(왼쪽 = 보정한 지금 화면, 오른쪽 = 녹화 시작 화면)")


def cubes(args):
    """⚠ 로봇이 움직인다. 녹화 에피소드의 잡기 자세마다 멈추면 그리퍼 사이에 큐브를 놓는다. 큐브는 잡지 않고 두고 물러난다."""
    from align_camera import Cam
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from tune_offsets import grasp_events

    act = load_actions(args.dataset_root, args.episode)
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(args.dataset_root, "data", "*", "*.parquet"))))
    st = np.stack(df[df.episode_index == args.episode].sort_values("frame_index")["observation.state"].values).astype(np.float64)
    events = grasp_events(act, st)
    print(f"에피소드 {args.episode}: 잡기 순간 {events}. 바구니는 치우고, 그 자리에 흰 종이를 한 장 깔아 둔다 (큐브가 잘 보이게).")
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id))
    robot.connect()

    def send(a, grip=None):
        a = np.array(a, dtype=np.float64)
        if grip is not None:
            a[5] = grip
        robot.send_action({f"{m}.pos": float(a[i]) for i, m in enumerate(MOTORS)})

    def present():
        o = robot.get_observation()
        return np.array([o[f"{m}.pos"] for m in MOTORS])

    def move_to(target, secs, grip=None):
        start = present()
        n = max(1, int(secs * 30))
        for k in range(1, n + 1):
            t0 = time.perf_counter()
            send(start + (np.asarray(target) - start) * (k / n), grip)
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))

    def play(frames, grip):
        for t in frames:
            t0 = time.perf_counter()
            send(act[t], grip)
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))

    def go_high(target, grip=None):
        """낮게 가로지르지 않는다: 제자리에서 위로 든 뒤 → 높은 채로 좌우만 돌리고 → 위에서 내려간다."""
        from recover import UP

        p = present()
        up = p.copy()
        for j, v in UP.items():
            up[j] = v
        move_to(up, 1.5, grip)
        turn = up.copy()
        turn[0], turn[4] = target[0], target[4]
        move_to(turn, 1.0, grip)
        move_to(target, 2.0, grip)

    done = 0
    try:
        for i, tg in enumerate(events):
            open_g = float(act[max(0, tg - 30):tg + 1, 5].max())
            t0 = max(0, tg - 45)                       # 녹화된 접근 경로의 마지막 1.5초
            hover = act[t0].copy()
            go_high(hover, open_g)
            play(range(t0, tg + 1), open_g)
            try:
                ans = input(f"[{i + 1}/{len(events)}] 그리퍼 사이 한가운데, 바닥에 큐브를 놓고 Enter (건너뛰기 s, 중단 q): ").strip().lower()
            except EOFError:
                ans = "q"
            if ans == "q":
                break
            done += ans != "s"
            play(range(tg, t0 - 1, -1), open_g)        # 같은 길로 물러난다 (큐브는 그대로)
        go_high(act[0])                                # 위로 든 뒤 원위치 (놓아 둔 큐브·바구니를 건드리지 않게)
        time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n중단")
        go_high(act[0])
    finally:
        robot.disconnect()
    if done < 3:
        print("큐브가 3개 미만이라 계산하지 않습니다.")
        return
    cam = Cam(args.top)
    time.sleep(1.5)
    f = cam.read()
    cam.close()
    live = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.join(HERE, "calib"), exist_ok=True)
    cv2.imwrite(os.path.join(HERE, "calib", f"cubes_live_ep{args.episode}.jpg"), live, [cv2.IMWRITE_JPEG_QUALITY, 97])
    cubes_fit(args, live)
    print("\n보정 끝. 이제 바구니를 제자리에 놓고 큐브를 넣으세요 (align_camera.py 의 윤곽선 참고).")


def run_all(args):
    """카메라를 옮겼거나 처음일 때: 팔 층 → 바닥 층을 한 번에. ⚠ 로봇이 움직인다."""
    print("=== 1/2 팔 층: 녹화 에피소드를 재생하며 촬영 (약 35초). 바구니와 큐브를 모두 치우세요 (팔만 찍습니다) ===")
    if input("준비되면 Enter (그만두려면 q): ").strip().lower() == "q":
        return
    record(args)
    if len(glob.glob(os.path.join(HERE, "calib", f"ep{args.episode}", "*.jpg"))) < 10:
        sys.exit("촬영이 중단되어 보정값은 그대로 둡니다.")
    if os.path.isfile(args.out):          # 촬영이 끝난 뒤에야 옛 값을 치운다 (중간에 그만두면 옛 값이 남는다)
        os.makedirs(os.path.join(HERE, "calib"), exist_ok=True)
        os.replace(args.out, os.path.join(HERE, "calib", "view_warp_prev.json"))
    fit(args)
    print("\n=== 2/2 바닥 층: 바구니 없이, 흰 종이를 깔고 진행합니다. 팔이 멈출 때마다 그리퍼 사이에 큐브를 놓습니다 ===")
    cubes(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "record", "fit", "cubes", "cubes-fit"])
    ap.add_argument("--episode", type=int, default=40)
    ap.add_argument("--dataset-root", default=os.path.join(HERE, "..", "datasets", "final_cube_act"))
    ap.add_argument("--top", type=int, default=0, help="위 카메라 번호")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--id", default="my_follower")
    ap.add_argument("--step", type=int, default=5, help="record: 몇 프레임마다 한 장 찍을지")
    ap.add_argument("--max-frames", type=int, default=60, help="fit: 계산에 쓸 최대 프레임 수")
    ap.add_argument("--shifts", type=int, nargs="+", default=[0, 3, 6])
    ap.add_argument("--out", default=os.path.join(HERE, "view_warp.json"))
    args = ap.parse_args()
    {"all": run_all, "record": record, "fit": fit, "cubes": cubes, "cubes-fit": cubes_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
