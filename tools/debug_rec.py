"""실행 중 모델이 본 화면(시점 보정 후)과 관절 상태·명령을 저장한다. 어디서 어긋나는지 나중에 보기 위한 기록.

  DEBUG_REC=1        이 폴더의 rec/<시각>/ 에 저장       DEBUG_REC=<폴더>   지정 폴더에 저장
  DEBUG_REC_EVERY=3  몇 스텝마다 화면을 저장할지 (기본 3 = 초당 10장). 관절 값은 매 스텝 저장

저장물: log.csv (step, 시각, state 6개, action 6개), <step>_<카메라>.jpg
"""
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def install():
    dest = os.environ.get("DEBUG_REC", "")
    if not dest or dest == "0":
        return None
    import cv2
    import numpy as np
    from lerobot.robots.so_follower.so_follower import SOFollower

    if getattr(SOFollower, "_debug_rec_installed", False):
        return None
    if dest == "1":
        dest = os.path.join(HERE, "rec", time.strftime("%m%d_%H%M%S"))
    os.makedirs(dest, exist_ok=True)
    every = max(1, int(os.environ.get("DEBUG_REC_EVERY") or 3))
    log = open(os.path.join(dest, "log.csv"), "w", encoding="utf-8", buffering=1)
    log.write("step,t," + ",".join(f"s_{m}" for m in MOTORS) + "," + ",".join(f"a_{m}" for m in MOTORS) + "\n")
    st = {"n": -1, "t0": None, "state": None}
    orig_obs, orig_send = SOFollower.get_observation, SOFollower.send_action

    def get_observation(self):
        obs = orig_obs(self)
        st["n"] += 1
        if st["t0"] is None:
            st["t0"] = time.perf_counter()
        st["t"] = time.perf_counter() - st["t0"]
        st["state"] = [float(obs.get(f"{m}.pos", float("nan"))) for m in MOTORS]
        if st["n"] % every == 0:
            for k, v in obs.items():
                if isinstance(v, np.ndarray) and v.ndim == 3:
                    cv2.imwrite(os.path.join(dest, f"{st['n']:05d}_{k}.jpg"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
        return obs

    def send_action(self, action):
        if st["state"] is not None:
            a = [float(action.get(f"{m}.pos", float("nan"))) for m in MOTORS]
            log.write(f"{st['n']},{st['t']:.4f}," + ",".join(f"{v:.3f}" for v in st["state"] + a) + "\n")
        return orig_send(self, action)

    SOFollower.get_observation, SOFollower.send_action = get_observation, send_action
    SOFollower._debug_rec_installed = True
    print(f"[debug_rec] 기록 저장: {dest} (화면은 {every} 스텝마다)")
    return dest
