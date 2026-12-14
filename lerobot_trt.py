"""lerobot-record / lerobot-rollout 을 Diffusion UNet 만 TensorRT 로 바꿔서 실행한다.

  python lerobot_trt.py record  <lerobot-record 에 주던 인자 그대로>
  python lerobot_trt.py rollout <lerobot-rollout 에 주던 인자 그대로>
  python lerobot_trt.py replay  <lerobot-replay 에 주던 인자 그대로>   (관절 보정값 확인용)

환경변수 (선택)
  TRT_SCHEDULER  디노이징 스케줄러 (기본 DDIM, 학습 설정 그대로 쓰려면 DDPM)
  TRT_STEPS      디노이징 단계 수 (기본 10, DDPM 이면 100)
  TRT_ENGINE     엔진 파일 경로 (기본 <policy.path>/trt/unet_fp16.engine)
  TRT_ENCODER_FP16=1  이미지 인코더도 fp16 으로 (원본 해상도 모델에서 청크당 약 3 ms 단축)
  TRT_DISABLE=1  패치 없이 원래 PyTorch 로 실행 (비교용)
  JOINT_OFFSETS  관절 보정값 json (기본: 이 폴더의 joint_offsets.json 이 있으면 사용, "none" 이면 끔)
                 녹화 때 팔과 지금 팔의 캘리브레이션 차이를 보정한다. tune_offsets.py 로 만든다.
                 로봇에 보내는 명령 = 모델 출력 + 보정값,  모델이 보는 관절 상태 = 실제 읽은 값 - 보정값
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def install_patch():
    """DiffusionPolicy.from_pretrained 가 끝나면 UNet 을 TensorRT 로 교체하도록 끼워 넣는다."""
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    from trt_diffusion import ENGINE_DIR, enable_trt

    orig = DiffusionPolicy.from_pretrained.__func__

    def from_pretrained(cls, pretrained_name_or_path, *args, **kwargs):
        policy = orig(cls, pretrained_name_or_path, *args, **kwargs)
        engine = os.environ.get("TRT_ENGINE")
        if not engine:
            if not os.path.isdir(str(pretrained_name_or_path)):
                raise RuntimeError("policy.path 가 로컬 폴더가 아니면 TRT_ENGINE 으로 엔진 경로를 지정하세요")
            engine = os.path.join(str(pretrained_name_or_path), ENGINE_DIR, "unet_fp16.engine")
        if not os.path.isfile(engine):
            raise FileNotFoundError(f"엔진 없음: {engine}\n먼저: python trt_diffusion.py build {pretrained_name_or_path}")
        sched = os.environ.get("TRT_SCHEDULER", "DDIM")
        steps = int(os.environ.get("TRT_STEPS", "100" if sched.upper() == "DDPM" else "10"))
        enc16 = os.environ.get("TRT_ENCODER_FP16", "0") == "1"
        return enable_trt(policy, engine, scheduler=sched, steps=steps, encoder_fp16=enc16)

    DiffusionPolicy.from_pretrained = classmethod(from_pretrained)


HERE = os.path.dirname(os.path.abspath(__file__))


def load_offsets(path=None):
    """{"shoulder_pan": 1.5, ...} (°). 파일이 없으면 빈 dict."""
    import json

    path = path or os.environ.get("JOINT_OFFSETS") or os.path.join(HERE, "joint_offsets.json")
    if path.lower() == "none" or not os.path.isfile(path):
        return {}, None
    d = json.load(open(path, encoding="utf-8"))
    return {k: float(v) for k, v in d.items() if not k.startswith("_") and float(v) != 0.0}, path


def install_offsets(offsets):
    """SO 팔로워의 관측/명령에 관절 보정값을 끼워 넣는다 (모델·데이터 기준 = 로봇 기준 - 보정값)."""
    from lerobot.robots.so_follower.so_follower import SOFollower

    if not offsets or getattr(SOFollower, "_offsets_installed", False):
        return
    orig_obs, orig_send = SOFollower.get_observation, SOFollower.send_action

    def get_observation(self):
        obs = orig_obs(self)
        for m, c in offsets.items():
            if f"{m}.pos" in obs:
                obs[f"{m}.pos"] = obs[f"{m}.pos"] - c
        return obs

    def send_action(self, action):
        a = dict(action)
        for m, c in offsets.items():
            if f"{m}.pos" in a:
                a[f"{m}.pos"] = a[f"{m}.pos"] + c
        sent = orig_send(self, a)
        return {k: v - offsets.get(k[:-4], 0.0) if k.endswith(".pos") else v for k, v in sent.items()}

    SOFollower.get_observation, SOFollower.send_action = get_observation, send_action
    SOFollower._offsets_installed = True


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("record", "rollout", "replay"):
        sys.exit(__doc__)
    cmd = sys.argv.pop(1)
    offsets, path = load_offsets()
    if offsets:
        install_offsets(offsets)
        print(f"[joint_offsets] {os.path.basename(path)}: " + ", ".join(f"{k} {v:+.1f}°" for k, v in offsets.items()))
    if os.environ.get("TRT_DISABLE") != "1" and cmd != "replay":
        install_patch()
    if cmd == "replay":
        from lerobot.scripts.lerobot_replay import main as run
    elif cmd == "record":
        from lerobot.scripts.lerobot_record import main as run
    else:
        try:
            from lerobot.scripts.lerobot_rollout import main as run
        except ImportError:
            sys.exit("이 LeRobot 버전에는 lerobot-rollout 이 없습니다. record 를 쓰세요.")
    sys.argv[0] = f"lerobot-{cmd}"
    run()


if __name__ == "__main__":
    main()
