"""lerobot-record / lerobot-rollout 을 Diffusion UNet 만 TensorRT 로 바꿔서 실행한다.

  python lerobot_trt.py record  <lerobot-record 에 주던 인자 그대로>
  python lerobot_trt.py rollout <lerobot-rollout 에 주던 인자 그대로>

환경변수 (선택)
  TRT_SCHEDULER  디노이징 스케줄러 (기본 DDIM, 학습 설정 그대로 쓰려면 DDPM)
  TRT_STEPS      디노이징 단계 수 (기본 10, DDPM 이면 100)
  TRT_ENGINE     엔진 파일 경로 (기본 <policy.path>/trt/unet_fp16.engine)
  TRT_ENCODER_FP16=1  이미지 인코더도 fp16 으로 (원본 해상도 모델에서 청크당 약 3 ms 단축)
  TRT_DISABLE=1  패치 없이 원래 PyTorch 로 실행 (비교용)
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


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("record", "rollout"):
        sys.exit(__doc__)
    cmd = sys.argv.pop(1)
    if os.environ.get("TRT_DISABLE") != "1":
        install_patch()
    if cmd == "record":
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
