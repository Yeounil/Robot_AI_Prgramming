"""lerobot-record / lerobot-rollout 을 TensorRT 로 바꿔서 실행한다 (Diffusion: UNet, ACT: 신경망 전체, pi05: 엔진 3개).
세 모델이 같이 쓰는 실행기다. 같은 저장소의 diffusion/, pi05/, tools/ 폴더를 import 경로에 넣는다.

  python lerobot_trt.py record  <lerobot-record 에 주던 인자 그대로>
  python lerobot_trt.py rollout <lerobot-rollout 에 주던 인자 그대로>
  python lerobot_trt.py replay  <lerobot-replay 에 주던 인자 그대로>   (관절 보정값 확인용)

환경변수 (선택)
  TRT_SCHEDULER  디노이징 스케줄러 (기본 DDIM, 학습 설정 그대로 쓰려면 DDPM)
  TRT_STEPS      디노이징 단계 수 (기본 10, DDPM 이면 100)
  TRT_ENGINE     엔진 파일 경로 (기본 Diffusion: <policy.path>/trt/unet_fp16.engine, ACT: <policy.path>/trt/act_fp16.engine)
                 ACT 는 엔진이 없으면 경고만 하고 PyTorch 로 실행한다 (엔진: python common/trt_act.py build <policy.path>)
  TRT_ENCODER_FP16=1  이미지 인코더도 fp16 으로 (원본 해상도 모델에서 청크당 약 3 ms 단축)
  TRT_DISABLE=1  패치 없이 원래 PyTorch 로 실행 (비교용)
  ACT_SMOOTH=N   ACT 전용: 청크 안에서 N 프레임 이동평균(홀수, 예 5)으로 떨림 제거. temporal ensemble 과 달리
                 지난 계획을 끌고 가지 않아서, 놓친 뒤에도 다음 청크에서 바로 다시 계획한다
  VIEW_WARP      위 카메라 시점 보정 json (기본: tools/view_warp.json 이 있으면 사용, "none" 이면 끔).
                 tools/calib_view.py 로 만든다
  ASSIST=1       ACT 전용: 위 카메라에서 큐브를 찾아 계획한 잡는 자세를 그 큐브 쪽으로 고친다 (tools/assist.py)
  PI05_*         pi05 전용 (pi05/pi05_fast.py 머리말 참고): PI05_PRECISION, PI05_STEPS, PI05_TRT=0, PI05_FAST=0
                 엔진은 python pi05/trt_pi05.py build <policy.path> 로 만든다 (없는 부분은 PyTorch 로 실행)
  RECOVER=1      ACT 전용: 잡기를 놓치면 팔을 들어 위 카메라에 바구니가 보이게 하고 다시 추론 (tools/recover.py)
  DEBUG_REC=1    모델이 본 화면(시점 보정 후)·관절 상태·명령을 tools/rec/<시각>/ 에 저장 (tools/debug_rec.py)
  JOINT_OFFSETS  관절 보정값 json (기본: tools/joint_offsets.json 이 있으면 사용, "none" 이면 끔)
                 녹화 때 팔과 지금 팔의 캘리브레이션 차이를 보정한다. tools/tune_offsets.py 로 만든다.
                 로봇에 보내는 명령 = 모델 출력 + 보정값,  모델이 보는 관절 상태 = 실제 읽은 값 - 보정값
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # 저장소 최상위
for _d in ("tools", "pi05", "diffusion", "common"):                      # 나중에 넣은 것이 앞에 온다
    sys.path.insert(0, os.path.join(ROOT, _d))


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
            raise FileNotFoundError(f"엔진 없음: {engine}\n먼저: python diffusion/trt_diffusion.py build {pretrained_name_or_path}")
        sched = os.environ.get("TRT_SCHEDULER", "DDIM")
        steps = int(os.environ.get("TRT_STEPS", "100" if sched.upper() == "DDPM" else "10"))
        enc16 = os.environ.get("TRT_ENCODER_FP16", "0") == "1"
        return enable_trt(policy, engine, scheduler=sched, steps=steps, encoder_fp16=enc16)

    DiffusionPolicy.from_pretrained = classmethod(from_pretrained)


def install_act_patch():
    """ACTPolicy.from_pretrained 가 끝나면 policy.model 을 TensorRT 엔진으로 교체하도록 끼워 넣는다.

    predict_action_chunk / select_action 은 건드리지 않으므로 행동 큐(n_action_steps), temporal ensemble,
    install_act_smooth 는 그대로 동작한다. 엔진이 없으면 경고만 하고 PyTorch 그대로 둔다.
    """
    from lerobot.policies.act.modeling_act import ACTPolicy

    from trt_act import ENGINE_DIR, enable_trt

    if getattr(ACTPolicy, "_trt_installed", False):
        return
    orig = ACTPolicy.from_pretrained.__func__

    def from_pretrained(cls, pretrained_name_or_path, *args, **kwargs):
        policy = orig(cls, pretrained_name_or_path, *args, **kwargs)
        model_dir = str(pretrained_name_or_path)
        engine = os.environ.get("TRT_ENGINE") or os.path.join(model_dir, ENGINE_DIR, "act_fp16.engine")
        if not os.path.isfile(engine):
            print(f"[trt_act] 경고: 엔진 없음 ({engine}) → PyTorch 로 실행합니다. 엔진 만들기: python common/trt_act.py build {model_dir}")
            return policy
        if not str(next(policy.parameters()).device).startswith("cuda"):
            print("[trt_act] 경고: policy.device 가 cuda 가 아님 → PyTorch 로 실행합니다")
            return policy
        try:
            return enable_trt(policy, engine, model_dir=model_dir if os.path.isdir(model_dir) else None)
        except RuntimeError as e:  # 다른 GPU/TensorRT 에서 만든 엔진, 다시 학습한 가중치와 안 맞는 엔진 등
            print(f"[trt_act] 경고: 엔진을 쓸 수 없음 → PyTorch 로 실행합니다\n  {e}")
            return policy

    ACTPolicy.from_pretrained = classmethod(from_pretrained)
    ACTPolicy._trt_installed = True


def install_act_smooth(window):
    """ACTPolicy.predict_action_chunk 출력(B, T, D)을 시간축으로 이동평균한다. 가장자리는 끝값을 이어 붙여 길이 유지."""
    import torch.nn.functional as F
    from lerobot.policies.act.modeling_act import ACTPolicy

    if window < 2 or getattr(ACTPolicy, "_smooth_installed", False):
        return
    window |= 1
    orig = ACTPolicy.predict_action_chunk

    def predict_action_chunk(self, batch):
        a = orig(self, batch).transpose(1, 2)  # (B, D, T)
        a = F.avg_pool1d(F.pad(a, (window // 2, window // 2), mode="replicate"), window, stride=1)
        return a.transpose(1, 2)

    ACTPolicy.predict_action_chunk = predict_action_chunk
    ACTPolicy._smooth_installed = True
    print(f"[act_smooth] 청크 내 {window} 프레임 이동평균")


def policy_type():
    """--policy.path 로 준 모델 폴더의 config.json 에서 정책 종류를 읽는다 (없으면 "")."""
    import json

    for a in sys.argv:
        if a.startswith("--policy.path="):
            try:
                with open(os.path.join(a.split("=", 1)[1], "config.json"), encoding="utf-8") as f:
                    return json.load(f).get("type", "")
            except OSError:
                return ""
    return ""


def load_offsets(path=None):
    """{"shoulder_pan": 1.5, ...} (°). 파일이 없으면 빈 dict."""
    import json

    path = path or os.environ.get("JOINT_OFFSETS") or os.path.join(ROOT, "tools", "joint_offsets.json")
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
    is_pi05 = cmd != "replay" and policy_type() == "pi05"
    if is_pi05:
        import pi05_fast

        pi05_fast.use_tf55()     # pi05 는 transformers 5.4~5.5 가 필요하다 (다른 import 보다 먼저)
    offsets, path = load_offsets()
    if offsets:
        install_offsets(offsets)
        print(f"[joint_offsets] {os.path.basename(path)}: " + ", ".join(f"{k} {v:+.1f}°" for k, v in offsets.items()))
    if cmd != "replay":
        import view_warp

        view_warp.install()      # view_warp.json 이 있으면 위 카메라 영상을 학습 시점으로 변환 (VIEW_WARP=none 으로 끔)
        import debug_rec

        debug_rec.install()      # DEBUG_REC=1 이면 모델이 본 화면·관절 상태·명령을 tools/rec/ 에 저장
        import recover

        recover.install()        # RECOVER=1 이면 놓쳤을 때 팔을 들고 다시 추론 (기록보다 나중에 끼워야 바뀐 명령이 기록된다)
        recover.install_return() # 끝나고 원위치로 갈 때 먼저 팔을 든다 (바구니에 걸리지 않게)
    if cmd != "replay" and int(os.environ.get("ACT_SMOOTH") or 0) > 1:
        install_act_smooth(int(os.environ["ACT_SMOOTH"]))
    if os.environ.get("TRT_DISABLE") != "1" and cmd != "replay":
        install_patch()
        install_act_patch()
    if is_pi05:
        pi05_fast.install()      # 저메모리 로딩 + 반정밀도 + 가벼운 추론 경로 + TensorRT 엔진 3개 (pi05/pi05_fast.py)
    if cmd != "replay":
        import assist

        assist.install()         # ASSIST=1 이면 위 카메라에서 찾은 큐브 쪽으로 ACT 의 잡는 자세를 끌어당긴다 (맨 마지막에 끼운다)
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
