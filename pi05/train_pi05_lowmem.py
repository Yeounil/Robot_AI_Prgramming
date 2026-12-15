"""lerobot-train 을 시스템 메모리(RAM) 한도가 작은 서버에서 돌리기 위한 래퍼. 인자는 lerobot-train 과 같다.

  python train_pi05_lowmem.py --dataset.repo_id=... --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base ...

LeRobot 소스는 고치지 않는다. LeRobot 함수 3개를 아래 함수로 바꿔 끼운 뒤 원래 lerobot-train 의 main() 을 그대로 부른다.

왜 필요한가: 학습 서버는 GPU 35GB 를 쓸 수 있었지만 프로세스의 RAM 한도(cgroup)가 10GB 였다. pi05 는 36억 파라미터라
float32 로 14.5GB 이고, LeRobot 은 CPU 에서 모델을 만든 뒤 가중치 파일을 CPU 로 한 벌 더 읽어 복사하므로 순간 RAM 이
약 30GB 가 된다. 그래서 "Creating policy" 단계에서 프로세스가 강제 종료(Killed)되었다. 체크포인트 저장도 모델과
옵티마이저 상태를 CPU 로 모은 뒤 쓰기 때문에 같은 문제가 생긴다.

바꿔 끼우는 것
  1) PI05Policy.from_pretrained        모델을 만드는 동안만 torch 기본 장치를 cuda 로 바꾸고 safetensors.load_file 이
                                       device="cuda" 로 읽게 한다. 파라미터가 처음부터 GPU 에 생기고 파일 내용도 GPU 로
                                       바로 들어가므로, 모델 전체의 CPU 사본이 생기지 않는다. 끝나면 두 설정을 되돌린다.
  2) save_model_as_safetensor          stream_save 로 바꾼다. 헤더(이름·형식·모양·위치)를 먼저 계산해 쓰고, 텐서를 하나씩
                                       CPU 로 옮겨 이어 쓴 뒤 바로 버린다. RAM 은 가장 큰 텐서 하나(단어 표, 약 1GB)만큼 쓴다.
                                       만들어지는 파일은 원래 함수와 같은 safetensors 형식이다.
  3) save_optimizer_state              아무것도 하지 않는다. AdamW 상태는 모델의 약 2배 크기라 저장하지 않는다.
                                       대신 --resume 이어 학습은 안 된다 (추론용 pretrained_model/ 은 정상 저장된다).

GPU 메모리(35GB)는 이 파일이 아니라 학습 인자로 맞췄다: --batch_size=8 --policy.gradient_checkpointing=true
--policy.freeze_vision_encoder=true, 환경변수 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (배치 32 는 메모리 부족).
"""
import gc
import json
import struct
import sys

import torch

DT = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16", torch.float64: "F64", torch.int64: "I64",
      torch.int32: "I32", torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL"}
RAW = {torch.bfloat16: torch.int16}      # numpy 에 없는 형식은 같은 크기의 정수로 바꿔서 바이트를 꺼낸다


def stream_save(model, filename, metadata=None):
    """safetensors.torch.save_model 과 같은 파일을, 텐서를 하나씩 CPU 로 옮겨 가며 쓴다."""
    from safetensors.torch import _remove_duplicate_names

    sd = model.state_dict()
    meta = dict(metadata or {})
    for kept, removed in _remove_duplicate_names(sd).items():      # 같은 메모리를 가리키는 이름(묶인 가중치)은 한 번만
        for name in removed:
            meta[name] = kept
            del sd[name]
    meta["format"] = "pt"
    names = sorted(sd, key=lambda k: (-sd[k].element_size(), k))
    header, off = {"__metadata__": meta}, 0
    for k in names:
        n = sd[k].numel() * sd[k].element_size()
        header[k] = {"dtype": DT[sd[k].dtype], "shape": list(sd[k].shape), "data_offsets": [off, off + n]}
        off += n
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(filename, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in names:
            t = sd[k].detach().contiguous().cpu()
            f.write(t.view(RAW.get(t.dtype, t.dtype)).numpy().tobytes())
            del t


def install():
    import safetensors.torch as st

    import lerobot.common.train_utils as tu
    import lerobot.policies.pretrained as pre
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    pre.save_model_as_safetensor = stream_save
    tu.save_optimizer_state = lambda *a, **k: None
    orig_from, orig_load = PI05Policy.from_pretrained.__func__, st.load_file

    def from_pretrained(cls, *args, **kwargs):
        if not torch.cuda.is_available():
            return orig_from(cls, *args, **kwargs)
        st.load_file = lambda f, device="cpu": orig_load(f, device="cuda")
        torch.set_default_device("cuda")
        try:
            print("[lowmem] 모델을 GPU 위에서 만들고 가중치도 GPU 로 바로 읽습니다")
            policy = orig_from(cls, *args, **kwargs)
        finally:
            torch.set_default_device("cpu")
            st.load_file = orig_load
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[lowmem] 모델 준비 끝. GPU 메모리 {torch.cuda.memory_allocated() / 2**30:.1f} GB")
        return policy

    PI05Policy.from_pretrained = classmethod(from_pretrained)


if __name__ == "__main__":
    install()
    from lerobot.scripts.lerobot_train import main

    sys.argv[0] = "lerobot-train"
    main()
