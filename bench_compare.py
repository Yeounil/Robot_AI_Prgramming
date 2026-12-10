"""원본 LeRobot(PyTorch) 와 TensorRT 의 추론 속도를 로봇 없이 비교한다.

lerobot-record 가 매 프레임 하는 일(관측 → 전처리 → policy.select_action → 후처리)을
카메라 크기의 가짜 영상으로 그대로 반복하고, 30 fps 제어 루프에서 어떻게 되는지 계산한다.

  python bench_compare.py <pretrained_model 폴더> [--engine <unet_fp16.engine>] [--chunks 5]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trt_diffusion import ENGINE_DIR, enable_trt, set_scheduler  # noqa: E402

FPS = 30


def run(model_dir, engine, use_trt, scheduler, steps, chunks, enc16=False):
    from lerobot.common.control_utils import predict_action
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    policy = DiffusionPolicy.from_pretrained(model_dir).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=model_dir)
    if use_trt:
        enable_trt(policy, engine, scheduler=scheduler, steps=steps, encoder_fp16=enc16)
    else:
        set_scheduler(policy, scheduler, steps)
    cfg = policy.config
    n_act = cfg.n_action_steps
    rng = np.random.default_rng(0)
    cams = list(cfg.image_features)
    h, w = cfg.image_features[cams[0]].shape[1:]

    policy.reset()
    gen_ms, step_ms = [], []
    dev = torch.device("cuda")
    for i in range((chunks + 1) * n_act):  # 첫 청크는 워밍업으로 버림
        obs = {"observation.state": rng.standard_normal(6).astype(np.float32) * 20,
               **{c: rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for c in cams}}
        gen = len(policy._queues["action"]) == 0
        torch.cuda.synchronize()
        t = time.perf_counter()
        predict_action(obs, policy, dev, pre, post, use_amp=False, task="", robot_type="so101_follower")
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000
        if i >= n_act:
            (gen_ms if gen else step_ms).append(ms)
    mem = torch.cuda.max_memory_allocated() / 2**30
    del policy
    gen, step = float(np.mean(gen_ms)), float(np.mean(step_ms))
    period = 1000 / FPS
    # 동기식 30 fps 루프: 청크 생성 프레임만 period 를 넘길 수 있다
    chunk_wall = (n_act - 1) * max(period, step) + max(period, gen)
    return dict(gen=gen, gen_max=float(np.max(gen_ms)), step=step, stall=max(0.0, gen - period),
                hz=n_act / chunk_wall * 1000, mem=mem, n_act=n_act)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--engine", default=None)
    ap.add_argument("--chunks", type=int, default=5)
    a = ap.parse_args()
    engine = a.engine or os.path.join(a.model_dir, ENGINE_DIR, "unet_fp16.engine")
    configs = [
        ("LeRobot 원본 (PyTorch)", False, "DDPM", 100),
        ("LeRobot 원본 (PyTorch)", False, "DDIM", 10),
        ("TensorRT fp16", True, "DDPM", 100),
        ("TensorRT fp16", True, "DDIM", 10),
        ("TensorRT fp16 + 인코더 fp16", True, "DDIM", 10, True),
    ]
    print(f"GPU: {torch.cuda.get_device_name()} | torch {torch.__version__} | 30 fps 동기 루프 가정\n")
    rows = []
    for name, trt, sch, st, *enc in configs:
        r = run(a.model_dir, engine, trt, sch, st, a.chunks, bool(enc and enc[0]))
        rows.append((name, f"{sch} {st}", r))
        print(f"  측정 완료: {name:28s} {sch} {st:3d} → 청크 {r['gen']:7.1f} ms", flush=True)

    base = rows[0][2]["gen"]
    n_act = rows[0][2]["n_act"]
    print(f"\n{'구성':30s}{'디노이징':10s}{'청크 생성':>11s}{'(최대)':>9s}{'일반 스텝':>10s}"
          f"{'멈춤/청크':>10s}{'실제 제어':>10s}{'배속':>7s}{'GPU메모리':>10s}")
    for name, sch, r in rows:
        print(f"{name:30s}{sch:10s}{r['gen']:9.1f}ms{r['gen_max']:7.0f}ms{r['step']:8.1f}ms"
              f"{r['stall']:8.0f}ms{r['hz']:8.1f}Hz{base / r['gen']:6.1f}x{r['mem']:8.2f}GB")
    print(f"\n청크 생성 = {n_act} 프레임마다 1번 일어나는 추론(이미지 인코더 + 디노이징 루프). "
          f"일반 스텝 = 큐에서 행동만 꺼내는 프레임.\n멈춤/청크 = 청크 생성이 한 프레임(33.3 ms)을 넘겨 로봇이 멈추는 시간. "
          f"실제 제어 = 그 멈춤을 포함한 평균 제어 주기 (목표 30 Hz).")


if __name__ == "__main__":
    main()
