"""LeRobot Diffusion Policy 의 UNet 을 TensorRT 엔진으로 바꿔 추론을 빠르게 하는 도구.

- 청크 하나를 만들 때 UNet 을 디노이징 단계 수(DDPM 100 / DDIM 10)만큼 반복 호출하는데,
  이게 추론 시간의 거의 전부라서 UNet 만 TensorRT 로 바꾼다. 이미지 인코더(청크당 1번, 수 ms)는 PyTorch 그대로.
- 엔진은 fp16. 단, timestep 사인 임베딩은 fp16 에서 오차가 커서 fp32 로 계산한다.
- 엔진은 GPU·TensorRT 버전마다 따로 만들어야 하므로, 실제로 로봇을 돌릴 PC 에서 build 를 실행한다.

사용법
  python trt_diffusion.py build  <pretrained_model 폴더> [--precision fp16|fp32]
  python trt_diffusion.py check  <pretrained_model 폴더> [--steps 10] [--scheduler DDIM]
코드에서
  from trt_diffusion import enable_trt
  enable_trt(policy, "<폴더>/trt/unet_fp16.engine", scheduler="DDIM", steps=10)
"""
import argparse
import json
import math
import os
import time

import torch
from torch import nn

ENGINE_DIR = "trt"


# ----------------------------------------------------------------------------- export
class _Fp32SinusoidalPosEmb(nn.Module):
    """원래 DiffusionSinusoidalPosEmb 와 같은 계산을 fp32 로 하고, 결과만 모델 dtype 으로 바꾼다."""

    def __init__(self, dim: int, out_dtype: torch.dtype):
        super().__init__()
        self.dim, self.out_dtype = dim, out_dtype

    def forward(self, x):
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
        emb = x.float().unsqueeze(-1) * freq.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1).to(self.out_dtype)


class _UNetForExport(nn.Module):
    def __init__(self, unet: nn.Module, dtype: torch.dtype):
        super().__init__()
        self.unet = unet.to(dtype)
        pos = self.unet.diffusion_step_encoder[0]
        self.unet.diffusion_step_encoder[0] = _Fp32SinusoidalPosEmb(pos.dim, dtype)

    def forward(self, sample, timestep, global_cond):
        return self.unet(sample, timestep, global_cond=global_cond)


def _load_policy(model_dir: str, device: str = "cuda"):
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    return DiffusionPolicy.from_pretrained(model_dir).to(device).eval()


def _cond_dim(policy) -> int:
    """UNet 에 들어가는 global_cond 크기 (= n_obs_steps × (상태 + 카메라별 이미지 특징))."""
    cond_in = policy.diffusion.unet.down_modules[0][0].cond_encoder[-1].in_features
    return cond_in - policy.config.diffusion_step_embed_dim


def _set_unet(d, unet):
    """DiffusionModel.unet 을 nn.Module(PyTorch) 또는 TRTUNet 으로 바꿔 끼운다."""
    d._modules.pop("unet", None)
    d.__dict__.pop("unet", None)
    if isinstance(unet, nn.Module):
        d._modules["unet"] = unet
    else:
        object.__setattr__(d, "unet", unet)


def build(model_dir: str, precision: str = "fp16", workspace_gb: float = 2.0, out_dir: str | None = None) -> str:
    import tensorrt as trt

    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.abspath(out_dir) if out_dir else os.path.join(model_dir, ENGINE_DIR)
    os.makedirs(out_dir, exist_ok=True)
    dtype = torch.float16 if precision == "fp16" else torch.float32

    policy = _load_policy(model_dir)
    cfg = policy.config
    cond_dim = _cond_dim(policy)
    act_dim = cfg.action_feature.shape[0]
    wrapper = _UNetForExport(policy.diffusion.unet, dtype).eval()

    sample = torch.randn(1, cfg.horizon, act_dim, device="cuda", dtype=dtype)
    timestep = torch.tensor([50.0], device="cuda", dtype=torch.float32)
    gcond = torch.randn(1, cond_dim, device="cuda", dtype=dtype)

    onnx_path = os.path.join(out_dir, f"unet_{precision}.onnx")
    print(f"[1/2] ONNX 내보내기 → {onnx_path}")
    with torch.no_grad():
        kw = dict(input_names=["sample", "timestep", "global_cond"], output_names=["noise_pred"],
                  opset_version=17, do_constant_folding=True)
        try:
            torch.onnx.export(wrapper, (sample, timestep, gcond), onnx_path, dynamo=False, **kw)
        except TypeError:  # dynamo 인자가 없는 옛 torch
            torch.onnx.export(wrapper, (sample, timestep, gcond), onnx_path, **kw)
    del wrapper, policy
    torch.cuda.empty_cache()

    print(f"[2/2] TensorRT {trt.__version__} 엔진 빌드 ({precision}, 몇 분 걸릴 수 있음)")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX 파싱 실패:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT 엔진 빌드 실패 (위 로그 확인)")
    engine_path = os.path.join(out_dir, f"unet_{precision}.engine")
    with open(engine_path, "wb") as f:
        f.write(bytes(blob))
    meta = {"precision": precision, "tensorrt": trt.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "horizon": cfg.horizon, "action_dim": act_dim,
            "global_cond_dim": cond_dim}
    with open(os.path.join(out_dir, f"unet_{precision}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"완료: {engine_path}  ({os.path.getsize(engine_path) / 2**20:.0f} MB)\n{json.dumps(meta, ensure_ascii=False)}")
    return engine_path


# ----------------------------------------------------------------------------- runtime
class TRTUNet:
    """DiffusionConditionalUnet1d 와 같은 호출 형태: unet(sample, timestep, global_cond=...) -> (B, T, D) fp32."""

    def __init__(self, engine_path: str, device: str = "cuda"):
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"엔진을 읽지 못함: {engine_path} (다른 GPU/TensorRT 버전에서 만든 엔진이면 이 PC 에서 다시 build)")
        self.ctx = self.engine.create_execution_context()
        self.device = torch.device(device)
        self.dtypes, self.shapes = {}, {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            self.dtypes[n] = _torch_dtype(trt, self.engine.get_tensor_dtype(n))
            self.shapes[n] = tuple(self.engine.get_tensor_shape(n))
        self.out = torch.empty(self.shapes["noise_pred"], dtype=self.dtypes["noise_pred"], device=self.device)
        self.ctx.set_tensor_address("noise_pred", self.out.data_ptr())
        self.stream = torch.cuda.Stream(self.device)  # TensorRT 는 기본 스트림이 아닌 전용 스트림에서 돌린다

    def __call__(self, sample, timestep, global_cond=None):
        b = sample.shape[0]
        if b != self.shapes["sample"][0]:
            raise ValueError(f"엔진은 배치 {self.shapes['sample'][0]} 전용인데 배치 {b} 가 들어옴")
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=self.device)
        ins = {
            "sample": sample.to(self.dtypes["sample"]).contiguous(),
            "timestep": timestep.reshape(-1).expand(b).to(self.dtypes["timestep"]).contiguous(),
            "global_cond": global_cond.to(self.dtypes["global_cond"]).contiguous(),
        }
        for n, t in ins.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)  # 입력이 다 준비된 뒤에 실행
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT 실행 실패")
        cur.wait_stream(self.stream)  # 이후 PyTorch 연산은 TensorRT 가 끝난 뒤에
        return self.out.float()  # 다음 호출이 self.out 을 덮어쓰므로 새 텐서로 복사


def _torch_dtype(trt, d):
    return {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16,
            trt.int32: torch.int32, trt.int64: torch.int64}[d]


def set_scheduler(policy, scheduler: str | None = None, steps: int | None = None):
    """디노이징 스케줄러/단계 수 변경 (학습 때 DDPM 이어도 추론은 DDIM 으로 바꿀 수 있음)."""
    from lerobot.policies.diffusion.modeling_diffusion import _make_noise_scheduler

    cfg, d = policy.config, policy.diffusion
    if scheduler:
        d.noise_scheduler = _make_noise_scheduler(
            scheduler, num_train_timesteps=cfg.num_train_timesteps, beta_start=cfg.beta_start,
            beta_end=cfg.beta_end, beta_schedule=cfg.beta_schedule, clip_sample=cfg.clip_sample,
            clip_sample_range=cfg.clip_sample_range, prediction_type=cfg.prediction_type)
    if steps:
        d.num_inference_steps = int(steps)


def set_encoder_fp16(policy, enable: bool = True):
    """이미지 인코더(ResNet + spatial softmax)를 fp16 autocast 로 돌린다. 출력(global_cond)은 fp32 로 돌려준다.

    청크당 1번 도는 부분이라 효과는 수 ms 이지만, 원본 해상도(480x640) 모델에서는 인코더 비중이 커진다.
    """
    d = policy.diffusion
    d.__dict__.pop("_prepare_global_conditioning", None)  # 이전 패치 제거 → 클래스 원래 메서드
    if not enable:
        return policy
    orig = d._prepare_global_conditioning
    dev_type = torch.device(str(policy.config.device or "cuda")).type

    def _prepare_global_conditioning_fp16(batch):
        with torch.autocast(dev_type, dtype=torch.float16):
            out = orig(batch)
        return out.float()

    d.__dict__["_prepare_global_conditioning"] = _prepare_global_conditioning_fp16
    return policy


def enable_trt(policy, engine_path: str | None = None, scheduler: str | None = "DDIM", steps: int | None = 10,
               model_dir: str | None = None, encoder_fp16: bool = False):
    """로드된 DiffusionPolicy 의 UNet 을 TensorRT 엔진으로 교체한다 (encoder_fp16=True 면 인코더도 fp16)."""
    if engine_path is None:
        engine_path = os.path.join(model_dir, ENGINE_DIR, "unet_fp16.engine")
    trt_unet = TRTUNet(engine_path, device=str(policy.config.device or "cuda"))
    d = policy.diffusion
    _set_unet(d, trt_unet)  # PyTorch UNet(약 1GB)은 여기서 떨어져 나가 메모리 해제
    torch.cuda.empty_cache()
    set_scheduler(policy, scheduler, steps)
    set_encoder_fp16(policy, encoder_fp16)
    print(f"[trt_diffusion] UNet → TensorRT ({os.path.basename(engine_path)}), "
          f"{type(d.noise_scheduler).__name__} {d.num_inference_steps} steps, "
          f"encoder {'fp16' if encoder_fp16 else 'fp32'}")
    return policy


# ----------------------------------------------------------------------------- check
def _bench(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def check(model_dir: str, precision: str = "fp16", scheduler: str = "DDIM", steps: int = 10):
    """PyTorch UNet 과 TensorRT UNet 의 출력 오차, 청크 1개 생성 시간을 비교."""
    engine_path = os.path.join(os.path.abspath(model_dir), ENGINE_DIR, f"unet_{precision}.engine")
    policy = _load_policy(model_dir)
    cfg, d = policy.config, policy.diffusion
    cond_dim, act_dim = _cond_dim(policy), cfg.action_feature.shape[0]
    trt_unet = TRTUNet(engine_path)

    torch.manual_seed(0)
    errs = []
    with torch.inference_mode():
        for t in [0, 10, 50, 99]:
            s = torch.randn(1, cfg.horizon, act_dim, device="cuda")
            g = torch.randn(1, cond_dim, device="cuda")
            ts = torch.full((1,), t, device="cuda", dtype=torch.long)
            ref = d.unet(s, ts, global_cond=g)
            out = trt_unet(s, ts, global_cond=g)
            errs.append(((out - ref).abs().max() / ref.abs().max()).item())
    print(f"UNet 1회 출력 상대오차(최대): {max(errs):.4f}  (t=0,10,50,99)")

    n_img = len(cfg.image_features)
    h, w = next(iter(cfg.image_features.values())).shape[1:]
    batch = {"observation.state": torch.randn(1, cfg.n_obs_steps, act_dim, device="cuda"),
             "observation.images": torch.randn(1, cfg.n_obs_steps, n_img, 3, h, w, device="cuda")}
    torch_unet = d.unet
    rows = []
    for sch, st in [("DDPM", 100), (scheduler, steps)]:
        set_scheduler(policy, sch, st)
        for name, u in [("PyTorch", torch_unet), ("TensorRT", trt_unet)]:
            _set_unet(d, u)
            with torch.inference_mode():
                ms = _bench(lambda: d.generate_actions(batch), n=3 if st >= 50 else 10)
            rows.append((f"{sch}{st}", name, ms))

    # 같은 노이즈로 청크 전체를 뽑아 실제 행동 차이(정규화 공간)를 본다
    set_scheduler(policy, scheduler, steps)
    noise = torch.randn(1, cfg.horizon, act_dim, device="cuda")
    with torch.inference_mode():
        _set_unet(d, torch_unet)
        a_ref = d.generate_actions(batch, noise=noise.clone())
        _set_unet(d, trt_unet)
        a_trt = d.generate_actions(batch, noise=noise.clone())
    print(f"{scheduler}{steps} 청크 전체 차이(정규화 행동 공간 [-1,1]): 최대 {(a_trt - a_ref).abs().max().item():.4f}, "
          f"평균 {(a_trt - a_ref).abs().mean().item():.4f}")
    print("\n청크 1개 생성 시간 (이미지 인코더 포함):")
    for sch, name, ms in rows:
        print(f"  {sch:8s} {name:8s} {ms:8.1f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("model_dir")
    b.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    b.add_argument("--workspace-gb", type=float, default=2.0)
    b.add_argument("--out-dir", default=None, help="엔진 저장 폴더 (기본 <model_dir>/trt)")
    c = sub.add_parser("check")
    c.add_argument("model_dir")
    c.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    c.add_argument("--scheduler", default="DDIM")
    c.add_argument("--steps", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.model_dir, a.precision, a.workspace_gb, a.out_dir)
    else:
        check(a.model_dir, a.precision, a.scheduler, a.steps)


if __name__ == "__main__":
    main()
