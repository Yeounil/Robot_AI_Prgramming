"""π0.5 의 행동 다듬기 한 단계(행동 생성기 18층)를 TensorRT 엔진으로 바꾼다.

- π0.5 추론 = 영상 인코더 + 언어 모델 앞부분(청크당 1번) + 행동 다듬기(청크당 10번). 다듬기는 계산량은 작은데 연산 수가 많아
  PyTorch 에서는 호출 오버헤드가 시간을 먹는다. 다듬기 한 단계를 엔진 하나로 묶는다 (영상·앞부분 엔진은 아래).
- 엔진 입력: x_t (1, chunk, 32) fp32, time_emb (1, W) fp32, cos/sin (1, chunk, 256), K/V (층수, 1, 1, P, 256) = 앞부분이 남긴 캐시.
  P(영상+언어 토큰 수)는 가변. 출력: v_t (1, chunk, 32) fp32.
- 정규화 층(adaRMS)은 원본처럼 fp32, 나머지는 fp16. --attn fp32 면 attention 의 softmax 도 fp32 로 계산한다.
- 엔진은 GPU·TensorRT 버전·모델 가중치마다 따로 만든다. 로봇을 돌릴 PC 에서 build 한다. RTC(--inference.type=rtc)와는 같이 못 쓴다.

- 영상 인코더(SigLIP 27층 + 투영층)도 같은 방식으로 엔진을 만든다: 입력 (카메라 수, 3, 224, 224) fp32 → (카메라 수, 256, 2048).
  LayerNorm 은 fp32 로 둔다.

- 언어 모델 앞부분(Gemma 2B 18층)도 엔진으로 만든다 (엔진 약 3.6GB): 입력 h (1, P, 2048) + cos/sin → K/V (다듬기 엔진의 입력 그대로).
  잔차 흐름과 정규화는 fp32, 선형층·attention 은 fp16.

사용법
  python trt_pi05.py build <모델 폴더> [--attn fp16|fp32] [--part all|step|vision|prefix]
  python trt_pi05.py bench <모델 폴더> [--steps 10]     # PyTorch 와 엔진의 시간·출력 차이 (임의 입력, 로봇 없음)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))     # trt_act.py (TensorRT 공통 도구)
sys.path.insert(0, HERE)
VISION_KEYS = ("vision_tower", "multi_modal_projector")
EXPERT_KEYS = ("gemma_expert", "action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")


def engine_path_for(model_dir, part="step"):
    return os.path.join(os.path.abspath(str(model_dir)), "trt", f"pi05_{part}_fp16.engine")


def weights_id(model_dir):
    """가중치 파일의 크기 + 앞 32MB 해시 (8GB 를 다 읽지 않는다)."""
    import hashlib

    path = os.path.join(str(model_dir), "model.safetensors")
    h = hashlib.sha256(str(os.path.getsize(path)).encode())
    with open(path, "rb") as f:
        h.update(f.read(32 << 20))
    return h.hexdigest()[:16]


def _rot(x, cos, sin):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    import torch

    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


def _make_step(model, attn_fp32, norm_fp32=True):
    """다듬기 한 단계를 텐서만 주고받는 모듈로 만든다 (pi05_fast.fast_sample_actions 의 step 과 같은 계산).

    시간 조건(adaRMS 의 scale/shift/gate)은 시각에만 달린 값이라 엔진 밖에서 한 번 계산해 mod 로 넣는다 (mods_for).
    """
    import torch
    from torch import nn

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            ex = model.paligemma_with_expert.gemma_expert.model
            self.layers = ex.layers
            self.inp, self.out = model.action_in_proj.half(), model.action_out_proj.float()
            for layer in self.layers:
                layer.self_attn.half()
                layer.mlp.half()
            self.chunk, self.eps = model.config.chunk_size, ex.norm.eps

        def norm(self, h, m):
            scale, shift, gate = m.chunk(3, dim=-1)
            x = h.float() if norm_fp32 else h               # fp16 은 쓰지 말 것: 값이 600 까지 올라가 제곱에서 넘친다 (실측 오차 0.63)
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return (x * (1 + scale) + shift).half(), gate.half()

        def forward(self, x_t, mod, cos, sin, K, V):
            h = self.inp(x_t.half())
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            for i, layer in enumerate(self.layers):
                a = layer.self_attn
                x, gate = self.norm(h, mod[2 * i])
                b, t, _ = x.shape
                q = _rot(a.q_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2), cos, sin)
                k = _rot(a.k_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2), cos, sin)
                v = a.v_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2)
                k, v = torch.cat([K[i], k], 2), torch.cat([V[i], v], 2)
                if attn_fp32:
                    w = torch.softmax(torch.matmul(q.float(), k.float().transpose(2, 3)) * a.scaling, dim=-1)
                    o = torch.matmul(w, v.float()).half()
                else:
                    w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * a.scaling, dim=-1)
                    o = torch.matmul(w, v)
                o = a.o_proj(o.transpose(1, 2).reshape(b, t, -1))
                h = h + o * gate
                x, gate = self.norm(h, mod[2 * i + 1])
                h = h + layer.mlp(x) * gate
            h, _ = self.norm(h, mod[2 * len(self.layers)])
            return self.out(h[:, -self.chunk :].float())

    return Step().eval()


def mods_for(model, cond):
    """시간 조건 cond (1, W) → 정규화 층마다의 scale/shift/gate 묶음 (2*층수+1, 1, 1, 3W) fp32."""
    import torch

    ex = model.paligemma_with_expert.gemma_expert.model
    table = getattr(model, "_adarms", None)
    if table is not None:                                   # 층을 GPU 에 올리지 않은 경우: CPU 에 따로 둔 가중치로 계산
        c = cond.float().cpu()
        rows = torch.stack([torch.addmm(b, c, w.t()) for w, b in table]).to(cond.device)
    else:
        norms = [n for layer in ex.layers for n in (layer.input_layernorm, layer.post_attention_layernorm)]
        rows = torch.stack([n.dense(cond.to(n.dense.weight.dtype)).float() for n in norms])
    final = ex.norm.dense(cond.to(ex.norm.dense.weight.dtype)).float()
    return torch.cat([rows, final[None]]).unsqueeze(1)


def _load_expert(model_dir, only=EXPERT_KEYS, dtype=None):
    """일부 가중치만 GPU 에 올린 정책 (나머지는 빈 뼈대). 엔진을 만들 때 쓴다."""
    import pi05_fast

    pi05_fast.use_tf55()
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    return pi05_fast.load(PI05Policy, model_dir, only=only, only_dtype=dtype)


def _make_vision(model, attn_fp32):
    """영상 인코더 + 투영층을 텐서만 주고받는 모듈로 만든다 (embed_image 와 같은 계산)."""
    import torch
    from torch import nn

    from trt_act import _Fp32

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            pg = model.paligemma_with_expert.paligemma.model
            vt = getattr(pg.vision_tower, "vision_model", pg.vision_tower)
            self.emb, self.layers, self.proj = vt.embeddings.half(), vt.encoder.layers.half(), pg.multi_modal_projector.half()
            self.post = _Fp32(vt.post_layernorm)
            for layer in self.layers:
                layer.layer_norm1, layer.layer_norm2 = _Fp32(layer.layer_norm1), _Fp32(layer.layer_norm2)

        def forward(self, pixels):
            x = self.emb(pixels.half())
            for layer in self.layers:
                a = layer.self_attn
                y = layer.layer_norm1(x)
                b, t, _ = y.shape
                q = a.q_proj(y).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
                k = a.k_proj(y).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
                v = a.v_proj(y).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
                if attn_fp32:
                    w = torch.softmax(torch.matmul(q.float(), k.float().transpose(2, 3)) * a.scale, dim=-1)
                    o = torch.matmul(w, v.float()).half()
                else:
                    o = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(2, 3)) * a.scale, dim=-1), v)
                x = x + a.out_proj(o.transpose(1, 2).reshape(b, t, -1))
                x = x + layer.mlp(layer.layer_norm2(x))
            return self.proj(self.post(x)).float()

    return Vision().eval()


def _make_prefix(model):
    """언어 모델 앞부분: 영상+언어 토큰 → 층마다의 (k, v). 마지막 층은 (k, v) 까지만 계산한다."""
    import torch
    from torch import nn

    class Prefix(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = model.paligemma_with_expert.paligemma.model.language_model.layers

        def forward(self, h, cos, sin):
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            ks, vs, last = [], [], len(self.layers) - 1
            for i, layer in enumerate(self.layers):
                a = layer.self_attn
                x, _ = layer.input_layernorm(h)                     # h (잔차 흐름) 는 fp32
                x = x.half()
                b, t, _ = x.shape
                q = _rot(a.q_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2), cos, sin)
                k = _rot(a.k_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2), cos, sin)
                v = a.v_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2)
                ks.append(k)
                vs.append(v)
                if i == last:
                    break
                w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * a.scaling, dim=-1)
                o = a.o_proj(torch.matmul(w, v).transpose(1, 2).reshape(b, t, -1))
                h = h + o.float()
                x, _ = layer.post_attention_layernorm(h)
                h = h + layer.mlp(x.half()).float()
            return torch.stack(ks), torch.stack(vs)

    return Prefix().eval()


def build_prefix(model_dir):
    import tensorrt as trt
    import torch

    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.join(model_dir, "trt")
    os.makedirs(out_dir, exist_ok=True)
    policy = _load_expert(model_dir, ("language_model.layers.",), torch.float16)
    cfg = policy.config
    n_img = 256 * int(os.environ.get("PI05_CAMS") or len(cfg.image_features))
    lo, opt, hi = 256 + 8, n_img + 48, n_img + cfg.tokenizer_max_length
    pre = _make_prefix(policy.model)
    width = pre.layers[0].self_attn.q_proj.in_features
    g = torch.Generator().manual_seed(0)
    ang = torch.randn(1, opt, 256, generator=g).cuda()
    ex = (torch.randn(1, opt, width, generator=g).cuda(), ang.cos().half(), ang.sin().half())
    onnx_path = os.path.join(out_dir, "pi05_prefix.onnx")
    print(f"[앞부분 1/2] ONNX 내보내기 → {onnx_path} (약 4GB)")
    with torch.no_grad():
        ref = [t.float().cpu() for t in pre(*ex)]
        torch.onnx.export(pre, ex, onnx_path, dynamo=False, input_names=["h", "cos", "sin"], output_names=["K", "V"],
                          opset_version=17, do_constant_folding=False,
                          dynamic_axes={n: {1: "P"} for n in ("h", "cos", "sin")} | {"K": {3: "P"}, "V": {3: "P"}})
    layers = len(pre.layers)
    del pre, policy
    torch.cuda.empty_cache()
    print(f"[앞부분 2/2] TensorRT {trt.__version__} 엔진 빌드 (몇 분 걸릴 수 있음)")
    path = engine_path_for(model_dir, "prefix")
    _to_engine(onnx_path, path, {"h": ((1, lo, width), (1, opt, width), (1, hi, width)),
                                 "cos": ((1, lo, 256), (1, opt, 256), (1, hi, 256)), "sin": ((1, lo, 256), (1, opt, 256), (1, hi, 256))})
    meta = {"tensorrt": trt.__version__, "gpu": torch.cuda.get_device_name(), "weights_id": weights_id(model_dir),
            "prefix_tokens": [lo, opt, hi], "layers": layers}
    json.dump(meta, open(os.path.splitext(path)[0] + ".json", "w"), indent=2)
    out = TRTPrefix(path)(*ex)
    for n, a, b in zip("KV", out, ref):
        err = (a.float().cpu() - b).abs()
        print(f"  {n}: 같은 계산의 PyTorch 와의 차이 평균 {err.mean():.4f}, 최대 {err.max():.4f} (크기 평균 {b.abs().mean():.3f})")
    print(f"완료: {path} ({os.path.getsize(path) / 2**20:.0f} MB)")
    return path


class TRTPrefix:
    """앞부분 엔진 실행기: (h (1,P,W) fp32, cos, sin) → (K, V) (층수, 1, 1, P, 256) fp16."""

    def __init__(self, engine_path, device="cuda"):
        import tensorrt as trt
        import torch

        from trt_act import _logger, _torch_dtype

        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(_logger(trt)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"엔진을 읽지 못함: {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.meta = json.load(open(os.path.splitext(engine_path)[0] + ".json"))
        self.dt = {n: _torch_dtype(trt, self.engine.get_tensor_dtype(n)) for n in ("h", "cos", "sin", "K", "V")}
        self.stream, self.torch, self.device = torch.cuda.Stream(torch.device(device)), torch, device

    def fits(self, plen):
        lo, _, hi = self.meta["prefix_tokens"]
        return lo <= plen <= hi

    def __call__(self, h, cos, sin):
        torch = self.torch
        ins = {n: t.to(self.dt[n]).contiguous() for n, t in (("h", h), ("cos", cos), ("sin", sin))}
        plen = h.shape[1]
        outs = {n: torch.empty((self.meta["layers"], 1, 1, plen, 256), dtype=self.dt[n], device=self.device) for n in "KV"}
        for n, t in ins.items():
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, t.data_ptr())
        for n, t in outs.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT 실행 실패")
        cur.wait_stream(self.stream)
        return outs["K"], outs["V"]


def enable_prefix(policy, model_dir):
    policy.model._trt_prefix = TRTPrefix(engine_path_for(model_dir, "prefix"))
    print("[pi05] 언어 모델 앞부분을 TensorRT 엔진으로 실행: pi05_prefix_fp16.engine")
    return True


def _to_engine(onnx_path, path, shapes, workspace_gb=3.0):
    import tensorrt as trt

    from trt_act import _logger

    logger = _logger(trt)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("ONNX 파싱 실패:\n" + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    prof = builder.create_optimization_profile()
    for n, (lo, opt, hi) in shapes.items():
        prof.set_shape(n, lo, opt, hi)
    config.add_optimization_profile(prof)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT 엔진 빌드 실패 (위 로그 확인)")
    with open(path, "wb") as f:
        f.write(memoryview(blob))
    del blob, parser, network, config, builder              # 파서가 ONNX 가중치 조각 파일을 잡고 있다
    import gc

    gc.collect()
    out_dir = os.path.dirname(path)
    for f in [f for f in os.listdir(out_dir) if not f.endswith((".engine", ".json"))]:   # ONNX 와 가중치 조각은 지운다
        try:
            os.remove(os.path.join(out_dir, f))
        except OSError:
            pass


def build_vision(model_dir, attn="fp16"):
    import tensorrt as trt
    import torch

    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.join(model_dir, "trt")
    os.makedirs(out_dir, exist_ok=True)
    policy = _load_expert(model_dir, VISION_KEYS)
    ncam = int(os.environ.get("PI05_CAMS") or len(policy.config.image_features))
    h, w = policy.config.image_resolution
    x = torch.rand(ncam, 3, h, w, device="cuda") * 2 - 1
    with torch.no_grad():
        ref = policy.model.paligemma_with_expert.embed_image(x).float().cpu()      # 원본 경로, fp32
        vis = _make_vision(policy.model, attn == "fp32")
        onnx_path = os.path.join(out_dir, "pi05_vision.onnx")
        print(f"[영상 1/2] ONNX 내보내기 → {onnx_path}")
        torch.onnx.export(vis, (x,), onnx_path, dynamo=False, input_names=["pixels"], output_names=["tokens"],
                          opset_version=17, do_constant_folding=True, dynamic_axes={"pixels": {0: "N"}, "tokens": {0: "N"}})
    del vis, policy
    torch.cuda.empty_cache()
    print(f"[영상 2/2] TensorRT {trt.__version__} 엔진 빌드 (attention {attn})")
    path = engine_path_for(model_dir, "vision")
    _to_engine(onnx_path, path, {"pixels": ((1, 3, h, w), (ncam, 3, h, w), (max(ncam, 3), 3, h, w))})
    meta = {"attn": attn, "tensorrt": trt.__version__, "gpu": torch.cuda.get_device_name(), "weights_id": weights_id(model_dir),
            "max_images": max(ncam, 3), "out": list(ref.shape[1:])}
    json.dump(meta, open(os.path.splitext(path)[0] + ".json", "w"), indent=2)
    err = (TRTVision(path)(x).cpu() - ref).abs()
    print(f"완료: {path} ({os.path.getsize(path) / 2**20:.0f} MB) | 원본(fp32)과의 차이 평균 {err.mean():.4f}, 최대 {err.max():.4f} "
          f"(출력 크기 평균 {ref.abs().mean():.3f}, 최대 {ref.abs().max():.1f})")
    return path


class TRTVision:
    """영상 엔진 실행기: (N, 3, H, W) fp32 → (N, 256, 2048) fp32."""

    def __init__(self, engine_path, device="cuda"):
        import tensorrt as trt
        import torch

        from trt_act import _logger

        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(_logger(trt)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"엔진을 읽지 못함: {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.meta = json.load(open(os.path.splitext(engine_path)[0] + ".json"))
        self.stream, self.torch, self.device = torch.cuda.Stream(torch.device(device)), torch, device

    def fits(self, n):
        return 1 <= n <= self.meta["max_images"]

    def __call__(self, pixels):
        torch = self.torch
        x = pixels.float().contiguous()
        out = torch.empty((x.shape[0], *self.meta["out"]), dtype=torch.float32, device=self.device)
        self.ctx.set_input_shape("pixels", tuple(x.shape))
        self.ctx.set_tensor_address("pixels", x.data_ptr())
        self.ctx.set_tensor_address("tokens", out.data_ptr())
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT 실행 실패")
        cur.wait_stream(self.stream)
        return out


def _example(cfg, layers, width, plen, device="cuda"):
    import torch

    g = torch.Generator(device="cpu").manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g).to(device)      # noqa: E731
    ang = r(1, cfg.chunk_size, 256)
    return (r(1, cfg.chunk_size, cfg.max_action_dim), r(2 * layers + 1, 1, 1, 3 * width) * 0.1, ang.cos().half(), ang.sin().half(),
            (r(layers, 1, 1, plen, 256) * 2).half(), (r(layers, 1, 1, plen, 256) * 2).half())


NAMES = ["x_t", "mod", "cos", "sin", "K", "V"]
STEP_VERSION = 2


def build(model_dir, attn="fp16", workspace_gb=3.0, norm="fp32"):
    import tensorrt as trt
    import torch

    from trt_act import _logger

    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.join(model_dir, "trt")
    os.makedirs(out_dir, exist_ok=True)
    policy = _load_expert(model_dir)
    cfg = policy.config
    step = _make_step(policy.model, attn == "fp32", norm == "fp32")
    layers, width = len(step.layers), step.inp.out_features
    n_img = 256 * int(os.environ.get("PI05_CAMS") or len(cfg.image_features))
    lo, opt, hi = 256 + 8, n_img + 48, n_img + cfg.tokenizer_max_length      # 카메라 1대 ~ 전부, 문장 길이 8 ~ 최대
    ex = list(_example(cfg, layers, width, opt))
    if norm != "fp32":
        ex[1] = ex[1].half()
    ex = tuple(ex)
    with torch.no_grad():
        ref = step(*ex).float().cpu()

    onnx_path = os.path.join(out_dir, "pi05_step.onnx")
    print(f"[1/2] ONNX 내보내기 → {onnx_path}")
    with torch.no_grad():
        torch.onnx.export(step, ex, onnx_path, dynamo=False, input_names=NAMES, output_names=["v_t"],
                          opset_version=17, do_constant_folding=True, dynamic_axes={"K": {3: "P"}, "V": {3: "P"}})
    del step, policy
    torch.cuda.empty_cache()

    print(f"[2/2] TensorRT {trt.__version__} 엔진 빌드 (attention {attn}, 몇 분 걸릴 수 있음)")
    path = engine_path_for(model_dir)
    _to_engine(onnx_path, path, {n: ((layers, 1, 1, lo, 256), (layers, 1, 1, opt, 256), (layers, 1, 1, hi, 256)) for n in ("K", "V")},
               workspace_gb)
    meta = {"v": STEP_VERSION, "norm": norm, "attn": attn, "tensorrt": trt.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
            "layers": layers, "width": width, "prefix_tokens": [lo, opt, hi], "chunk_size": cfg.chunk_size,
            "weights_id": weights_id(model_dir)}
    json.dump(meta, open(os.path.splitext(path)[0] + ".json", "w"), indent=2)
    eng = TRTStep(path)
    err = (eng(*ex).cpu() - ref).abs()
    print(f"완료: {path} ({os.path.getsize(path) / 2**20:.0f} MB) | 임의 입력에서 PyTorch 와의 차이 평균 {err.mean():.4f}, 최대 {err.max():.4f} "
          f"(출력 크기 {ref.abs().mean():.3f})")
    if err.max() > 0.1 * ref.abs().max():
        print("경고: 차이가 큽니다. --attn fp32 로 다시 build 하세요.")
    return path


class TRTStep:
    """엔진 실행기: (x_t, time_emb, cos, sin, K, V) -> v_t (1, chunk, 32) fp32. K/V 는 청크마다 한 번 bind 로 묶어 둔다."""

    def __init__(self, engine_path, device="cuda"):
        import tensorrt as trt
        import torch

        from trt_act import _logger, _torch_dtype

        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(_logger(trt)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"엔진을 읽지 못함: {engine_path} (다른 GPU/TensorRT 버전이면 이 PC 에서 다시 build)")
        self.ctx = self.engine.create_execution_context()
        self.meta = json.load(open(os.path.splitext(engine_path)[0] + ".json"))
        self.dt = {n: _torch_dtype(trt, self.engine.get_tensor_dtype(n)) for n in NAMES + ["v_t"]}
        self.out = torch.empty((1, self.meta["chunk_size"], tuple(self.engine.get_tensor_shape("v_t"))[-1]),
                               dtype=self.dt["v_t"], device=device)
        self.ctx.set_tensor_address("v_t", self.out.data_ptr())
        self.stream = torch.cuda.Stream(torch.device(device))
        self.held, self.torch = {}, torch

    def fits(self, plen):
        lo, _, hi = self.meta["prefix_tokens"]
        return lo <= plen <= hi

    def bind(self, **tensors):
        for n, t in tensors.items():
            t = t.to(self.dt[n]).contiguous()
            self.held[n] = t                                  # 실행이 끝날 때까지 살아 있어야 한다
            if n in ("K", "V"):
                self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, t.data_ptr())

    def run(self, x_t, mod):
        self.bind(x_t=x_t, mod=mod)
        cur = self.torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT 실행 실패")
        cur.wait_stream(self.stream)
        return self.out.float().clone()

    def __call__(self, x_t, mod, cos, sin, K, V):
        self.bind(cos=cos, sin=sin, K=K, V=V)
        return self.run(x_t, mod)


def usable(model_dir, part):
    """그 부분의 엔진이 있고 지금 가중치로 만든 것인가 (GPU 에 올리지 않고 확인)."""
    path = engine_path_for(model_dir, part)
    meta = os.path.splitext(path)[0] + ".json"
    try:
        m = json.load(open(meta))
        if part == "step" and m.get("v") != STEP_VERSION:
            return False
        return os.path.isfile(path) and m.get("weights_id") == weights_id(model_dir)
    except Exception:
        return False


def enable(policy, model_dir):
    """엔진이 있고 지금 가중치로 만든 것이면 policy.model 에 붙인다. 붙였으면 True."""
    path = engine_path_for(model_dir)
    if not os.path.isfile(path):
        print(f"[pi05] TensorRT 엔진 없음 → 다듬기를 PyTorch 로 실행 (엔진: python trt_pi05.py build {model_dir})")
        return False
    eng = TRTStep(path)
    if eng.meta.get("weights_id") != weights_id(model_dir):
        print("[pi05] 경고: 엔진이 다른 가중치로 만든 것입니다 → PyTorch 로 실행. trt_pi05.py build 를 다시 하세요")
        return False
    policy.model._trt_step = eng
    print(f"[pi05] 다듬기를 TensorRT 엔진으로 실행: {os.path.basename(path)}")
    return True


def enable_vision(policy, model_dir):
    """영상 인코더 엔진이 있고 지금 가중치로 만든 것이면 붙인다. 붙였으면 True."""
    path = engine_path_for(model_dir, "vision")
    if not os.path.isfile(path):
        return False
    eng = TRTVision(path)
    if eng.meta.get("weights_id") != weights_id(model_dir):
        print("[pi05] 경고: 영상 엔진이 다른 가중치로 만든 것입니다 → PyTorch 로 실행")
        return False
    policy.model._trt_vision = eng
    print(f"[pi05] 영상 인코더를 TensorRT 엔진으로 실행: {os.path.basename(path)}")
    return True


MODES = (("PyTorch              ", {"PI05_TRT": "0"}),
         ("다듬기 엔진          ", {"PI05_TRT_VISION": "0", "PI05_TRT_PREFIX": "0"}),
         ("다듬기 + 영상 엔진   ", {"PI05_TRT_PREFIX": "0"}),
         ("+ 언어 앞부분 엔진   ", {}))


def bench(model_dir, steps=10):
    """설정마다 새 프로세스로 재서 비교한다 (한 프로세스에 다 올리면 8GB GPU 에서는 메모리가 넘쳐 느려진다)."""
    import subprocess
    import tempfile

    import numpy as np

    ref = None
    with tempfile.TemporaryDirectory() as tmp:
        for i, (tag, env) in enumerate(MODES):
            out = os.path.join(tmp, f"{i}.npy")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "_bench1", model_dir, "--steps", str(steps), "--out", out],
                               env={**os.environ, **env}, capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
            if not line:
                print(f"{tag}: 실패\n{r.stderr[-800:]}")
                continue
            a = np.load(out)
            ref = a if ref is None else ref
            d = np.abs(a - ref)
            print(f"{tag}: {line[0][7:]} | PyTorch 와의 차이 평균 {d.mean():.4f}, 최대 {d.max():.4f}")


def _bench1(model_dir, steps, out):
    import numpy as np
    import torch

    import pi05_fast

    pi05_fast.use_tf55()
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    pi05_fast.install()
    policy = PI05Policy.from_pretrained(model_dir)
    cfg = policy.config
    policy.config.num_inference_steps = steps
    g = torch.Generator().manual_seed(0)
    batch = {k: torch.rand(1, 3, 480, 640, generator=g).cuda() for k in cfg.image_features}
    batch[OBS_LANGUAGE_TOKENS] = torch.randint(5, 1000, (1, cfg.tokenizer_max_length), generator=g).cuda()
    m = torch.zeros(1, cfg.tokenizer_max_length, dtype=torch.bool, device="cuda")
    m[:, :48] = True
    batch[OBS_LANGUAGE_ATTENTION_MASK] = m
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g).cuda()
    ts = []
    for _ in range(8):
        torch.cuda.synchronize()
        t = time.perf_counter()
        a = policy.predict_action_chunk(batch, noise=noise.clone())
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    np.save(out, a.float().cpu().numpy())
    print(f"RESULT {np.median(ts[1:]) * 1000:.0f} ms / 청크 (다듬기 {steps}회), torch GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "bench", "_bench1"])
    ap.add_argument("--out", default="")
    ap.add_argument("model_dir")
    ap.add_argument("--attn", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--part", default="all", choices=["all", "step", "vision", "prefix"])
    a = ap.parse_args()
    if a.cmd == "_bench1":
        _bench1(a.model_dir, a.steps, a.out)
    elif a.cmd == "bench":
        bench(a.model_dir, a.steps)
    else:
        if a.part in ("all", "step"):
            build(a.model_dir, a.attn)
        if a.part in ("all", "vision"):
            build_vision(a.model_dir, a.attn)
        if a.part in ("all", "prefix"):
            build_prefix(a.model_dir)
