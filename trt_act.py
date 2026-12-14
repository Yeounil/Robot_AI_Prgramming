"""LeRobot ACT 정책의 신경망 전체(카메라별 ResNet 백본 + 트랜스포머)를 TensorRT 엔진으로 바꿔 추론을 빠르게 하는 도구.

- ACT 는 청크 하나를 신경망 1번 호출로 만든다. 그래서 Diffusion(UNet 만 교체)과 달리 신경망 전체를 엔진 하나로 만든다.
  추론 때는 VAE 인코더를 쓰지 않고 latent 를 0 으로 두므로, 그 경로만 내보낸다.
- 엔진 입력: state (1, 상태차원) + 카메라별 이미지 (1, 3, H, W), 모두 fp32 (정규화까지 끝난 값). 출력: (1, chunk_size, 행동차원) fp32.
- 위치 임베딩(sin/cos)과 FrozenBatchNorm 의 scale/bias 는 fp32 로 미리 계산해 상수로 넣는다 (fp16 계산 오차 방지).
- 엔진은 GPU·TensorRT 버전·모델 가중치마다 따로 만들어야 한다. 실제로 로봇을 돌릴 PC 에서 build 한다.

사용법
  python trt_act.py build  <모델 폴더> [--precision fp16|mixed|fp32]
  python trt_act.py verify <모델 폴더> --dataset <LeRobot 데이터셋 폴더> [--frames 200]
  python trt_act.py bench  <모델 폴더> [--dataset <폴더>] [--steps 300] [--rounds 3]
코드에서
  from trt_act import enable_trt
  enable_trt(policy, model_dir="<모델 폴더>")      # policy.model 을 TRTACT 로 교체
precision
  fp16   백본·트랜스포머 fp16 (기본). 단 디코더 cross-attention 과 LayerNorm 은 fp32 로 남긴다:
         전부 fp16 으로 만들면 TensorRT 에서 cross-attention 출력이 틀어져 행동이 최대 100° 넘게 달라진다
  mixed  백본 fp16 + 트랜스포머 전체 fp32 (다른 모델에서 fp16 의 verify 오차가 클 때)
  fp32   전부 fp32
  build 뒤에는 반드시 verify 로 오차를 확인한다 (정상: 실제 단위 최대 0.5° 이하).
"""
import argparse
import copy
import hashlib
import json
import os
import time

import numpy as np
import torch
from torch import nn

ENGINE_DIR = "trt"
DEFAULT_PRECISION = "fp16"


# ----------------------------------------------------------------------------- export
class _Affine(nn.Module):
    """FrozenBatchNorm2d 를 fp32 로 미리 계산한 x * scale + bias 로 바꾼 것."""

    def __init__(self, bn):
        super().__init__()
        scale = bn.weight.float() * (bn.running_var.float() + bn.eps).rsqrt()
        bias = bn.bias.float() - bn.running_mean.float() * scale
        self.register_buffer("scale", scale.reshape(1, -1, 1, 1).clone())
        self.register_buffer("bias", bias.reshape(1, -1, 1, 1).clone())

    def forward(self, x):
        return x * self.scale + self.bias


def _fold_frozen_bn(module: nn.Module):
    from torchvision.ops.misc import FrozenBatchNorm2d

    for name, child in list(module.named_children()):
        if isinstance(child, FrozenBatchNorm2d):
            setattr(module, name, _Affine(child))
        else:
            _fold_frozen_bn(child)


class _Fp32(nn.Module):
    """감싼 모듈만 fp32 로 계산하고 결과는 들어온 dtype 으로 돌려준다 (fp16 엔진 안의 fp32 섬)."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module.float()

    def forward(self, x):
        return self.module(x.float()).to(x.dtype)


class _Fp32Attention(nn.Module):
    """nn.MultiheadAttention 을 fp32 로 계산한다 (호출 형태는 ACT 가 쓰는 query/key/value 그대로)."""

    def __init__(self, attn: nn.MultiheadAttention):
        super().__init__()
        self.attn = attn.float()

    def forward(self, query, key, value):
        out = self.attn(query.float(), key.float(), value=value.float())[0]
        return out.to(query.dtype), None


def _wrap_fp32(module: nn.Module, types: tuple):
    for name, child in list(module.named_children()):
        if isinstance(child, types):
            setattr(module, name, _Fp32(child))
        elif not isinstance(child, _Fp32):
            _wrap_fp32(child, types)


class _ACTForExport(nn.Module):
    """ACT.forward 의 추론 경로(latent = 0, 배치 1)를 그대로 옮긴 것. 입력·출력은 fp32."""

    def __init__(self, model: nn.Module, precision: str):
        super().__init__()
        cfg = model.config
        if cfg.env_state_feature or not cfg.robot_state_feature or not cfg.image_features:
            raise NotImplementedError("trt_act 는 '관절 상태 + 카메라 이미지' 입력 ACT 만 지원합니다")
        m = copy.deepcopy(model).float().eval()
        bdt = torch.float32 if precision == "fp32" else torch.float16  # 백본
        tdt = torch.float16 if precision == "fp16" else torch.float32  # 트랜스포머
        self.bdt, self.tdt, self.chunk = bdt, tdt, cfg.chunk_size
        dev = next(m.parameters()).device

        # 위치 임베딩은 입력과 무관한 상수 → fp32 로 계산해 둔다
        pos = [m.encoder_1d_feature_pos_embed.weight.detach().unsqueeze(1)]  # (2, 1, D): latent, state
        with torch.no_grad():
            for ft in cfg.image_features.values():
                fmap = m.backbone(torch.zeros(1, *ft.shape, device=dev))["feature_map"]
                pe = m.encoder_cam_feat_pos_embed(fmap).float()  # (1, D, h, w)
                pos.append(pe.flatten(2).permute(2, 0, 1))  # (h*w, 1, D)
            latent_tok = m.encoder_latent_input_proj(torch.zeros(1, cfg.latent_dim, device=dev))  # (1, D)
        self.register_buffer("enc_pos", torch.cat(pos, 0).to(tdt))
        self.register_buffer("dec_pos", m.decoder_pos_embed.weight.detach().unsqueeze(1).to(tdt))
        self.register_buffer("latent_tok", latent_tok.unsqueeze(0).to(tdt))  # (1, 1, D)
        self.register_buffer("dec_in", torch.zeros(cfg.chunk_size, 1, cfg.dim_model, dtype=tdt, device=dev))

        _fold_frozen_bn(m.backbone)
        self.backbone = m.backbone.to(bdt)
        self.img_proj = m.encoder_img_feat_input_proj.to(bdt)
        self.state_proj = m.encoder_robot_state_input_proj.to(tdt)
        self.encoder, self.decoder = m.encoder.to(tdt), m.decoder.to(tdt)
        self.action_head = m.action_head.to(tdt)
        if precision == "fp16" and os.environ.get("TRT_ACT_PURE_FP16") != "1":
            # fp16 엔진 안에서 fp32 로 남기는 부분 (TRT_ACT_PURE_FP16=1 이면 전부 fp16: 원인 확인용)
            #  - 디코더 cross-attention: TensorRT 11.5 fp16 에서 출력이 완전히 틀어진다 (정규화 단위 최대 오차 2.9,
            #    PyTorch fp16 은 0.006 으로 정상 → 값 범위 문제가 아니라 TensorRT 쪽 문제). 이것만 fp32 로 두면 0.01.
            #  - LayerNorm: fp16 오버플로가 알려진 층. 이 모델에서는 차이가 없었지만 시간 손해도 없어 fp32 로 둔다.
            for layer in self.decoder.layers:
                layer.multihead_attn = _Fp32Attention(layer.multihead_attn)
            _wrap_fp32(self.encoder, (nn.LayerNorm,))
            _wrap_fp32(self.decoder, (nn.LayerNorm,))

    def forward(self, state, *images):
        toks = [self.latent_tok, self.state_proj(state.to(self.tdt)).unsqueeze(0)]
        for img in images:
            f = self.img_proj(self.backbone(img.to(self.bdt))["feature_map"])  # (1, D, h, w)
            toks.append(f.flatten(2).permute(2, 0, 1).to(self.tdt))  # (h*w, 1, D)
        x = torch.cat(toks, 0)
        enc = self.encoder(x, pos_embed=self.enc_pos)
        dec = self.decoder(self.dec_in, enc, encoder_pos_embed=self.enc_pos, decoder_pos_embed=self.dec_pos)
        return self.action_head(dec.transpose(0, 1)).float()


_LOGGER = None


def _logger(trt):
    """TensorRT 로거는 프로세스에 하나만 쓴다 (여러 개 만들면 경고가 나온다)."""
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return _LOGGER


def _load_policy(model_dir: str, device: str = "cuda"):
    from lerobot.policies.act.modeling_act import ACTPolicy

    return ACTPolicy.from_pretrained(model_dir).to(device).eval()


def _weights_id(model_dir: str) -> str:
    """model.safetensors 의 sha256 앞 16자. 엔진이 지금 가중치로 만든 것인지 확인하는 데 쓴다."""
    h = hashlib.sha256()
    with open(os.path.join(model_dir, "model.safetensors"), "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _input_names(cfg):
    return ["state"] + [k.split(".")[-1] for k in cfg.image_features]


def engine_path_for(model_dir: str, precision: str = DEFAULT_PRECISION) -> str:
    return os.path.join(os.path.abspath(str(model_dir)), ENGINE_DIR, f"act_{precision}.engine")


def build(model_dir: str, precision: str = DEFAULT_PRECISION, workspace_gb: float = 2.0,
          out_dir: str | None = None) -> str:
    import tensorrt as trt

    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.abspath(out_dir) if out_dir else os.path.join(model_dir, ENGINE_DIR)
    os.makedirs(out_dir, exist_ok=True)

    policy = _load_policy(model_dir)
    cfg = policy.config
    wrapper = _ACTForExport(policy.model, precision).eval()
    names = _input_names(cfg)
    state = torch.randn(1, cfg.robot_state_feature.shape[0], device="cuda")
    images = [torch.randn(1, *ft.shape, device="cuda") for ft in cfg.image_features.values()]

    onnx_path = os.path.join(out_dir, f"act_{precision}.onnx")
    print(f"[1/2] ONNX 내보내기 → {onnx_path}")
    with torch.no_grad():
        kw = dict(input_names=names, output_names=["actions"], opset_version=17, do_constant_folding=True)
        try:
            torch.onnx.export(wrapper, (state, *images), onnx_path, dynamo=False, **kw)
        except TypeError:  # dynamo 인자가 없는 옛 torch
            torch.onnx.export(wrapper, (state, *images), onnx_path, **kw)
    del wrapper, policy
    torch.cuda.empty_cache()

    print(f"[2/2] TensorRT {trt.__version__} 엔진 빌드 ({precision}, 몇 분 걸릴 수 있음)")
    logger = _logger(trt)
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
    engine_path = os.path.join(out_dir, f"act_{precision}.engine")
    with open(engine_path, "wb") as f:
        f.write(bytes(blob))
    meta = {"precision": precision, "tensorrt": trt.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "chunk_size": cfg.chunk_size,
            "action_dim": cfg.action_feature.shape[0], "inputs": names,
            "image_features": {k: list(ft.shape) for k, ft in cfg.image_features.items()},
            "weights_sha256_16": _weights_id(model_dir)}
    with open(os.path.join(out_dir, f"act_{precision}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"완료: {engine_path}  ({os.path.getsize(engine_path) / 2**20:.0f} MB)\n{json.dumps(meta, ensure_ascii=False)}")
    return engine_path


# ----------------------------------------------------------------------------- runtime
def _torch_dtype(trt, d):
    return {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16,
            trt.int32: torch.int32, trt.int64: torch.int64}[d]


class TRTACT(nn.Module):
    """ACT(nn.Module) 와 같은 호출 형태: model(batch) -> (actions (B, chunk, D) fp32, (None, None)).

    ACTPolicy.predict_action_chunk 가 self.model(batch)[0] 만 쓰므로, policy.model 자리에 끼우면
    select_action 의 행동 큐 / n_action_steps / temporal ensemble / 청크 이동평균은 원래 코드 그대로 동작한다.
    원래 PyTorch 모델은 self.torch_model 로 남겨 둔다 (학습 모드·배치 2 이상·입력 크기 불일치 때는 이쪽으로 계산).
    """

    def __init__(self, torch_model: nn.Module, engine_path: str, device: str = "cuda"):
        super().__init__()
        import tensorrt as trt

        self.torch_model = torch_model
        self.config = torch_model.config
        self.engine_path = engine_path
        self.use_trt = True  # False 로 바꾸면 PyTorch 로 계산 (비교용)
        self._image_keys = list(self.config.image_features)
        with open(engine_path, "rb") as f:
            self._engine = trt.Runtime(_logger(trt)).deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"엔진을 읽지 못함: {engine_path} (다른 GPU/TensorRT 버전에서 만든 엔진이면 이 PC 에서 다시 build)")
        self._ctx = self._engine.create_execution_context()
        self._device = torch.device(device)
        self._dtypes, self._shapes, self._in_names = {}, {}, []
        for i in range(self._engine.num_io_tensors):
            n = self._engine.get_tensor_name(i)
            self._dtypes[n] = _torch_dtype(trt, self._engine.get_tensor_dtype(n))
            self._shapes[n] = tuple(self._engine.get_tensor_shape(n))
            if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self._in_names.append(n)
        want = (self.config.chunk_size, self.config.action_feature.shape[0])
        if self._shapes["actions"][1:] != want or len(self._in_names) != 1 + len(self._image_keys):
            raise RuntimeError(f"엔진이 이 모델과 맞지 않음 (엔진 출력 {self._shapes['actions']}, 모델 {want}): 다시 build 하세요")
        self._out = torch.empty(self._shapes["actions"], dtype=self._dtypes["actions"], device=self._device)
        self._ctx.set_tensor_address("actions", self._out.data_ptr())
        self._stream = torch.cuda.Stream(self._device)  # TensorRT 는 기본 스트림이 아닌 전용 스트림에서 돌린다
        self._warned = False

    def _fallback(self, batch, why: str | None = None):
        if why and not self._warned:
            print(f"[trt_act] 경고: {why} → 이 입력은 PyTorch 로 계산합니다")
            self._warned = True
        return self.torch_model(batch)

    def forward(self, batch):
        from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

        if self.training or not self.use_trt:
            return self._fallback(batch)
        images = batch.get(OBS_IMAGES)
        if images is None:
            images = [batch[k] for k in self._image_keys]
        tensors = [batch[OBS_STATE], *images]
        for n, t in zip(self._in_names, tensors, strict=True):
            if tuple(t.shape) != self._shapes[n]:
                return self._fallback(batch, f"입력 '{n}' 크기 {tuple(t.shape)} 가 엔진 {self._shapes[n]} 과 다름")
        ins = [t.to(device=self._device, dtype=self._dtypes[n]).contiguous() for n, t in zip(self._in_names, tensors)]
        for n, t in zip(self._in_names, ins):
            self._ctx.set_tensor_address(n, t.data_ptr())
        cur = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(cur)  # 입력이 다 준비된 뒤에 실행
        if not self._ctx.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeError("TensorRT 실행 실패")
        cur.wait_stream(self._stream)  # 이후 PyTorch 연산은 TensorRT 가 끝난 뒤에
        return self._out.float().clone(), (None, None)  # 다음 호출이 self._out 을 덮어쓰므로 복사


def _set_model(policy, model: nn.Module):
    policy._modules["model"] = model


def disable_trt(policy):
    """enable_trt 를 되돌린다 (policy.model 을 원래 PyTorch ACT 로)."""
    if isinstance(policy.model, TRTACT):
        _set_model(policy, policy.model.torch_model)
    return policy


def enable_trt(policy, engine_path: str | None = None, model_dir: str | None = None, check_weights: bool = True):
    """로드된 ACTPolicy 의 policy.model 을 TensorRT 엔진(TRTACT)으로 교체한다.

    check_weights: 엔진 옆 json 에 적힌 가중치 해시가 model_dir 의 model.safetensors 와 다르면 에러
    (모델을 다시 학습하고 엔진을 다시 만들지 않은 경우를 잡는다).
    """
    if engine_path is None:
        engine_path = engine_path_for(model_dir)
    disable_trt(policy)
    meta_path = os.path.splitext(engine_path)[0] + ".json"
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
    if check_weights and model_dir and meta.get("weights_sha256_16") and \
            os.path.isfile(os.path.join(str(model_dir), "model.safetensors")):
        if meta["weights_sha256_16"] != _weights_id(str(model_dir)):
            raise RuntimeError(f"엔진이 지금 모델 가중치로 만든 것이 아님: {engine_path}\n"
                               f"다시: python trt_act.py build {model_dir}")
    dev = str(next(policy.parameters()).device)
    _set_model(policy, TRTACT(policy.model, engine_path, device=dev).eval())
    print(f"[trt_act] ACT → TensorRT ({os.path.basename(engine_path)}, {meta.get('precision', '?')})")
    return policy


# ----------------------------------------------------------------------------- data
def _load_frames(model_dir: str, dataset: str | None, n: int, seed: int = 0):
    """평가용 관측 n 개를 [(state (D,) np.float32, {카메라키: HWC uint8})] 로 돌려준다. dataset 이 없으면 난수."""
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(model_dir)
    keys = list(cfg.image_features)
    rng = np.random.default_rng(seed)
    if not dataset:
        print("  (--dataset 없음: 난수 영상으로 대신합니다. 실제 정확도는 --dataset 으로 확인하세요)")
        return [(rng.standard_normal(cfg.robot_state_feature.shape[0]).astype(np.float32) * 30,
                 {k: rng.integers(0, 256, (*cfg.image_features[k].shape[1:], 3), dtype=np.uint8) for k in keys})
                for _ in range(n)]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/trt_act_verify", root=os.path.abspath(dataset))
    idx = np.sort(rng.choice(len(ds), size=min(n, len(ds)), replace=False))
    out = []
    for i in idx:
        it = ds[int(i)]
        out.append((it["observation.state"].numpy().astype(np.float32),
                    {k: (it[k].permute(1, 2, 0) * 255).round().clamp(0, 255).to(torch.uint8).numpy() for k in keys}))
    return out


def _processors(policy, model_dir):
    from lerobot.policies.factory import make_pre_post_processors

    return make_pre_post_processors(policy.config, pretrained_path=model_dir)


def _preprocess(obs, pre, device):
    """predict_action 과 같은 전처리 → 정책에 들어가는 batch (GPU 텐서)."""
    from lerobot.policies.utils import prepare_observation_for_inference

    state, imgs = obs
    o = prepare_observation_for_inference({"observation.state": state, **imgs}, device, "", "so101_follower")
    return pre(o)


def _model_batch(policy, batch):
    from lerobot.utils.constants import OBS_IMAGES

    b = dict(batch)
    b[OBS_IMAGES] = [batch[k] for k in policy.config.image_features]
    return b


# ----------------------------------------------------------------------------- verify
def verify(model_dir: str, dataset: str | None = None, frames: int = 200, precision: str = DEFAULT_PRECISION,
           engine: str | None = None):
    """실제 데이터 프레임에서 PyTorch(fp32) 청크와 TensorRT 청크의 차이."""
    model_dir = os.path.abspath(model_dir)
    engine = engine or engine_path_for(model_dir, precision)
    dev = torch.device("cuda")
    policy = _load_policy(model_dir)
    pre, post = _processors(policy, model_dir)
    torch_model = policy.model
    enable_trt(policy, engine, model_dir=model_dir)
    trt_model = policy.model
    obs = _load_frames(model_dir, dataset, frames)
    dn, dd, worst = [], [], (0.0, -1)
    with torch.inference_mode():
        for i, o in enumerate(obs):
            b = _model_batch(policy, _preprocess(o, pre, dev))
            ref = torch_model(b)[0]
            out = trt_model(b)[0]
            if not torch.isfinite(out).all():
                raise RuntimeError(f"TensorRT 출력에 NaN/Inf (프레임 {i})")
            dn.append((out - ref).abs().cpu().numpy()[0])
            d = (post(out[0]) - post(ref[0])).abs().cpu().numpy()  # (chunk, D) 실제 단위
            dd.append(d)
            if d.max() > worst[0]:
                worst = (float(d.max()), i)
    dn, dd = np.stack(dn), np.stack(dd)  # (N, chunk, D)
    print(f"\n엔진 {os.path.basename(engine)} vs PyTorch fp32, 프레임 {len(obs)}개 × 청크 {dn.shape[1]} 스텝 × 행동 {dn.shape[2]}차원")
    print(f"  정규화 단위      : 최대 {dn.max():.5f}   평균 {dn.mean():.5f}")
    print(f"  실제 단위(°)     : 최대 {dd.max():.4f}   평균 {dd.mean():.4f}   99.9% {np.quantile(dd, 0.999):.4f}")
    print(f"  청크 첫 10 스텝(°): 최대 {dd[:, :10].max():.4f}   평균 {dd[:, :10].mean():.4f}")
    print("  관절별 최대(°)   : " + "  ".join(f"{v:.3f}" for v in dd.max(axis=(0, 1))))
    print(f"  (SO-101 은 관절 5개가 °, 마지막 그리퍼는 0~100 단위. 가장 큰 차이는 표본 {worst[1]}번)")
    return {"norm_max": float(dn.max()), "norm_mean": float(dn.mean()), "deg_max": float(dd.max()),
            "deg_mean": float(dd.mean())}


# ----------------------------------------------------------------------------- bench
def _stats(ms):
    ms = np.asarray(ms)
    return f"중앙값 {np.median(ms):6.2f}  평균 {ms.mean():6.2f}  p99 {np.quantile(ms, 0.99):6.2f}  최대 {ms.max():6.2f} ms"


def bench(model_dir: str, dataset: str | None = None, steps: int = 300, rounds: int = 3,
          precision: str = DEFAULT_PRECISION, engine: str | None = None):
    """(1) 신경망 forward 만, (2) predict_action 한 스텝 전체(전처리+청크 계산+후처리) 시간을 PyTorch / TensorRT 로 잰다.

    (2) 는 매 스텝 청크를 새로 계산하는 경우(= temporal ensemble, 또는 n_action_steps=1)의 스텝 시간이다.
    """
    from lerobot.common.control_utils import predict_action

    model_dir = os.path.abspath(model_dir)
    engine = engine or engine_path_for(model_dir, precision)
    dev = torch.device("cuda")
    policy = _load_policy(model_dir)
    pre, post = _processors(policy, model_dir)
    enable_trt(policy, engine, model_dir=model_dir)
    m = policy.model
    obs = _load_frames(model_dir, dataset, 32)
    with torch.inference_mode():
        batches = [_model_batch(policy, _preprocess(o, pre, dev)) for o in obs]

    def fwd(use_trt, n):
        m.use_trt = use_trt
        ts = []
        with torch.inference_mode():
            for i in range(n + 20):
                b = batches[i % len(batches)]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m(b)[0]
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
        return ts[20:]

    def step(use_trt, n):
        m.use_trt = use_trt
        ts = []
        for i in range(n + 20):
            state, imgs = obs[i % len(obs)]
            o = {"observation.state": state, **imgs}
            policy.reset()  # 큐를 비워 매번 청크를 새로 계산하게 한다
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            predict_action(o, policy, dev, pre, post, use_amp=False, task="", robot_type="so101_follower")
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        return ts[20:]

    res = {}
    for title, fn in [("신경망 forward 만 (GPU 텐서 입력 → 청크)", fwd),
                      ("predict_action 한 스텝 (uint8 영상 → 전처리 → 청크 → 후처리 → CPU)", step)]:
        print(f"\n{title}, {steps} 회 × {rounds} 번")
        for r in range(rounds):
            for name, flag in [("PyTorch fp32", False), ("TensorRT", True)]:
                ts = fn(flag, steps)
                res.setdefault((title, name), []).append(ts)
                print(f"  [{r + 1}] {name:13s} {_stats(ts)}")
        a = np.median(np.concatenate(res[(title, "PyTorch fp32")]))
        b = np.median(np.concatenate(res[(title, "TensorRT")]))
        print(f"  → 전체 중앙값 PyTorch {a:.2f} ms / TensorRT {b:.2f} ms  ({a / b:.2f}배)")
    m.use_trt = True
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    prec = dict(choices=["fp16", "mixed", "fp32"], default=DEFAULT_PRECISION)
    b = sub.add_parser("build")
    b.add_argument("model_dir")
    b.add_argument("--precision", **prec)
    b.add_argument("--workspace-gb", type=float, default=2.0)
    b.add_argument("--out-dir", default=None, help="엔진 저장 폴더 (기본 <model_dir>/trt)")
    for name in ("verify", "bench"):
        p = sub.add_parser(name)
        p.add_argument("model_dir")
        p.add_argument("--dataset", default=None, help="LeRobot 데이터셋 폴더 (없으면 난수 영상)")
        p.add_argument("--precision", **prec)
        p.add_argument("--engine", default=None, help="엔진 파일 (기본 <model_dir>/trt/act_<precision>.engine)")
        if name == "verify":
            p.add_argument("--frames", type=int, default=200)
        else:
            p.add_argument("--steps", type=int, default=300)
            p.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.model_dir, a.precision, a.workspace_gb, a.out_dir)
    elif a.cmd == "verify":
        verify(a.model_dir, a.dataset, a.frames, a.precision, a.engine)
    else:
        bench(a.model_dir, a.dataset, a.steps, a.rounds, a.precision, a.engine)


if __name__ == "__main__":
    main()
