"""π0.5 (pi05) 를 8~12GB GPU 에서 돌리기 위한 로딩·추론 최적화. common/lerobot_trt.py 가 불러 쓴다.

하는 일
  1. 로딩: 빈 뼈대를 만든 뒤 가중치를 텐서 하나씩 GPU 로 바로 올린다 (RAM 을 거의 쓰지 않는다. 그대로 읽으면 RAM 약 30GB).
  2. 정밀도 (PI05_PRECISION)
       lerobot : LeRobot 과 같은 dtype (언어·행동 bf16, 영상 인코더·정규화 층 fp32). 결과가 원본과 같다. 약 7.5GB
       bf16    : 전부 bf16 + autocast. 약 5.9GB (8GB GPU 용)
       auto    : (기본) GPU 메모리가 11GB 이상이면 lerobot, 아니면 bf16
     엔진 3개를 다 쓰면 PyTorch 에 남는 것은 작은 투영층뿐이라 이 설정의 영향은 거의 없다.
  3. 단어 표(1GB, PI05_EMB=cpu|gpu|auto): 한 번에 수십 줄만 읽으므로 bf16 모드에서는 CPU 에 둔다.
  4. 언어 토큰 패딩 제거: 200 칸으로 채운 빈 칸을 잘라 낸다. 가려지는 칸이라 결과는 같고 계산만 준다.
  5. 가벼운 추론 경로 (PI05_FAST=0 으로 끔): 카메라 영상을 한 번에 인코딩하고, 가릴 칸이 없으므로 마스크·캐시 복사 없이
     층을 직접 돈다. 계산식은 원본과 같다 (softmax 만 bf16 커널을 써서 오차는 반정밀도 잡음 수준).
  6. 다듬기 단계를 TensorRT 엔진으로 (trt_pi05.py build 로 만든 <모델>/trt/pi05_step_fp16.engine 이 있으면 자동, PI05_TRT=0 으로 끔).
     RTC(--inference.type=rtc)는 미분이 필요해 엔진을 쓰지 않는다.
  7. PI05_STEPS=N : 행동 다듬기 횟수 (학습 설정 기본 10).

transformers 는 5.4~5.5 가 필요하다 (use_tf55 참고).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP32 = ("vision_tower", "multi_modal_projector", "input_layernorm", "post_attention_layernorm", "model.norm")
EMB_KEYS = ("paligemma.lm_head.weight", "language_model.embed_tokens.weight")


def use_tf55():
    """설치된 transformers 가 5.4~5.5 가 아니면 이 폴더의 _tf55 를 먼저 쓰게 한다. transformers 를 import 하기 전에 불러야 한다."""
    from importlib.metadata import version

    try:
        v = tuple(int(x) for x in version("transformers").split(".")[:2])
    except Exception:
        v = (0, 0)
    if (5, 4) <= v < (5, 6):
        return
    side = os.path.join(HERE, "_tf55")
    if os.path.isdir(os.path.join(side, "transformers")):
        sys.path.insert(0, side)
        print(f"[pi05] transformers {'.'.join(map(str, v))} 대신 _tf55 폴더의 5.5 를 사용")
        return
    sys.exit(
        f"[pi05] transformers {'.'.join(map(str, v))} 로는 pi05 가 돌지 않습니다 (5.4~5.5 필요). 한 번만 실행:\n"
        f'  "{sys.executable}" -m pip install --target "{side}" --no-deps "transformers>=5.4,<5.6"\n'
        f'  (uv 환경이면: uv pip install --python "{sys.executable}" --target "{side}" --no-deps "transformers>=5.4,<5.6")\n'
        "  리눅스는 bash setup_pi05.sh 가 이것까지 해 준다."
    )


class _Reader:
    """safetensors 파일에서 텐서를 하나씩 읽는다. 파일 전체를 메모리에 매핑하지 않는다
    (리눅스는 RAM 보다 큰 파일의 매핑을 거부할 수 있다: 'unable to mmap ... Cannot allocate memory')."""

    def __init__(self, path):
        import json
        import struct

        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.meta = {k: v for k, v in json.loads(self.f.read(n)).items() if k != "__metadata__"}
        self.base = 8 + n

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def keys(self):
        return list(self.meta)

    def get_tensor(self, name):
        import torch

        m = self.meta[name]
        dt = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.int16, "I64": torch.int64,
              "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}[m["dtype"]]
        a, b = m["data_offsets"]
        self.f.seek(self.base + a)
        buf = bytearray(self.f.read(b - a))
        t = torch.frombuffer(buf, dtype=dt) if buf else torch.empty(0, dtype=dt)
        if m["dtype"] == "BF16":
            t = t.view(torch.bfloat16)
        return t.reshape(m["shape"])


def _mode(total_gb):
    p = (os.environ.get("PI05_PRECISION") or "auto").lower()
    if p == "auto":
        p = "lerobot" if total_gb >= 11 else "bf16"
    e = (os.environ.get("PI05_EMB") or "auto").lower()
    if e == "auto":
        e = "gpu" if p == "lerobot" else "cpu"
    return p, e


def load(cls, path, config=None, only=None, only_dtype=None, **kwargs):
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device

    from lerobot.configs.policies import PreTrainedConfig

    t0 = time.time()
    if config is None:
        config = PreTrainedConfig.from_pretrained(path)
    config.device = "cuda"
    precision, emb_where = _mode(torch.cuda.get_device_properties(0).total_memory / 2**30)
    file = os.path.join(str(path), "model.safetensors")
    if not os.path.isfile(file):
        from huggingface_hub import hf_hub_download

        file = hf_hub_download(str(path), "model.safetensors", revision=kwargs.get("revision"))

    # 쓸 수 있는 엔진을 먼저 정한다. 엔진이 대신하는 층의 가중치는 PyTorch 쪽에 아예 올리지 않는다 (PI05_KEEP_TORCH=1 이면 올림).
    # 둘 다 올리면 12GB 에서도 넘친다. 올렸다 내려도 안 된다: 그 사이 전용 메모리가 넘쳐 윈도우에서는 엔진이
    # 공유 메모리로 밀려나 몇 배 느려지고, 리눅스에서는 메모리 부족으로 죽는다.
    eng_step = eng_vis = eng_pre = False
    rtc = any("inference.type=rtc" in a for a in sys.argv)
    if not only and os.environ.get("PI05_FAST") != "0" and os.environ.get("PI05_TRT") != "0" and os.path.isdir(str(path)):
        try:
            import trt_pi05

            eng_step = not rtc and trt_pi05.usable(str(path), "step")
            eng_vis = os.environ.get("PI05_TRT_VISION") != "0" and trt_pi05.usable(str(path), "vision")
            eng_pre = eng_step and os.environ.get("PI05_TRT_PREFIX") != "0" and trt_pi05.usable(str(path), "prefix")
            if not eng_step and not rtc:
                print(f"[pi05] 다듬기 엔진 없음(또는 다른 가중치) → PyTorch 로 실행. 엔진: python trt_pi05.py build {path}")
        except Exception as e:
            print(f"[pi05] TensorRT 를 쓰지 못함 → PyTorch 로 실행: {e}")
    drop = os.environ.get("PI05_KEEP_TORCH") != "1"

    def dropped(name):
        if not drop:
            return False
        if eng_step and "gemma_expert.model.layers." in name:
            return True
        if eng_pre and "language_model.layers." in name:
            return True
        return eng_vis and "vision_tower" in name and ".encoder.layers." in name

    orig_to = torch.nn.Module.to
    torch.nn.Module.to = lambda self, *a, **k: self          # 빈 뼈대에서는 .to 가 실패한다
    try:
        with init_empty_weights():
            policy = cls(config)
    finally:
        torch.nn.Module.to = orig_to

    def dtype_of(name):
        if only:
            return only_dtype or torch.float32
        if precision == "bf16":
            return torch.bfloat16
        if "paligemma_with_expert" not in name or any(s in name for s in KEEP32):
            return torch.float32
        return torch.bfloat16

    names = dict(policy.named_parameters())
    names.update(dict(policy.named_buffers()))
    table, skipped, adarms = None, [], {}
    with _Reader(file) as f:
        for k in f.keys():
            k2 = k if k.startswith("model.") else "model." + k
            k2 = k2.replace("action_time_mlp_in.", "time_mlp_in.").replace("action_time_mlp_out.", "time_mlp_out.")
            if only and not any(s in k2 for s in only):       # 엔진을 만들 때: 행동 생성기만 올린다
                continue
            if k2.endswith(EMB_KEYS):                          # 단어 표: lm_head 와 embed_tokens 가 같은 값이다
                if table is None:
                    table = f.get_tensor(k).to(dtype_of(k2))
                continue
            if k2 not in names:
                alt = k2.replace(".vision_tower.vision_model.", ".vision_tower.")
                if alt == k2:
                    alt = k2.replace(".vision_tower.", ".vision_tower.vision_model.")
                k2 = alt
            if k2 not in names:
                skipped.append(k)
                continue
            if dropped(k2):
                if ".dense." in k2 and "gemma_expert.model.layers." in k2:      # 시간 조건 계산용 (작다): CPU 에 둔다
                    adarms[k2] = f.get_tensor(k).float()
                continue
            t = f.get_tensor(k)
            if t.is_floating_point():
                t = t.to(dtype_of(k2))
            set_module_tensor_to_device(policy, k2, "cuda", value=t, dtype=t.dtype)
            del t
    for mod in policy.modules():                               # 저장되지 않는 버퍼는 뼈대를 만들 때 CPU 에 생긴다
        for bn, b in mod._buffers.items():
            if b is not None and b.device.type != "cuda":
                mod._buffers[bn] = torch.zeros(b.shape, dtype=b.dtype, device="cuda") if b.is_meta else b.cuda()
    if only:
        return policy.eval()
    pwe = policy.model.paligemma_with_expert
    if drop and eng_step:
        pre = "model.paligemma_with_expert.gemma_expert.model.layers."
        policy.model._adarms = [
            (adarms[f"{pre}{i}.{nm}.dense.weight"], adarms[f"{pre}{i}.{nm}.dense.bias"])
            for i in range(len(pwe.gemma_expert.model.layers))
            for nm in ("input_layernorm", "post_attention_layernorm")
        ]
        del pwe.gemma_expert.model.layers[:]
    if drop and eng_pre:
        del pwe.paligemma.model.language_model.layers[:]
    if drop and eng_vis:
        vt = pwe.paligemma.model.vision_tower
        del getattr(vt, "vision_model", vt).encoder.layers[:]
    if table is None:
        raise RuntimeError(f"[pi05] 단어 표가 파일에 없습니다: {file}")

    pg = policy.model.paligemma_with_expert.paligemma
    emb = pg.model.language_model.embed_tokens
    if emb_where == "gpu":
        w = torch.nn.Parameter(table.cuda(), requires_grad=False)
    else:                                                      # 표는 모듈 밖 CPU 텐서로 두고, 찾은 줄만 GPU 로 보낸다
        w = torch.nn.Parameter(torch.zeros(1, table.shape[1], dtype=table.dtype, device="cuda"), requires_grad=False)
        emb.forward = lambda ids, _t=table, _f=torch.nn.functional.embedding: _f(ids.cpu(), _t).to(ids.device)
    emb.weight = w
    pg.lm_head.weight = w

    empty = [k for k, v in policy.named_parameters() if v.is_meta]
    if empty:
        raise RuntimeError(f"[pi05] 가중치 {len(empty)}개가 파일에 없습니다 (transformers 버전 확인): {empty[:4]}")
    if skipped:
        print(f"[pi05] 모델에 없는 키 {len(skipped)}개는 건너뜀: {skipped[:3]}")
    policy._pi05_precision = precision
    steps = int(os.environ.get("PI05_STEPS") or 0)
    if steps > 0:
        policy.config.num_inference_steps = steps
    if os.environ.get("PI05_FAST") != "0":
        m, orig = policy.model, policy.model.sample_actions
        m.sample_actions = lambda *a, **k: fast_sample_actions(m, orig, *a, **k)
        try:
            if eng_step or eng_vis:
                import trt_pi05

                if eng_step:
                    trt_pi05.enable(policy, str(path))
                if eng_vis:
                    trt_pi05.enable_vision(policy, str(path))
                if eng_pre:
                    trt_pi05.enable_prefix(policy, str(path))
        except Exception as e:
            if drop:
                raise
            print(f"[pi05] TensorRT 엔진을 쓰지 못함 → PyTorch 로 실행: {e}")
    policy.eval()
    torch.cuda.empty_cache()
    if os.environ.get("PI05_WARMUP") != "0":                  # 첫 추론은 1초쯤 걸린다. 로봇이 움직이기 전에 미리 치른다
        try:
            _warmup(policy)
        except Exception as e:
            print(f"[pi05] 예열 건너뜀: {e}")
    print(
        f"[pi05] {time.time() - t0:.0f}초에 로딩 | 정밀도 {precision}, 단어 표 {emb_where} | "
        f"GPU {torch.cuda.memory_allocated() / 2**30:.2f} GB | 다듬기 {policy.config.num_inference_steps}회"
    )
    return policy


def _warmup(policy):
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    cfg = policy.config
    batch = {k: torch.zeros(1, *ft.shape, device="cuda") for k, ft in cfg.image_features.items()}
    batch[OBS_LANGUAGE_TOKENS] = torch.full((1, 48), 5, dtype=torch.long, device="cuda")
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones(1, 48, dtype=torch.bool, device="cuda")
    for _ in range(2):
        with torch.inference_mode():
            type(policy).predict_action_chunk(policy, batch)
    torch.cuda.synchronize()


def trim(tokens, masks):
    """오른쪽 패딩을 잘라 낸다 (배치 안에서 가장 긴 문장 길이까지)."""
    n = max(int(masks.sum(dim=1).max().item()), 1)
    return tokens[:, :n], masks[:, :n]


def _layers(layers, h, cos, sin, cond=None, past=None, need_out=True):
    """Gemma 층 묶음을 마스크 없이 돈다. past 가 없으면 층마다 (k, v) 를 모아 돌려주고, 있으면 그 뒤에 이어 붙여 본다."""
    import torch
    import torch.nn.functional as F
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

    kv, last = [], len(layers) - 1
    for i, layer in enumerate(layers):
        a = layer.self_attn
        x, gate = layer.input_layernorm(h, cond=cond)
        b, t, _ = x.shape
        q = a.q_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2)
        k = a.k_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2)
        v = a.v_proj(x).view(b, t, -1, a.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past is None:
            kv.append((k, v))
            if i == last and not need_out:      # 앞부분은 (k, v) 만 쓰므로 마지막 층의 나머지는 계산하지 않는다
                break
        else:
            k, v = torch.cat([past[i][0], k], 2), torch.cat([past[i][1], v], 2)
        heads = q.shape[1]
        o = F.scaled_dot_product_attention(q, k.expand(-1, heads, -1, -1), v.expand(-1, heads, -1, -1))
        o = a.o_proj(o.transpose(1, 2).reshape(b, t, -1))
        h = h + o if gate is None else h + o * gate
        x, gate = layer.post_attention_layernorm(h, cond=cond)
        m = layer.mlp(x)
        h = h + m if gate is None else h + m * gate
    return h, kv


def fast_sample_actions(model, orig, images, img_masks, tokens, masks, noise=None, num_steps=None, **kwargs):
    """PI05Pytorch.sample_actions 와 같은 계산. 가려야 할 칸(빈 카메라, 패딩)이 있으면 원본으로 넘긴다."""
    import torch
    from lerobot.policies.common.flow_matching import euler_integrate

    if not (bool(masks.all()) and all(bool(m.all()) for m in img_masks)) or len({i.shape for i in images}) != 1:
        return orig(images, img_masks, tokens, masks, noise=noise, num_steps=num_steps, **kwargs)
    cfg, pwe = model.config, model.paligemma_with_expert
    lm, ex = pwe.paligemma.model.language_model, pwe.gemma_expert.model
    bsize, device = tokens.shape[0], tokens.device
    if num_steps is None:
        num_steps = cfg.num_inference_steps
    if noise is None:
        noise = model.sample_noise((bsize, cfg.chunk_size, cfg.max_action_dim), device)

    tv = getattr(model, "_trt_vision", None)
    if tv is not None and tv.fits(len(images) * bsize):
        img = tv(torch.cat(images, 0))
    else:
        img = pwe.embed_image(torch.cat(images, 0))                               # 카메라 전부를 한 번에
    img = img.view(len(images), bsize, *img.shape[1:]).transpose(0, 1).reshape(bsize, -1, img.shape[-1])
    lang = pwe.embed_language_tokens(tokens)
    trt, tp = getattr(model, "_trt_step", None), getattr(model, "_trt_prefix", None)
    wdt = model.action_in_proj.weight.dtype if not len(ex.layers) else ex.layers[0].self_attn.q_proj.weight.dtype
    h = torch.cat([img.to(wdt), lang.to(wdt)], 1)
    plen = h.shape[1]
    cos, sin = lm.rotary_emb(h, torch.arange(plen, device=device)[None].expand(bsize, -1))
    use_trt = trt is not None and bsize == 1 and trt.fits(plen) and not model._rtc_enabled()
    if use_trt and tp is not None and tp.fits(plen):
        K, V = tp(h, cos, sin)                                                    # 다듬기 엔진의 입력 형식 그대로 나온다
    else:
        if not len(lm.layers):
            raise RuntimeError("[pi05] 이 입력은 엔진 범위를 벗어났고 PyTorch 층은 내려 둔 상태입니다 (PI05_TRT=0 으로 실행)")
        _, past = _layers(lm.layers, h, cos, sin, need_out=False)
    pos = plen + torch.arange(cfg.chunk_size, device=device)[None].expand(bsize, -1)
    cos2, sin2 = ex.rotary_emb(h[:, :1], pos)

    if use_trt:
        from lerobot.policies.pi05.modeling_pi05 import create_sinusoidal_pos_embedding

        if tp is None or not tp.fits(plen):
            K, V = torch.stack([k for k, _ in past]), torch.stack([v for _, v in past])
        trt.bind(cos=cos2, sin=sin2, K=K, V=V)
        width = model.action_in_proj.out_features

        import torch.nn.functional as F

        import trt_pi05

        cache = model.__dict__.setdefault("_mod_cache", {})

        def step(x_t, timestep):
            key = round(float(timestep[0]), 6)                # 시간 조건은 시각에만 달려 있다: 처음 한 번만 계산
            if key not in cache:
                te = create_sinusoidal_pos_embedding(
                    timestep, width, min_period=cfg.min_period, max_period=cfg.max_period, device=device
                ).type(timestep.dtype)
                cond = F.silu(model.time_mlp_out(F.silu(model.time_mlp_in(te))))
                cache[key] = trt_pi05.mods_for(model, cond).clone()
            return trt.run(x_t.float(), cache[key])

        return euler_integrate(step, noise, num_steps)
    if not len(ex.layers):
        raise RuntimeError("[pi05] 이 입력은 엔진 범위를 벗어났고 PyTorch 층은 내려 둔 상태입니다 (PI05_TRT=0 으로 실행)")

    def step(x_t, timestep):
        emb, _, _, cond = model.embed_suffix(x_t, timestep)
        out, _ = _layers(ex.layers, emb.to(wdt), cos2, sin2, cond=cond, past=past)
        out, _ = ex.norm(out, cond)
        return model.action_out_proj(out[:, -cfg.chunk_size :].to(torch.float32))

    return euler_integrate(
        step, noise, num_steps,
        rtc_processor=model.rtc_processor, rtc_enabled=model._rtc_enabled(),
        inference_delay=kwargs.get("inference_delay"), prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
        execution_horizon=kwargs.get("execution_horizon"),
    )


def install():
    try:
        import torch
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    except Exception as e:
        print(f"[pi05] 최적화 건너뜀: {e}")
        return
    if getattr(PI05Policy, "_fast_installed", False) or not torch.cuda.is_available():
        return
    try:                                                       # 가벼운 경로가 쓰는 LeRobot 내부 함수 (0.6.1 기준)
        from lerobot.policies.common.flow_matching import euler_integrate  # noqa: F401
        from lerobot.policies.pi05.modeling_pi05 import create_sinusoidal_pos_embedding  # noqa: F401
    except Exception as e:
        os.environ["PI05_FAST"] = "0"
        print(f"[pi05] 이 LeRobot 버전에서는 가벼운 경로·엔진을 쓰지 못함 (0.6.1 권장) → 로딩 최적화만 적용: {e}")
    tok_dir = os.path.join(HERE, "paligemma_tokenizer")       # 토크나이저 저장소는 승인제라, 이 폴더에 사본이 있으면 그것을 쓴다
    if os.path.isfile(os.path.join(tok_dir, "tokenizer.json")):
        from transformers import AutoTokenizer

        orig_tok = AutoTokenizer.from_pretrained.__func__

        def tok_from_pretrained(cls, name, *a, **k):
            return orig_tok(cls, tok_dir if str(name) == "google/paligemma-3b-pt-224" else name, *a, **k)

        AutoTokenizer.from_pretrained = classmethod(tok_from_pretrained)
    orig_chunk = PI05Policy.predict_action_chunk

    def predict_action_chunk(self, batch, **kwargs):
        if os.environ.get("PI05_TRIM") != "0":
            batch = dict(batch)
            batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK] = trim(
                batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
            )
        if getattr(self, "_pi05_precision", "lerobot") == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return orig_chunk(self, batch, **kwargs).float()
        return orig_chunk(self, batch, **kwargs)

    PI05Policy.predict_action_chunk = predict_action_chunk
    PI05Policy.from_pretrained = classmethod(load)
    PI05Policy._fast_installed = True
