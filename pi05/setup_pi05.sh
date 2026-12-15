#!/usr/bin/env bash
# π0.5 (pi05) 실행 PC 에서 한 번만: 필요한 패키지 설치 → TensorRT 엔진 3개 빌드 → 속도·오차 측정. 로봇은 움직이지 않는다.
#   bash pi05/setup_pi05.sh                       # 모델: <저장소>/model/pi05_final
#   bash pi05/setup_pi05.sh /path/to/pi05_final   # 다른 모델 폴더 (config.json + model.safetensors 가 든 pretrained_model 폴더)
#   PYTHON=/path/to/python bash pi05/setup_pi05.sh   # 가상환경을 활성화하지 않고 파이썬을 직접 지정
#   SKIP_BENCH=1 bash pi05/setup_pi05.sh          # 마지막 측정 생략
# 모델이나 GPU 가 바뀌면 다시 실행한다 (엔진은 GPU·TensorRT 버전·가중치마다 따로 만들어야 한다).
set -e
MODEL=${1:-$MODEL}
[ -n "$MODEL" ] && MODEL=$(cd "$MODEL" 2>/dev/null && pwd || echo "$MODEL")   # 상대 경로는 실행한 위치 기준
cd "$(dirname "$0")"                                                   # 이 폴더(pi05/)에서 실행: _tf55/, paligemma_tokenizer/ 가 여기 생긴다
MODEL=${MODEL:-../model/pi05_final}
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8

[ -f "$MODEL/config.json" ] && [ -f "$MODEL/model.safetensors" ] || { echo "[오류] 모델 폴더가 아님 (config.json, model.safetensors 필요): $MODEL"; exit 1; }
grep -q '"type": *"pi05"' "$MODEL/config.json" || { echo "[오류] pi05 모델이 아님: $MODEL/config.json"; exit 1; }

"$PY" - <<'PYEOF'
import lerobot, torch
print(f"lerobot {lerobot.__version__} | torch {torch.__version__} | CUDA {torch.version.cuda} | GPU {torch.cuda.get_device_name()} "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f}GB")
if tuple(int(x) for x in lerobot.__version__.split(".")[:3]) < (0, 6, 1):
    print("[경고] LeRobot 0.6.1 미만입니다. lerobot-rollout 과 pi05 최적화 경로는 0.6.1 에서 확인했습니다: pip install -U 'lerobot[pi]==0.6.1'")
PYEOF

# pip 가 없는 uv 가상환경이면 uv pip 를 쓴다
if "$PY" -m pip --version >/dev/null 2>&1; then PIP=("$PY" -m pip install); else PIP=(uv pip install --python "$PY"); fi
CU=$("$PY" -c "import torch; print('cu13' if torch.version.cuda.startswith('13') else 'cu12')")
"$PY" -c "import accelerate" 2>/dev/null || "${PIP[@]}" "accelerate>=1.14,<2"
"$PY" -c "import onnx" 2>/dev/null || "${PIP[@]}" onnx
"$PY" -c "import tensorrt" 2>/dev/null || "${PIP[@]}" "tensorrt-$CU"
"$PY" -c "import tensorrt; print('TensorRT', tensorrt.__version__)"

# pi05 는 transformers 5.4~5.5 가 필요하다. 환경의 버전이 다르면 옆 폴더(_tf55)에만 설치한다 (기존 환경은 건드리지 않는다)
if ! "$PY" -c "from importlib.metadata import version as v; a=tuple(int(x) for x in v('transformers').split('.')[:2]); raise SystemExit(0 if (5,4)<=a<(5,6) else 1)" 2>/dev/null; then
  [ -d _tf55/transformers ] || "${PIP[@]}" --target _tf55 --no-deps "transformers>=5.4,<5.6"
fi

# 토크나이저: 원본 저장소(google/paligemma-3b-pt-224)가 승인제다. 이 폴더의 사본이 있으면 그것을 쓴다
if [ ! -f paligemma_tokenizer/tokenizer.json ]; then
  "$PY" -c "from huggingface_hub import snapshot_download as d; d('google/paligemma-3b-pt-224', allow_patterns=['*.json'], local_dir='paligemma_tokenizer')" 2>/dev/null \
    && echo "토크나이저를 paligemma_tokenizer/ 에 내려받음" \
    || { rm -rf paligemma_tokenizer; echo "[오류] 토크나이저가 없습니다. 둘 중 하나를 하세요:"; \
         echo "  (1) 다른 PC 의 pi05/paligemma_tokenizer 폴더(17MB)를 이 폴더로 복사"; \
         echo "  (2) https://huggingface.co/google/paligemma-3b-pt-224 에서 이용 승인 후 'hf auth login', 다시 실행"; exit 1; }
fi

# 엔진은 부분마다 새 프로세스로 만든다 (메모리를 나눠 쓴다). 지난 빌드가 남긴 임시 파일은 먼저 지운다
mkdir -p "$MODEL/trt"
find "$MODEL/trt" -maxdepth 1 -type f ! -name '*.engine' ! -name '*.json' -delete
"$PY" trt_pi05.py build "$MODEL" --part step
"$PY" trt_pi05.py build "$MODEL" --part vision
# 언어 앞부분 엔진(3.6GB)은 빌드 때 RAM 을 약 10GB 쓴다. 실패해도 나머지 엔진으로 실행된다 (그 부분만 PyTorch)
if ! "$PY" trt_pi05.py build "$MODEL" --part prefix; then
  find "$MODEL/trt" -maxdepth 1 -type f ! -name '*.engine' ! -name '*.json' -delete
  rm -f "$MODEL/trt/pi05_prefix_fp16.engine" "$MODEL/trt/pi05_prefix_fp16.json"
  echo "[경고] 언어 앞부분 엔진을 만들지 못했습니다 (RAM 이 16GB 미만이면 메모리 부족일 수 있음). 이 부분은 PyTorch 로 실행됩니다."
fi
[ "$SKIP_BENCH" = "1" ] || "$PY" trt_pi05.py bench "$MODEL"
echo "완료. 로봇 실행: bash pi05/run_pi05.sh  (모델이 다른 곳이면 MODEL=$MODEL bash pi05/run_pi05.sh)"
