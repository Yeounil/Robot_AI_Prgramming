#!/usr/bin/env bash
# 실행 PC 에서 한 번만: TensorRT 설치 → 엔진 빌드 → 정확도 검증 (→ 속도 비교)
#   bash diffusion/setup_diffusion.sh            # 설치 + 빌드 + 검증
#   bash diffusion/setup_diffusion.sh --bench    # 위 + 원본 LeRobot 과 속도 비교표
set -e
[ -n "$MODEL" ] && MODEL=$(cd "$MODEL" 2>/dev/null && pwd || echo "$MODEL")   # 상대 경로는 실행한 위치 기준
cd "$(dirname "$0")"
MODEL=${MODEL:-../model/Final_cube_diffusion}   # <저장소>/model/Final_cube_diffusion

if [ "${CONDA_DEFAULT_ENV}" != "lerobot" ]; then
  echo "[경고] conda 환경이 'lerobot' 이 아님 (현재: ${CONDA_DEFAULT_ENV:-없음}). 먼저: conda activate lerobot"
fi
python -c "import lerobot, torch; print(f'lerobot {lerobot.__version__} | torch {torch.__version__} | CUDA {torch.version.cuda} | GPU {torch.cuda.get_device_name()}')"
python -c "import diffusers" 2>/dev/null || { echo "[오류] diffusers 없음. Diffusion 정책 실행에 필요: pip install 'diffusers>=0.27,<0.40'"; exit 1; }

# TensorRT 는 pip 로만 설치 (시스템 설치·torch 변경 없음)
python -c "import tensorrt" 2>/dev/null || pip install tensorrt-cu12
python -c "import onnx" 2>/dev/null || pip install onnx
python -c "import tensorrt; print('TensorRT', tensorrt.__version__)"

python trt_diffusion.py build "$MODEL"
python trt_diffusion.py check "$MODEL"
if [ "$1" = "--bench" ]; then
  python bench_compare.py "$MODEL"
fi
echo "완료. 로봇 실행: bash diffusion/run_diffusion.sh"
