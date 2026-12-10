# Diffusion Policy TensorRT 가속

LeRobot으로 학습한 Diffusion Policy 체크포인트(`config.json` + `model.safetensors`)를 그대로 쓴다. 재학습이나 LeRobot 버전 변경은 필요 없다. 바꾸는 것은 두 가지다.

1. **UNet → TensorRT fp16 엔진.** 추론 시간의 대부분이 UNet이다. 청크 하나를 만들 때 디노이징 단계 수만큼 반복 호출되기 때문이다.
2. **디노이징 DDPM 100스텝 → DDIM 10스텝.** 재학습 없이 추론할 때만 바꾸는 설정이다.

이미지 인코더(ResNet18)는 청크당 한 번, 수 ms라서 PyTorch로 둔다.

## 측정 결과 (RTX 5060 8GB, Windows, `Final_cube_diffusion`)

| 설정 | 청크 1개 생성 | 시연 대비 관절 오차 (에피소드 3개 평균, 도) |
|---|---|---|
| PyTorch, DDPM 100 (원래 설정) | 1349 ms | 0.95 |
| TensorRT, DDPM 100 | 215 ms | 0.95 |
| PyTorch, DDIM 10 | 141 ms | 1.29 |
| **TensorRT, DDIM 10 (기본)** | **27 ms** | **1.29** |

- TensorRT fp16과 PyTorch의 출력 차이는 0.2% 이하다. 데이터셋 영상으로 잰 행동 오차는 소수 둘째 자리까지 같았다.
- 청크 하나는 32스텝, 30 fps 기준 1.07초 분량이다. DDIM 10이면 한 프레임(33 ms) 안에 다음 청크가 나와서 로봇이 멈칫하지 않는다.

## 실행 PC (Ubuntu 22.04, conda `lerobot`, PyTorch 2.9.1 cu128)에서 할 일

### 1. TensorRT 설치 (한 번만)

시스템 설치 없이 pip로 설치한다.

```bash
conda activate lerobot
pip install tensorrt-cu12 onnx
python -c "import tensorrt; print(tensorrt.__version__)"
```

### 2. 엔진 빌드 (GPU당 한 번, 1~3분)

엔진은 빌드한 GPU와 TensorRT 버전에서만 동작한다. 반드시 로봇을 돌릴 PC에서 만든다.

```bash
cd trt_diffusion
python trt_diffusion.py build ~/경로/Final_cube_diffusion
# → Final_cube_diffusion/trt/unet_fp16.engine 생성
```

### 3. 검증 (선택, 30초)

```bash
python trt_diffusion.py check ~/경로/Final_cube_diffusion
```

`UNet 1회 출력 상대오차`가 0.01 이하이면 정상이다. 그 아래에 PyTorch 대비 속도가 표로 나온다.

### 4. 로봇 실행

평소 쓰던 `lerobot-record` 명령에서 앞부분만 `python lerobot_trt.py record`로 바꾼다. 나머지 인자는 그대로다.

```bash
python lerobot_trt.py record \
  --robot.type=so101_follower --robot.port=/dev/ttyACM1 \
  --robot.cameras="{ ... 평소와 동일 ... }" \
  --policy.path=~/경로/Final_cube_diffusion \
  --dataset.repo_id=<계정>/eval_cube ... (평소 인자 그대로)
```

실행 로그에 `[trt_diffusion] UNet → TensorRT (unet_fp16.engine), DDIMScheduler 10 steps`가 보이면 적용된 것이다.

### 옵션 (환경변수)

| 변수 | 기본 | 설명 |
|---|---|---|
| `TRT_SCHEDULER` | `DDIM` | `DDPM`으로 바꾸면 학습 설정 그대로 실행 (215 ms, 조금 더 정확) |
| `TRT_STEPS` | 10 (DDPM이면 100) | 디노이징 단계 수. 정확도를 조금 올리려면 DDIM 20 |
| `TRT_ENGINE` | `<policy.path>/trt/unet_fp16.engine` | 엔진 경로 직접 지정 |
| `TRT_DISABLE` | – | `1`이면 TensorRT 없이 원래 PyTorch로 실행 (비교용) |

예: `TRT_STEPS=20 python lerobot_trt.py record ...`

## 문제 해결

- **`엔진을 읽지 못함`:** 다른 PC나 다른 TensorRT 버전에서 만든 엔진이다. 그 PC에서 `build`를 다시 실행한다.
- **`ModuleNotFoundError: tensorrt`:** `conda activate lerobot` 상태에서 `pip install tensorrt-cu12`를 실행한다.
- **`No module named diffusers`:** `pip install 'lerobot[diffusion]'`을 실행한다. Diffusion 정책 자체가 필요로 하는 패키지다.
- **배치 크기 오류:** 엔진은 배치 1 전용이다. 실물 로봇 실행은 항상 배치 1이다.

## 파일

- `trt_diffusion.py`: 엔진 빌드(`build`), 검증(`check`), 런타임(`TRTUNet`, `enable_trt`)
- `lerobot_trt.py`: `lerobot-record`/`lerobot-rollout` 실행기. `DiffusionPolicy.from_pretrained`에 TensorRT 교체를 끼워 넣는다.
- `bench_compare.py`: 로봇 없이 원본 LeRobot(PyTorch)과 TensorRT의 추론 속도를 비교한다. 30 fps 루프에서 멈춤 시간과 실제 제어 주기도 계산한다. 사용법: `python bench_compare.py <모델 폴더>`
