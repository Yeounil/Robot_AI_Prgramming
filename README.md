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

## 폴더 구성

```
diffusion_tensorrt/
├── model/Final_cube_diffusion/   학습된 Diffusion 체크포인트 (git 에는 안 올라감)
├── setup_build.sh                실행 PC 에서 한 번: TensorRT 설치 → 엔진 빌드 → 검증
├── run_robot.sh                  실물 로봇 실행 (포트·카메라 변수만 수정)
├── trt_diffusion.py              엔진 빌드(build)·검증(check)·런타임(enable_trt)
├── lerobot_trt.py                lerobot-rollout / lerobot-record 실행기
└── bench_compare.py              로봇 없이 원본 LeRobot 대비 속도 비교
```

## 실행 PC (Ubuntu 22.04, conda `lerobot`, PyTorch 2.9.1 cu128)에서 할 일

이 폴더를 통째로 실행 PC에 복사한다. 그다음 아래 순서대로 진행한다.

### 1. 설치·엔진 빌드·검증 (한 번만, 2~5분)

```bash
conda activate lerobot
cd diffusion_tensorrt
bash setup_build.sh            # 원본 대비 속도표까지 보려면: bash setup_build.sh --bench
```

- `pip install tensorrt-cu12 onnx`만 추가로 설치한다. torch와 lerobot 버전은 건드리지 않는다.
- 엔진은 빌드한 GPU와 TensorRT 버전에서만 동작한다. 그래서 반드시 로봇을 돌릴 PC에서 만든다. 결과물은 `model/Final_cube_diffusion/trt/unet_fp16.engine`이다.
- `UNet 1회 출력 상대오차`가 0.01 이하이면 정상이다.

### 2. 로봇 실행

`run_robot.sh` 위쪽의 변수를 자기 환경에 맞게 고친 뒤 실행한다. 고칠 변수는 포트, `robot.id`, 카메라 장치 번호, 작업 시간이다.

```bash
bash run_robot.sh
```

- 실행할 명령은 스크립트가 고른다. `lerobot-rollout`이 있으면 그것을 쓰고, 없으면 `lerobot-record`를 쓴다. LeRobot 0.6.1부터 정책 실행은 rollout이 맡는다.
- 실행 로그에 `[trt_diffusion] UNet → TensorRT (unet_fp16.engine), DDIMScheduler 10 steps`가 보이면 TensorRT가 적용된 것이다.
- **카메라 이름 주의:** 학습 데이터는 `overhead`에 그리퍼 카메라, `wrist`에 위쪽 카메라가 녹화되어 있다. 스크립트도 이 순서로 연결한다.
- 직접 명령을 쓰고 싶다면, 평소 명령 앞에 `python lerobot_trt.py rollout`(또는 `record`)을 붙이면 된다. 나머지 인자는 그대로다.

### 옵션 (환경변수)

| 변수 | 기본 | 설명 |
|---|---|---|
| `TRT_SCHEDULER` | `DDIM` | `DDPM`으로 바꾸면 학습 설정 그대로 실행 (215 ms, 조금 더 정확) |
| `TRT_STEPS` | 10 (DDPM이면 100) | 디노이징 단계 수. 정확도를 조금 올리려면 DDIM 20 |
| `TRT_ENGINE` | `<policy.path>/trt/unet_fp16.engine` | 엔진 경로 직접 지정 |
| `TRT_ENCODER_FP16` | `0` | `1`이면 이미지 인코더(ResNet18)도 fp16 autocast로 실행. 원본 480×640 모델에서 인코더가 10.1 → 7.1 ms (RTX 5060) |
| `TRT_DISABLE` | – | `1`이면 TensorRT 없이 원래 PyTorch로 실행 (비교용) |

예: `TRT_STEPS=20 bash run_robot.sh` / `TRT_DISABLE=1 bash run_robot.sh`

## 문제 해결

- **`엔진을 읽지 못함`:** 다른 PC나 다른 TensorRT 버전에서 만든 엔진이다. 그 PC에서 `build`를 다시 실행한다.
- **`ModuleNotFoundError: tensorrt`:** `conda activate lerobot` 상태에서 `pip install tensorrt-cu12`를 실행한다.
- **`No module named diffusers`:** `pip install 'diffusers>=0.27,<0.40'`을 실행한다. Diffusion 정책 자체가 필요로 하는 패키지다. `lerobot[diffusion]`으로 설치하면 lerobot 버전이 바뀔 수 있으니 피한다.
- **배치 크기 오류:** 엔진은 배치 1 전용이다. 실물 로봇 실행은 항상 배치 1이다.
