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
├── run_robot.ps1                 같은 동작의 Windows(PowerShell) 버전
├── trt_diffusion.py              엔진 빌드(build)·검증(check)·런타임(enable_trt)
├── lerobot_trt.py                lerobot-rollout / lerobot-record 실행기
├── bench_compare.py              로봇 없이 원본 LeRobot 대비 속도 비교
├── align_camera.py               카메라 구도·작업대 배치를 학습 화면과 맞추는 실시간 도구
└── ref/                          학습 데이터 첫 프레임 (위/그리퍼 카메라)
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

## Windows PC 에서 실행 (연구실 사전 시연용)

WSL2 는 쓰지 않는다. 기본 WSL2 커널에 USB 카메라 드라이버(UVC)가 없어서 카메라가 안 잡힌다. Windows 에 바로 설치한 LeRobot 가상환경을 쓴다.

```powershell
# 1. 한 번만: TensorRT 설치 (torch 가 cu130 이면 cu13, cu12x 이면 cu12) → 엔진 빌드 → 검증
uv pip install --python <venv>\Scripts\python.exe tensorrt-cu13 onnx "diffusers>=0.27,<0.40"
<venv>\Scripts\python.exe trt_diffusion.py build model\Final_cube_diffusion
<venv>\Scripts\python.exe trt_diffusion.py check model\Final_cube_diffusion

# 2. 포트·카메라 번호 확인
lerobot-find-port
lerobot-find-cameras opencv      # outputs\captured_images 사진으로 어느 번호가 그리퍼/위 카메라인지 확인

# 2-1. 카메라 구도·바구니·A4 위치를 학습 화면에 맞추기 (로봇 안 움직임, 초록 윤곽선 = 학습 화면)
<venv>\Scripts\python.exe align_camera.py --top 0 --gripper 1

# 2-2. 녹화 재생이 큐브 옆을 집으면: 관절 보정값 맞추기 (로봇이 움직임. 먼저 align_camera.py --episode 40 으로 큐브 배치를 똑같이)
<venv>\Scripts\python.exe tune_offsets.py --episode 40      # 잡는 순간마다 멈춤 → p/l/e/w/r <각도> 로 조정 → s 저장
<venv>\Scripts\python.exe lerobot_trt.py replay --robot.type=so101_follower --robot.port=COM4 --robot.id=my_follower --dataset.repo_id=Yeounil/final_cube_act --dataset.root=..\datasets\final_cube_act --dataset.episode=40   # 보정값 적용 재생으로 확인

# 3. 실행 (값은 인자로 넘긴다)
powershell -ExecutionPolicy Bypass -File run_robot.ps1 -Port COM5 -GripperCam 1 -TopCam 0
powershell -ExecutionPolicy Bypass -File run_robot.ps1 -DryRun   # 실행할 명령만 출력
```

- 기본 모델은 `..\model\pretrained_model`(원본 480×640)이고 이미지 인코더는 fp16 이다 (RTX 5060 청크 33.7 → 30.9 ms, 정확도 동일). 다른 모델은 `-Model <폴더>` (모델마다 엔진을 따로 build).
- 옵션: `-Steps 20`, `-Scheduler DDPM`, `-EncoderFp32`, `-NoTrt`, `-Duration 120`. 나머지 lerobot-rollout 인자는 뒤에 붙이면 그대로 전달된다.
- 카메라는 DirectShow(`backend: 700`)와 `MJPG` 로 연다. 기본값인 MSMF 는 카메라를 여는 데 수십 초가 걸리는 경우가 있다.
- 캘리브레이션: 같은 로봇 팔이면 리눅스 PC 의 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json` 을 Windows 의 `%USERPROFILE%\.cache\huggingface\lerobot\calibration\robots\so_follower\` 에 복사하면 다시 할 필요가 없다.
- 노트북이면 전원을 연결하고 고성능 모드로 둔다.
- 관절 보정값(`joint_offsets.json`)이 있으면 `run_robot.ps1` 과 `lerobot_trt.py` 가 자동 적용한다 (`-NoOffsets` 로 끔). 녹화 때와 다른 캘리브레이션을 보정한다: 로봇 명령 = 모델 출력 + 보정값, 모델이 보는 상태 = 읽은 값 - 보정값. 팔마다 다르므로 git 에는 올리지 않는다.

## 문제 해결

- **`엔진을 읽지 못함`:** 다른 PC나 다른 TensorRT 버전에서 만든 엔진이다. 그 PC에서 `build`를 다시 실행한다.
- **`ModuleNotFoundError: tensorrt`:** `conda activate lerobot` 상태에서 `pip install tensorrt-cu12`를 실행한다.
- **`No module named diffusers`:** `pip install 'diffusers>=0.27,<0.40'`을 실행한다. Diffusion 정책 자체가 필요로 하는 패키지다. `lerobot[diffusion]`으로 설치하면 lerobot 버전이 바뀔 수 있으니 피한다.
- **배치 크기 오류:** 엔진은 배치 1 전용이다. 실물 로봇 실행은 항상 배치 1이다.
