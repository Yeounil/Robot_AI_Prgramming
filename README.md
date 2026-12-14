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
├── setup_pi05.sh                 π0.5: 실행 PC 에서 한 번 (패키지 설치 → 엔진 3개 빌드 → 측정)
├── run_pi05.sh                   π0.5: 실물 로봇 실행 (Ubuntu)
├── pi05_fast.py                  π0.5: 저메모리 로딩 + 가벼운 추론 경로
├── trt_pi05.py                   π0.5: 엔진 빌드(build)·측정(bench)·런타임
├── trt_act.py                    ACT: 엔진 빌드·검증·런타임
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

## π0.5 (pi05) 실행: 8~12GB GPU 용 최적화

π0.5 는 36억 파라미터라 그대로는 RAM 약 30GB, GPU 8GB 이상이 필요하고 청크 하나에 0.33초가 걸린다. `pi05_fast.py` 와 `trt_pi05.py` 가 이를 줄인다. Ubuntu 는 `setup_pi05.sh` → `run_pi05.sh`, Windows 는 `run_robot.ps1` 로 실행한다.

| 항목 | 내용 | 효과 (RTX 5060 8GB 실측) |
|---|---|---|
| 로딩 | 가중치를 텐서 하나씩 GPU 로 바로 올림 | RAM 30GB → 약 2GB, 로딩 12초 |
| 정밀도 | 12GB 이상: LeRobot 과 같은 dtype / 8GB: 전부 bf16 (자동, `-Pi05Precision` 으로 지정) | GPU 6.9 → 5.9GB, 출력 차이는 잡음 수준 |
| 단어 표 | bf16 모드에서는 1GB 짜리 표를 CPU 에 둠 | GPU −1GB |
| 패딩 제거 | 200칸으로 채운 언어 토큰의 빈 칸을 잘라 냄 (결과 같음) | 349 → 326 ms |
| 가벼운 추론 경로 | 영상 일괄 인코딩, 마스크·캐시 복사 제거 (계산식 같음) | 326 → 270 ms |
| 다듬기 TensorRT | 행동 생성기 18층을 엔진 하나로 (`trt_pi05.py build`) | 270 → 153 ms (다듬기 1회 17 → 6 ms) |
| 영상 인코더 TensorRT | SigLIP 27층 + 투영층을 엔진으로 (같은 build 가 함께 만든다) | 153 → 142 ms (영상 21 → 9 ms) |
| 언어 앞부분 TensorRT | Gemma 2B 18층을 엔진으로 (3.6GB, 잔차·정규화는 fp32) | 142 → 113 ms (앞부분 70 → 41 ms) |
| 시간 조건 분리 | 다듬기 엔진 안의 시간 조건 계산(시각에만 의존)을 밖에서 한 번만 계산 | 113 → 95 ms (다듬기 1회 6.2 → 4.2 ms), 엔진 1052 → 600MB |
| 예열 | 첫 추론(약 1초)을 로봇이 움직이기 전에 미리 치름 | 첫 청크 지연 제거 |

원본 정밀도 대비 출력 차이(정규화 단위, 값 범위 ±1, 관절 6개): 엔진 3개 전부 적용 시 평균 0.0023, 최대 0.028. 같은 계산을 순서만 바꿔도 평균 0.0018, 최대 0.011 이 나오므로 반정밀도 잡음 수준이다. 다듬기 횟수를 10 → 5 로 줄이면 평균 0.012, 최대 0.11 로 커지므로 기본은 10회 그대로 둔다.

### Ubuntu 에서 실행 (RTX 4070, Ubuntu 24.04)

준비물: 이 폴더, 학습된 모델 폴더(`config.json`, `model.safetensors`, `policy_*.json` 등이 든 `pretrained_model` 폴더의 내용), 토크나이저.

```bash
# 0. 코드와 모델 가져오기
git clone -b diffusion-tensorRT https://github.com/Yeounil/Robot_AI_Prgramming.git   # 이미 있으면 git pull
cd Robot_AI_Prgramming
mkdir -p ../model/pi05_final        # 학습 서버의 outputs/pi05_final_cube/checkpoints/<스텝>/pretrained_model/ 내용을 여기에 복사
#    (다른 위치에 두었으면 아래 명령에 그 경로를 준다)

# 1. 한 번만 (모델·GPU 가 바뀌면 다시): 설치 → 엔진 빌드 → 측정. 로봇은 움직이지 않는다. 약 5~10분, 디스크 5GB
conda activate lerobot              # LeRobot 을 설치한 환경 (venv 면 source .../bin/activate)
bash setup_pi05.sh ../model/pi05_final

# 2. 포트·카메라 확인
lerobot-find-port
lerobot-find-cameras opencv

# 3. 실행 (값은 앞에 붙이거나 run_pi05.sh 위쪽 변수를 고친다)
ROBOT_PORT=/dev/ttyACM1 GRIPPER_CAM=/dev/video2 TOP_CAM=/dev/video0 bash run_pi05.sh
DURATION=60 REC=1 bash run_pi05.sh                  # 모델이 본 화면·명령을 rec/ 에 저장
bash run_pi05.sh --policy.n_action_steps=25         # 25스텝마다 다시 보고 계획 (기본 50)
RTC=1 bash run_pi05.sh                              # 추론을 뒤에서 돌려 멈춤 없이 이어 붙임
```

`setup_pi05.sh` 가 하는 일

1. LeRobot·torch·GPU 를 출력한다. LeRobot 이 0.6.1 미만이면 경고한다 (`pip install -U "lerobot[pi]==0.6.1"`).
2. `accelerate`, `onnx`, `tensorrt-cu12`(torch 가 cu13 이면 `-cu13`)가 없으면 설치한다. torch 와 lerobot 은 건드리지 않는다.
3. 환경의 transformers 가 5.4~5.5 가 아니면 `_tf55/` 폴더에만 5.5 를 설치한다. 실행기가 pi05 모델일 때만 이 폴더를 쓴다.
4. 토크나이저를 확인한다. `paligemma_tokenizer/` 가 없으면 내려받기를 시도하고, 승인이 없어 실패하면 방법을 안내한다.
   가장 쉬운 방법은 다른 PC 의 `diffusion_tensorrt/paligemma_tokenizer` 폴더(17MB)를 복사해 오는 것이다.
5. 엔진 3개를 만든다: `<모델>/trt/pi05_step_fp16.engine`(다듬기), `pi05_vision_fp16.engine`(영상), `pi05_prefix_fp16.engine`(언어 앞부분).
   언어 앞부분 엔진은 빌드 때 RAM 을 약 10GB 쓴다. RAM 이 모자라 실패하면 경고만 내고 넘어가며, 그 부분은 PyTorch 로 실행된다.
6. `bench` 로 PyTorch / 엔진 1개 / 2개 / 3개의 청크당 시간과 출력 차이를 출력한다. 차이 평균이 0.01 을 넘으면 그 엔진은 끄고 쓴다.

`run_pi05.sh` 변수

| 변수 | 기본 | 설명 |
|---|---|---|
| `MODEL` | `../model/pi05_final` | 모델 폴더 |
| `ROBOT_PORT`, `ROBOT_ID` | `/dev/ttyACM1`, `my_follower` | 팔로워암 포트, 캘리브레이션 이름 |
| `GRIPPER_CAM`, `TOP_CAM` | `/dev/video2`, `/dev/video0` | 그리퍼 카메라, 위 카메라 (학습 데이터의 `overhead`, `wrist`) |
| `TASK` | 데이터셋 문장 | 학습 데이터와 같아야 한다 |
| `DURATION` | 120 | 초 |
| `STEPS` | 학습 설정(10) | 행동 다듬기 횟수 |
| `REC=1` | – | 모델이 본 화면·관절 상태·명령을 `rec/` 에 저장 |
| `RTC=1` | – | `--inference.type=rtc`. 다듬기·앞부분 엔진은 쓰지 않는다 (영상 엔진은 쓴다) |
| `NO_TRT=1` | – | 엔진 없이 PyTorch 로 실행 |
| `PYTHON` | `python` | 가상환경을 활성화하지 않고 파이썬 경로를 직접 줄 때 |

실행 로그에 아래 세 줄이 보이면 엔진이 모두 적용된 것이다.

```
[pi05] 다듬기를 TensorRT 엔진으로 실행: pi05_step_fp16.engine
[pi05] 영상 인코더를 TensorRT 엔진으로 실행: pi05_vision_fp16.engine
[pi05] 언어 모델 앞부분을 TensorRT 엔진으로 실행: pi05_prefix_fp16.engine
```

### Windows 에서 실행

```powershell
# 1. 한 번만: transformers 5.5 를 옆 폴더에 설치 (가상환경의 transformers 가 5.4~5.5 가 아닐 때. 기존 환경은 건드리지 않는다)
uv pip install --python "$env:USERPROFILE\robot_course\env\Scripts\python.exe" --target _tf55 --no-deps "transformers>=5.4,<5.6"
# 2. 한 번만 (모델·GPU 가 바뀌면 다시): 다듬기·영상·언어 앞부분 엔진 만들기 (약 4분, 디스크 5GB). 끝에 PyTorch 와의 차이를 출력한다
python trt_pi05.py build ..\model\pi05_final
python trt_pi05.py bench ..\model\pi05_final          # 이 PC 에서의 청크당 시간 (로봇 없음)
# 3. 실행
.\run_robot.ps1 -Model ..\model\pi05_final -Rec -Duration 120
.\run_robot.ps1 -Model ..\model\pi05_final --policy.n_action_steps=25   # 25스텝마다 다시 보고 계획 (기본 50)
.\run_robot.ps1 -Model ..\model\pi05_final -Rtc       # 추론을 뒤에서 돌려 멈춤 없이 이어 붙임
```

### 공통

- 토크나이저(`paligemma_tokenizer/`, 17MB)는 원본 저장소가 승인제라 git 에 올리지 않았다. PC 마다 복사하거나 승인받아 내려받는다.
- 작업 문장은 학습 데이터와 같아야 한다. 두 실행 스크립트 모두 pi05 모델이면 데이터셋 문장을 기본값으로 쓴다.
- 엔진이 없거나 가중치가 바뀌었으면 경고를 내고 그 부분만 PyTorch 로 돈다.
- 엔진이 대신하는 층의 가중치는 PyTorch 쪽에 올리지 않는다. 엔진 3개를 쓰면 GPU 사용량은 약 6GB 다.
- 다듬기 엔진의 정규화 층은 fp32 로 둔다. fp16 으로 낮추면 값이 넘쳐 출력이 깨진다 (실측 평균 오차 0.63).
- 환경변수: `PI05_PRECISION`, `PI05_EMB`, `PI05_STEPS`, `PI05_TRT=0`, `PI05_TRT_VISION=0`, `PI05_TRT_PREFIX=0`, `PI05_KEEP_TORCH=1`, `PI05_FAST=0`, `PI05_TRIM=0`, `PI05_WARMUP=0` (`pi05_fast.py` 머리말).

## 문제 해결

- **`엔진을 읽지 못함`:** 다른 PC나 다른 TensorRT 버전에서 만든 엔진이다. 그 PC에서 `build`를 다시 실행한다.
- **`ModuleNotFoundError: tensorrt`:** `conda activate lerobot` 상태에서 `pip install tensorrt-cu12`를 실행한다.
- **`No module named diffusers`:** `pip install 'diffusers>=0.27,<0.40'`을 실행한다. Diffusion 정책 자체가 필요로 하는 패키지다. `lerobot[diffusion]`으로 설치하면 lerobot 버전이 바뀔 수 있으니 피한다.
- **배치 크기 오류:** 엔진은 배치 1 전용이다. 실물 로봇 실행은 항상 배치 1이다.
