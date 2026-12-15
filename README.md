# SO-101 색깔 큐브 옮기기: π0.5 · Diffusion Policy 학습과 추론 가속

로봇제어인공지능 텀 프로젝트 **Task 3**의 코드다.

> **과제:** 색깔 큐브 5개를 바구니에서 종이 위로 옮기는 Task
> 2.5 cm 큐브 빨·주·노·초·파 하나씩, 바구니(로봇 왼쪽)에서 A4 용지(로봇 오른쪽)로 옮긴다. 큐브 위치와 옮기는 순서는 자유다. 실물 SO-101로 평가하며 5개를 모두 옮긴 시간으로 순위를 매긴다.

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 최종 모델 | **π0.5** (LeRobot `pi05`, `lerobot/pi05_base` 미세조정) |
| 데이터 | 직접 원격 조종으로 녹화한 시연 62개, 57,255 프레임 (30 fps, 약 32분) |
| 학습 | H200 서버 (GPU 35 GB 할당, RAM 10 GB 한도), 20,000 스텝, 배치 8, bf16 |
| 추론 속도 | 행동 50개(1.67초 분량) 생성에 **349 ms → 89 ms** (RTX 5060 8 GB, 출력은 원본과 같은 수준) |
| 함께 만든 것 | Diffusion Policy TensorRT 가속 (1349 ms → 27 ms), 카메라·관절 보정 도구 |

## 폴더 구성

```
.
├── pi05/                        π0.5 (최종 모델)
│   ├── train_pi05_lowmem.py     RAM 10 GB 서버에서 학습하기 위한 lerobot-train 래퍼
│   ├── pi05_fast.py             저메모리 로딩 + 가벼운 추론 경로 (실행기가 불러 쓴다)
│   ├── trt_pi05.py              TensorRT 엔진 3개 빌드(build) · 속도/오차 측정(bench) · 런타임
│   ├── setup_pi05.sh            실행 PC에서 한 번: 패키지 설치 → 엔진 빌드 → 측정 (Ubuntu)
│   └── run_pi05.sh              실물 로봇 실행 (Ubuntu)
├── diffusion/                   Diffusion Policy
│   ├── trt_diffusion.py         UNet TensorRT 엔진 빌드(build) · 검증(check) · 런타임
│   ├── bench_compare.py         원본 LeRobot과 속도 비교 (로봇 없음)
│   ├── setup_diffusion.sh       실행 PC에서 한 번: TensorRT 설치 → 엔진 빌드 → 검증 (Ubuntu)
│   └── run_diffusion.sh         실물 로봇 실행 (Ubuntu)
├── common/                      모든 모델이 같이 쓰는 것
│   ├── lerobot_trt.py           lerobot-rollout / record / replay 실행기 (모델 종류를 보고 가속을 끼워 넣음)
│   ├── run_robot.ps1            Windows 실행기 (Diffusion · ACT · π0.5 자동 판별)
│   └── trt_act.py               ACT 엔진 + TensorRT 공통 도구 (pi05가 일부 사용)
├── tools/                       실물 환경을 학습 환경에 맞추는 도구
│   ├── align_camera.py          카메라 구도·작업대 배치를 학습 화면에 겹쳐 맞추기
│   ├── calib_view.py, view_warp.py   위 카메라 시점 보정값 만들기 · 적용
│   ├── tune_offsets.py          녹화 재생 중 잡는 순간마다 멈추고 관절 보정값 맞추기
│   ├── assist.py, recover.py    ACT 보조: 큐브 쪽으로 잡는 자세 보정 · 놓치면 팔 들고 다시 시도
│   ├── debug_rec.py             모델이 본 화면·상태·명령 기록
│   └── ref/                     학습 데이터 기준 화면, 큐브 자리, 잡기 기하 모델
└── model/                       학습된 모델 폴더를 두는 곳 (git에는 올리지 않음)
```

학습된 가중치(π0.5 약 14 GB), TensorRT 엔진, 토크나이저 사본, 보정값 json은 git에 넣지 않았다.

## 진행 과정

1. **ACT, Diffusion Policy.** 처음에는 두 모델을 학습했다. 데이터셋 영상으로 재생해 보면 잘 맞았지만, 실물 로봇에서는 큐브가 아닌 빈 곳을 집었다.
2. **원인 찾기.** 카메라 구도(`align_camera.py`), 위 카메라 시점(`calib_view.py`), 관절 보정(`tune_offsets.py`)을 하나씩 맞춰 가며 원인을 좁혔다. 결정적인 것은 영상을 바꿔 넣는 실험이었다. 위 카메라 영상을 다른 장면으로 바꾸면 행동이 약 6° 변했지만, 그리퍼 카메라 영상을 바꾸면 약 0.5°만 변했다. 학습 데이터의 큐브는 거의 항상 바구니 안 2열×3행 자리에 있었다. 즉 모델은 큐브를 보고 따라간 것이 아니라 위 카메라 장면과 동작을 외운 상태였다.
3. **π0.5로 전환.** 시연 60여 개로는 위치 일반화를 배우기 어렵다고 보고, 대규모 로봇 데이터로 사전학습된 비전-언어-행동 모델 π0.5를 미세조정했다.
4. **추론 가속.** π0.5는 36억 파라미터라 8~12 GB GPU에서는 느리고 메모리가 빠듯하다. 모델을 세 부분으로 나눠 TensorRT 엔진으로 바꿨다.

## 데이터셋

| 항목 | 값 |
|---|---|
| 수집 | 리더 암으로 팔로워 SO-101을 원격 조종 (50 + 15 + 5 = 70 에피소드) |
| 정제 후 | **62 에피소드, 57,255 프레임** (Hugging Face `Yeounil/final_cube_smolvla`, 비공개) |
| 제외 기준 | 사람이 개입해 실패한 1개, 큐브를 놓쳤다가 다시 잡은 7개. 시작·끝의 정지 구간과 사람 손이 보이는 구간은 잘라 냄 |
| 입력 | 카메라 2대 480×640 (위 카메라, 그리퍼 카메라), 관절 6개 |
| 지시문 | `Pick up all the cubes from the basket and place them on the white paper.` |

> **카메라 이름 주의.** 녹화 데이터는 `observation.images.overhead`에 **그리퍼** 카메라, `observation.images.wrist`에 **위** 카메라가 들어 있다(이름이 반대). 실행 스크립트는 모두 이 순서로 카메라를 연결한다.

## π0.5 학습

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pi05/train_pi05_lowmem.py \
  --dataset.repo_id=Yeounil/final_cube_smolvla --dataset.image_transforms.enable=true \
  --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base --policy.dtype=bfloat16 \
  --policy.device=cuda --policy.push_to_hub=false --policy.gradient_checkpointing=true \
  --policy.freeze_vision_encoder=true --batch_size=8 --num_workers=2 --steps=20000 \
  --save_freq=2000 --log_freq=50 --output_dir=outputs/pi05_final_cube --job_name=pi05_final_cube
```

- **학습 범위.** vision encoder(SigLIP)는 고정하고, VLM backbone(PaliGemma의 Gemma 2B)과 action expert(Gemma 300M)를 학습했다.
- **나머지 설정.** LeRobot pi05 기본값을 그대로 썼다. AdamW lr 2.5e-5, warmup 후 cosine 감소, 상태·행동 분위수 정규화, chunk 50이다. 영상 증강은 밝기·대비·채도·색조·선명도·작은 회전/이동 중 최대 3개를 무작위로 적용했다.

### `train_pi05_lowmem.py`가 하는 일

학습 서버는 GPU를 35 GB 쓸 수 있었지만, 프로세스의 RAM 한도가 10 GB였다. pi05는 float32 기준 14.5 GB다. LeRobot은 모델을 CPU에서 만든 뒤 가중치 파일을 CPU로 한 벌 더 읽으므로 RAM이 순간적으로 약 30 GB 필요하다. 그래서 학습이 시작도 못 하고 `Killed`로 끝났다.

이 파일은 LeRobot 소스를 고치지 않는다. LeRobot 함수 3개를 바꿔 끼운 뒤 원래 `lerobot-train`을 그대로 실행한다.

| 바꾼 함수 | 원래 동작 | 바꾼 동작 |
|---|---|---|
| `PI05Policy.from_pretrained` | CPU에서 모델 생성 → 파일을 CPU로 읽어 복사 | 생성하는 동안만 기본 장치를 GPU로 바꾸고, 파일도 GPU로 바로 읽음. 모델 전체의 CPU 사본이 생기지 않음 |
| `save_model_as_safetensor` | 모델 전체를 CPU로 모은 뒤 저장 | 헤더를 먼저 쓰고 텐서를 하나씩 CPU로 옮겨 이어 씀. RAM은 가장 큰 텐서 하나(약 1 GB)만큼 사용 |
| `save_optimizer_state` | AdamW 상태(모델의 약 2배)를 저장 | 저장하지 않음. 대신 `--resume` 이어 학습은 불가 (추론용 모델은 정상 저장) |

GPU 35 GB에서는 배치 32가 메모리 부족으로 실패했다. 배치 8, gradient checkpointing, vision encoder 고정으로 맞췄다.

## π0.5 추론 가속

청크 하나를 만드는 과정은 세 단계다. π0.5는 토큰 열을 관측 쪽 **prefix**(영상·지시문·상태 토큰)와 행동 쪽 **suffix**(노이즈가 섞인 행동 토큰 50개)로 나누고, blockwise causal 마스크로 prefix가 suffix를 보지 않게 한다. ① **vision encoder**(SigLIP)가 카메라 2장을 영상 토큰으로 바꾼다. ② **prefix prefill**: VLM backbone(Gemma 2B 디코더, transformer 블록 18개)이 prefix 전체에 대해 forward pass를 한 번 계산하고, 블록마다 key·value를 KV 캐시로 저장한다. ③ action expert(Gemma 300M, transformer 블록 18개)는 블록 $l$마다 같은 깊이 $l$의 prefix KV 캐시를 self-attention으로 참조한다(두 모델이 깊이별로 attention을 공유하는 mixture-of-experts 형태). action expert가 flow matching으로 학습한 속도장 $v_\theta(x_t, t \mid o)$를 전진 Euler 법으로 10스텝 적분해, 가우시안 노이즈를 행동 50개로 바꾼다(디노이징 10스텝, NFE = 10). 기본 구현에서는 ③이 10번 반복되어 시간의 약 70%를 차지했다(1스텝 24.6 ms, 합계 약 246 ms / 349 ms). 최적화 후에는 ① 9 ms, ② 약 41 ms, ③ 1스텝 약 4.3 ms다.

| 단계 | 내용 | 청크 1개 | 원본 대비 출력 차이 (평균 / 최대) |
|---|---|---|---|
| 0 | LeRobot 기본 구현 (bf16) | 349 ms | 기준 |
| 1 | 지시문 패딩 토큰 제거 (200칸 → 실제 길이) | 326 ms | 0.0011 / 0.024 (32차원) |
| 2 | 저메모리 로딩 + 가벼운 추론 경로 | 270 ms | 0.0021 / 0.015 |
| 3 | + 디노이징 스텝 TensorRT 엔진 | 154 ms | 0.0023 / 0.013 |
| 4 | + vision encoder TensorRT 엔진 | 142 ms | 0.0013 / 0.013 |
| 5 | + prefix prefill (VLM backbone) TensorRT 엔진 | 113 ms | 0.0024 / 0.028 |
| 6 | + 타임스텝 조건(adaRMSNorm) 미리 계산 (제어 루프 안 측정) | 95~97 ms | 0.0023 / 0.028 |
| **최종** | **벤치마크 (`trt_pi05.py bench`)** | **89 ms** | **0.0025 / 0.0077** |

RTX 5060 8 GB, Windows에서 측정했다. 차이는 관절 6개 기준이다. 비교하자면 같은 계산을 순서만 바꿔도 평균 0.0018, 최대 0.011 차이가 난다.

- **저메모리 로딩.** 빈 모델 뼈대를 만든 뒤 safetensors에서 텐서를 하나씩 읽어 bf16으로 GPU에 넣는다. 단어 표(1 GB)는 CPU에 둔다. 파일을 mmap하지 않는다. Linux가 RAM보다 큰 파일의 매핑을 거부하기 때문이다. GPU 5.86 GB, 로딩 약 10초.
- **가벼운 추론 경로.** 패딩을 없애 마스크가 필요 없어졌다. 그래서 Gemma transformer 블록들을 SDPA(scaled dot-product attention)로 직접 순회하는 짧은 루프로 바꿨다. 카메라 2장은 한 번에 인코딩하고, prefix prefill로 만든 KV 캐시는 디노이징 10스텝이 같이 쓴다(prefix KV caching).
- **디노이징 스텝 엔진.**
  - 디노이징 한 스텝, 즉 action expert(transformer 블록 18개)의 forward pass 1회(속도장 $v_\theta$ 한 번 계산)를 fp16 엔진으로 만들었다.
  - 정규화(adaRMSNorm)는 fp32로 둔다. 내부 값이 최대 약 604까지 커져 fp16으로 제곱하면 넘치기 때문이다(시도 시 평균 오차 0.63).
  - 타임스텝 조건(adaRMSNorm의 scale·shift·gate)은 시각 $t$에만 의존하므로, 10개 시각에 대해 미리 계산해 둔다.
  - 결과: 디노이징 1스텝 24.6 → 4.2 ms (10스텝 합계 약 246 → 42 ms).
- **vision encoder 엔진.**
  - SigLIP vision transformer(인코더 블록 27개)의 forward pass를 엔진으로 만들고, LayerNorm은 fp32로 둔다. 21~28 → 9 ms.
  - 처음 붙였을 때는 오히려 느려졌다(176 ms). 엔진이 대신하는 transformer 블록의 PyTorch 가중치까지 GPU에 올라가 8 GB를 넘었기 때문이다. 그런 블록은 처음부터 GPU에 올리지 않게 바꿨다.
- **prefix prefill 엔진.** VLM backbone(Gemma 2B 디코더, transformer 블록 18개)의 prefix forward pass를 엔진으로 만들었다(약 3.6 GB). 입력 토큰 수는 가변 축으로 두고, 잔차는 fp32로 유지하며, 디노이징 스텝이 참조할 블록별 K·V만 내보낸다. prefill 약 70 → 41 ms.
- **메모리.** 엔진 3개를 쓰면 PyTorch 쪽 GPU 메모리는 1.53 GB다. 제어 루프 전체는 약 6.4 GB를 쓴다(화면 출력 약 0.7 GB 포함).
- **디노이징 스텝 수는 10을 유지했다.** 50스텝 결과와 비교한 평균 차이는 10스텝 0.027, 5스텝 0.048, 2스텝 0.079다. 엔진을 붙인 뒤 1스텝이 약 4.3 ms라 5스텝으로 줄이면 청크당 약 21 ms를 아끼지만, Euler 적분의 이산화 오차가 거의 두 배가 된다.
- **Linux 확인 (WSL Ubuntu, RTX 5060).** PyTorch만 쓰면 204 ms, 디노이징·vision encoder 엔진을 쓰면 127 ms다. prefix prefill 엔진은 WSL의 RAM 7 GB로는 빌드하지 못했다. 빌드에 RAM 약 10 GB가 필요하다.

## Diffusion Policy 추론 가속

LeRobot으로 학습한 체크포인트를 그대로 쓴다. 바꾼 것은 두 가지다. UNet을 TensorRT fp16 엔진으로 바꿨고, 디노이징을 DDPM 100스텝에서 DDIM 10스텝으로 줄였다(재학습 없음).

| 설정 (RTX 5060, `Final_cube_diffusion` 240×320) | 청크 1개 | 시연 대비 관절 오차 (°) |
|---|---|---|
| PyTorch, DDPM 100 (원래 설정) | 1349 ms | 0.95 |
| TensorRT, DDPM 100 | 215 ms | 0.95 |
| PyTorch, DDIM 10 | 141 ms | 1.29 |
| **TensorRT, DDIM 10 (기본)** | **27 ms** | **1.29** |

- TensorRT fp16과 PyTorch의 UNet 출력 차이는 0.2% 이하다.
- 원본 해상도(480×640) 모델은 33.7 ms다. 이미지 인코더까지 fp16으로 돌리면(`TRT_ENCODER_FP16=1`) 30.9 ms다.

## 실행 방법

모든 명령은 **저장소 최상위**에서 실행한다. 학습된 모델 폴더(`config.json`, `model.safetensors`, 전후처리기 json이 든 `pretrained_model/`의 내용)는 `model/` 아래에 둔다. 다른 곳에 있으면 경로를 인자로 준다.

TensorRT 엔진은 빌드한 GPU와 TensorRT 버전에서만 동작한다. 로봇을 돌릴 PC에서 한 번 빌드해야 하며, 결과물은 `<모델>/trt/`에 생긴다.

### π0.5, Ubuntu (예: RTX 4070 12 GB, Ubuntu 24.04)

```bash
conda activate lerobot                       # LeRobot 0.6.1 을 설치한 환경
bash pi05/setup_pi05.sh model/pi05_final     # 한 번만: 설치 → 엔진 3개 빌드 → 측정 (로봇은 움직이지 않음)

lerobot-find-port                            # 팔로워암 포트
lerobot-find-cameras opencv                  # 카메라 번호 (어느 쪽이 그리퍼/위 카메라인지 사진으로 확인)

ROBOT_PORT=/dev/ttyACM1 GRIPPER_CAM=/dev/video2 TOP_CAM=/dev/video0 MODEL=model/pi05_final bash pi05/run_pi05.sh
```

`setup_pi05.sh`가 하는 일은 다음과 같다.

1. `accelerate`, `onnx`, `tensorrt-cu12/13`이 없으면 설치한다. torch와 lerobot은 건드리지 않는다.
2. 환경의 transformers가 5.4~5.5가 아니면 `pi05/_tf55/`에만 5.5를 따로 설치한다.
3. 토크나이저를 `pi05/paligemma_tokenizer/`에 준비한다. 원본 `google/paligemma-3b-pt-224`는 승인제다. 승인이 없으면 다른 PC의 이 폴더(17 MB)를 복사한다.
4. 엔진 3개를 각각 별도 프로세스로 빌드한다. prefix prefill 엔진이 RAM 부족으로 실패하면 경고만 내고, 그 부분은 PyTorch로 돈다.
5. PyTorch와 엔진 조합별로 청크 시간과 출력 차이를 출력한다. 차이 평균이 0.01을 넘는 엔진은 쓰지 않는다.

`run_pi05.sh` 변수는 앞에 붙여 바꾼다. 뒤에 붙인 인자는 `lerobot-rollout`으로 그대로 전달된다.

| 변수 | 기본 | 설명 |
|---|---|---|
| `MODEL` | `model/pi05_final` | 모델 폴더 |
| `ROBOT_PORT`, `ROBOT_ID` | `/dev/ttyACM1`, `my_follower` | 팔로워암 포트, 캘리브레이션 이름 |
| `GRIPPER_CAM`, `TOP_CAM` | `/dev/video2`, `/dev/video0` | 그리퍼 카메라, 위 카메라 |
| `TASK` | 데이터셋 지시문 | 학습 데이터 문장과 같아야 한다 |
| `DURATION` | 120 | 실행 시간(초) |
| `STEPS` | 10 | 디노이징 스텝 수 (Euler 적분 스텝, NFE) |
| `REC=1` | – | 모델이 본 화면·상태·명령을 `tools/rec/`에 저장 |
| `RTC=1` | – | 추론을 뒤에서 돌려 끊김 없이 이어 붙임. 디노이징·prefix prefill 엔진은 쓰지 못해 청크당 300 ms 이상 |
| `NO_TRT=1` | – | 엔진 없이 PyTorch로 실행 |

실행 로그에 다음 세 줄이 보이면 엔진이 모두 적용된 것이다.

```
[pi05] 다듬기를 TensorRT 엔진으로 실행: pi05_step_fp16.engine
[pi05] 영상 인코더를 TensorRT 엔진으로 실행: pi05_vision_fp16.engine
[pi05] 언어 모델 앞부분을 TensorRT 엔진으로 실행: pi05_prefix_fp16.engine
```

로그의 "다듬기"는 디노이징 스텝, "영상 인코더"는 vision encoder, "언어 모델 앞부분"은 prefix prefill을 가리킨다.

### Diffusion Policy, Ubuntu

```bash
conda activate lerobot
MODEL=model/Final_cube_diffusion bash diffusion/setup_diffusion.sh            # 한 번만 (--bench 를 붙이면 원본과 속도 비교)
MODEL=model/Final_cube_diffusion bash diffusion/run_diffusion.sh              # 포트·카메라는 스크립트 위쪽 변수
TRT_STEPS=20 bash diffusion/run_diffusion.sh                                   # DDIM 20 (조금 더 정확, 조금 느림)
```

옵션은 `TRT_SCHEDULER`(DDIM/DDPM), `TRT_STEPS`, `TRT_ENCODER_FP16=1`, `TRT_DISABLE=1`(PyTorch로 비교)이다. 로그에 `[trt_diffusion] UNet → TensorRT`가 보이면 적용된 것이다.

### Windows (PowerShell)

WSL2는 기본 커널에 USB 카메라 드라이버(UVC)가 없어서 쓰지 않았다. Windows에 설치한 LeRobot 가상환경을 쓴다.

```powershell
# 한 번만: 엔진 빌드 (torch 가 cu13 이면 tensorrt-cu13, cu12 면 tensorrt-cu12)
uv pip install --python <venv>\Scripts\python.exe tensorrt-cu13 onnx accelerate
python pi05\trt_pi05.py build model\pi05_final          # π0.5 (약 4분). 끝에 PyTorch 와의 차이를 출력
python diffusion\trt_diffusion.py build model\pretrained_model    # Diffusion

# 실행 (config.json 을 보고 모델 종류를 알아서 고른다)
powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -Model model\pi05_final -Port COM4 -GripperCam 1 -TopCam 0
powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -Model model\pi05_final -DryRun   # 실행할 명령만 출력
```

- **π0.5에서 transformers가 5.4~5.5가 아닐 때.** `uv pip install --python <venv>\Scripts\python.exe --target pi05\_tf55 --no-deps "transformers>=5.4,<5.6"`로 따로 설치한다.
- **주요 옵션.**
  - 공통: `-Steps`, `-NoTrt`, `-Duration`, `-Rec`
  - π0.5: `-Rtc`, `-Pi05Precision bf16|lerobot`
  - Diffusion: `-Scheduler DDPM`, `-EncoderFp32`
  - 그 밖의 lerobot-rollout 인자는 뒤에 붙이면 그대로 전달된다.
- **카메라 백엔드.** DirectShow(`backend: 700`)와 MJPG로 연다. 기본 MSMF는 카메라를 여는 데 수십 초가 걸리기도 한다.

## 실물 환경 맞추기 (`tools/`)

모델은 학습 때 본 화면과 다른 장면에 약하다. 평가 자리에서 아래 순서로 맞췄다. 로봇이 움직이는 도구는 따로 표시했다.

| 단계 | 명령 | 로봇 |
|---|---|---|
| 카메라 구도·바구니·A4 위치를 학습 화면에 겹쳐 맞추기 | `python tools/align_camera.py --top 0 --gripper 1` | 안 움직임 |
| 위 카메라 시점 보정값 만들기 (`tools/view_warp.json`) | `python tools/calib_view.py all --episode 40` | 움직임 |
| 녹화 재생이 큐브 옆을 집을 때 관절 보정값 맞추기 (`tools/joint_offsets.json`) | `python tools/tune_offsets.py --episode 40` | 움직임 |
| 보정값을 적용해 녹화 재생으로 확인 | `python common/lerobot_trt.py replay --dataset.episode=40 ...` | 움직임 |

보정값 json이 있으면 실행기가 자동으로 적용한다. 로봇 명령에는 모델 출력에 보정값을 더한 값을 보내고, 모델에는 읽은 값에서 보정값을 뺀 값을 준다. 끄려면 `-NoWarp`, `-NoOffsets` 또는 `VIEW_WARP=none`, `JOINT_OFFSETS=none`을 쓴다. 팔과 카메라마다 값이 달라서 git에는 올리지 않는다.

## 환경과 검증 범위

- **확인한 환경.**
  - LeRobot 0.6.1, TensorRT 11.5
  - Windows 11: RTX 5060 8 GB, torch 2.11 cu130
  - WSL Ubuntu: 같은 GPU
- **로봇 없이 검증.** π0.5 속도·오차는 학습 결과와 구조가 같은 `pi05_base` 가중치로 측정했다(속도는 가중치 값과 무관).
- **LeRobot 0.6.0.** Diffusion 실행기는 `lerobot-rollout`이 없으면 `lerobot-record`로 실행한다. π0.5 경로는 0.6.1에서만 확인했다.
- **모델이 바뀌면 엔진을 다시 빌드한다.** 엔진은 가중치에 묶여 있다. 맞지 않는 엔진은 경고를 내고 그 부분만 PyTorch로 돈다.

## 문제 해결

- **`엔진을 읽지 못함`.** 다른 PC나 다른 TensorRT 버전에서 만든 엔진이다. 그 PC에서 `build`를 다시 실행한다.
- **`No module named diffusers`.** Diffusion 정책에 필요하다: `pip install 'diffusers>=0.27,<0.40'`. `lerobot[diffusion]`으로 설치하면 lerobot 버전이 바뀔 수 있다.
- **π0.5 GPU 메모리 부족.** 다른 프로그램이 GPU를 쓰는지 `nvidia-smi`로 확인한다. 그래도 부족하면 `PI05_PRECISION=bf16`을 앞에 붙인다.
- **π0.5 세부 설정.** 환경변수 `PI05_PRECISION`, `PI05_STEPS`, `PI05_TRT=0`, `PI05_TRT_VISION=0`, `PI05_TRT_PREFIX=0`, `PI05_FAST=0`, `PI05_WARMUP=0`으로 바꾼다. 설명은 `pi05/pi05_fast.py` 머리말에 있다.
