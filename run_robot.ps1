# Diffusion Policy + TensorRT 로 실물 SO-101 실행 (Windows / PowerShell 용, run_robot.sh 와 같은 동작)
#
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1                          # 기본: TensorRT + DDIM 10
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -Port COM4 -GripperCam 1 -TopCam 0
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -Steps 20                # DDIM 20 (조금 더 정확, 조금 느림)
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -EncoderFp32             # 이미지 인코더 fp32 (기본은 fp16: 원본 해상도 모델에서 33.7 → 30.9 ms, 정확도 동일)
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -Model model\Final_cube_diffusion   # 다른 모델 (엔진은 모델마다 따로 build)
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -NoTrt                   # TensorRT 없이 원본 PyTorch (비교용)
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -DryRun                  # 실행할 명령만 출력
#   powershell -ExecutionPolicy Bypass -File run_robot.ps1 -NoOffsets               # joint_offsets.json 관절 보정값 끄기
#   (joint_offsets.json 이 있으면 자동 적용. tune_offsets.py 로 만든다: 녹화 재생이 큐브 옆을 집을 때)
#   그 밖의 lerobot-rollout 인자는 뒤에 그대로 붙이면 전달된다 (예: --display_data=true)
#
# 처음 한 번 확인할 것
#   lerobot-find-port               → 팔로워암 COM 번호 (-Port)
#   lerobot-find-cameras opencv     → 카메라 번호. outputs\captured_images 사진으로 어느 번호가 어느 카메라인지 확인
#   python trt_diffusion.py build ..\model\pretrained_model   → 이 PC GPU 용 엔진 (모델/GPU/TensorRT 바뀌면 다시)
param(
    [string]$Model      = "..\model\pretrained_model",   # 원본 해상도(480x640) 모델. 이전 240x320 모델: model\Final_cube_diffusion
    [string]$Port       = "COM4",              # 팔로워암 포트 (연구실 PC: CH343 = COM4)
    [string]$RobotId    = "my_follower",       # 캘리브레이션할 때 쓴 --robot.id
    [string]$Task       = "Grab and Move all cubes",
    [double]$Duration   = 120,                 # 초
    # ⚠ 학습 데이터는 카메라 이름이 반대로 녹화되어 있다. 모델이 본 그대로 맞춰야 한다.
    #    overhead = 그리퍼(손목)에 달린 카메라,  wrist = 위에서 내려다보는 카메라
    [int]$GripperCam    = 1,                   # 그리퍼 카메라 번호 (연구실 PC 에서 확인: 1)
    [int]$TopCam        = 0,                   # 위 카메라 번호 (연구실 PC 에서 확인: 0)
    [int]$Backend       = 700,                 # OpenCV 백엔드: 700 = DirectShow (MSMF 는 1400, 자동은 0)
    [string]$Fourcc     = "MJPG",              # 카메라 2대 동시 640x480@30 이면 MJPG 가 USB 대역폭에 안전
    [string]$Scheduler  = "DDIM",
    [int]$Steps         = 0,                   # 0 이면 DDIM 10 / DDPM 100
    [switch]$EncoderFp32,                      # 기본은 이미지 인코더 fp16 autocast, 이 스위치로 끔
    [switch]$NoTrt,
    [switch]$DryRun,
    [switch]$NoOffsets,
    [string]$Python     = "",                  # 비우면: 활성화된 가상환경 → C:\Users\<사용자>\robot_course\env 순서로 찾음
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path (Join-Path $Model "config.json"))) { throw "모델 폴더가 아님 (config.json 없음): $Model" }
$Model = (Resolve-Path $Model).Path

# --- 파이썬 (LeRobot 이 설치된 가상환경) ---
if (-not $Python) {
    if ($env:VIRTUAL_ENV -and (Test-Path "$env:VIRTUAL_ENV\Scripts\python.exe")) {
        $Python = "$env:VIRTUAL_ENV\Scripts\python.exe"
    } elseif ($env:CONDA_PREFIX -and (Test-Path "$env:CONDA_PREFIX\python.exe")) {
        $Python = "$env:CONDA_PREFIX\python.exe"
    } else {
        $Python = "$env:USERPROFILE\robot_course\env\Scripts\python.exe"
    }
}
if (-not (Test-Path $Python)) { throw "파이썬을 찾을 수 없음: $Python  (-Python 으로 LeRobot 가상환경의 python.exe 를 지정하세요)" }

# --- 사전 점검 ---
$engine = Join-Path $Model "trt\unet_fp16.engine"
if (-not $NoTrt -and -not (Test-Path $engine)) {
    throw "TensorRT 엔진 없음: $engine`n먼저: & `"$Python`" trt_diffusion.py build $Model"
}
$calib = Join-Path $env:USERPROFILE ".cache\huggingface\lerobot\calibration\robots\so_follower\$RobotId.json"
if (-not (Test-Path $calib)) {
    Write-Warning "캘리브레이션 파일 없음: $calib`n  리눅스 PC 의 ~/.cache/huggingface/lerobot/calibration/robots/so_follower/$RobotId.json 을 복사하거나, 실행 중 안내에 따라 캘리브레이션하세요."
}
if ($GripperCam -eq $TopCam) { throw "-GripperCam 과 -TopCam 이 같은 번호($TopCam)입니다." }

# --- TensorRT 옵션 (lerobot_trt.py 가 읽는 환경변수) ---
$env:PYTHONIOENCODING = "utf-8"
$env:TRT_SCHEDULER = $Scheduler
if ($Steps -gt 0) { $env:TRT_STEPS = "$Steps" } else { Remove-Item Env:TRT_STEPS -ErrorAction SilentlyContinue }
$env:TRT_ENCODER_FP16 = $(if ($EncoderFp32) { "0" } else { "1" })
$env:TRT_DISABLE      = $(if ($NoTrt) { "1" } else { "0" })
$env:JOINT_OFFSETS    = $(if ($NoOffsets) { "none" } else { "" })
if (-not $NoOffsets -and (Test-Path "joint_offsets.json")) { Write-Host "[run_robot] 관절 보정값 적용: $(Get-Content joint_offsets.json -Raw -Encoding UTF8)" }

$cam = "type: opencv, width: 640, height: 480, fps: 30, backend: $Backend, fourcc: $Fourcc"
$cameras = "{ overhead: {$cam, index_or_path: $GripperCam}, wrist: {$cam, index_or_path: $TopCam} }"

$cmdArgs = @(
    "lerobot_trt.py", "rollout",
    "--strategy.type=base",
    "--policy.path=$Model",
    "--robot.type=so101_follower",
    "--robot.port=$Port",
    "--robot.id=$RobotId",
    "--robot.cameras=$cameras",
    "--task=$Task",
    "--duration=$Duration"
) + $Rest

$mode = $(if ($NoTrt) { "PyTorch (TensorRT 끔)" } else { "TensorRT, $Scheduler $(if ($Steps -gt 0) { $Steps } else { 'default' }) steps, encoder fp16=$(-not $EncoderFp32)" })
Write-Host "[run_robot] $mode"
Write-Host "[run_robot] $Python $($cmdArgs -join ' ')"
if ($DryRun) { return }

& $Python @cmdArgs
exit $LASTEXITCODE
