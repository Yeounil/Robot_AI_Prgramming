# 실물 SO-101 실행 (Windows / PowerShell 용). 모델 폴더의 config.json 을 보고 Diffusion·ACT·pi05 를 알아서 고른다.
# 저장소 최상위에서 실행한다. -Model 의 상대 경로도 실행한 위치 기준이다.
#
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1                          # 기본: TensorRT + DDIM 10
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -Port COM4 -GripperCam 1 -TopCam 0
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -Steps 20                # DDIM 20 (조금 더 정확, 조금 느림)
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -EncoderFp32             # 이미지 인코더 fp32 (기본은 fp16: 원본 해상도 모델에서 33.7 → 30.9 ms, 정확도 동일)
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -Model model\Final_cube_diffusion   # 다른 모델 (엔진은 모델마다 따로 build)
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -NoTrt                   # TensorRT 없이 원본 PyTorch (비교용)
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -DryRun                  # 실행할 명령만 출력
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -NoOffsets               # joint_offsets.json 관절 보정값 끄기
#   powershell -ExecutionPolicy Bypass -File common\run_robot.ps1 -Model model\act_final -NoTrt -ActSmooth 5 --policy.n_action_steps=50   # ACT: 떨림 제거 + 50 스텝마다 다시 계획
#   (tools\joint_offsets.json 이 있으면 자동 적용. tools\tune_offsets.py 로 만든다: 녹화 재생이 큐브 옆을 집을 때)
#   그 밖의 lerobot-rollout 인자는 뒤에 그대로 붙이면 전달된다 (예: --display_data=true)
#
# 처음 한 번 확인할 것
#   lerobot-find-port               → 팔로워암 COM 번호 (-Port)
#   lerobot-find-cameras opencv     → 카메라 번호. outputs\captured_images 사진으로 어느 번호가 어느 카메라인지 확인
#   python diffusion\trt_diffusion.py build model\pretrained_model   → 이 PC GPU 용 엔진 (모델/GPU/TensorRT 바뀌면 다시)
#   python common\trt_act.py build model\act_final               → ACT 모델용 엔진 (config.json 의 type 이 act 면 자동으로 이 엔진을 쓴다. 없으면 PyTorch)
[CmdletBinding(PositionalBinding = $false)]   # 뒤에 붙인 lerobot 인자가 -Port, -RobotId 자리로 들어가지 않게
param(
    [string]$Model      = "",                  # 비우면 <저장소>\model\pretrained_model (Diffusion 원본 해상도 480x640). pi05: model\pi05_final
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
    [int]$ActSmooth     = 0,                   # ACT 전용: 청크 안 N 프레임 이동평균으로 떨림 제거 (예: 5). 0 이면 끔
    [switch]$NoWarp,                           # tools\view_warp.json (tools\calib_view.py 로 만든 위 카메라 시점 보정) 끄기
    [switch]$Rec,                              # 모델이 본 화면·관절 상태·명령을 tools\rec\<시각>\ 에 저장 (어긋나는 순간 분석용)
    [switch]$Recover,                          # 잡기를 놓치면 팔을 들고 다시 추론 (tools\recover.py, ACT·Diffusion 공용)
    [switch]$Assist,                           # 위 카메라에서 큐브를 찾아 ACT 의 잡는 자세를 그쪽으로 고침 (tools\assist.py)
    [switch]$Rtc,                              # pi05 전용: 추론을 뒤에서 돌리며 끊김 없이 이어 붙임 (--inference.type=rtc). 다듬기·앞부분 엔진은 쓰지 않는다
    [string]$Pi05Precision = "",               # pi05 전용: lerobot(원본 dtype, 약 7.5GB) | bf16(약 5GB) | 비우면 GPU 메모리 11GB 기준 자동
    [string]$Python     = "",                  # 비우면: 활성화된 가상환경 → C:\Users\<사용자>\robot_course\env 순서로 찾음
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent                     # 저장소 최상위
if (-not $Model) { $Model = Join-Path $Root "model\pretrained_model" }
if (-not (Test-Path (Join-Path $Model "config.json"))) { throw "모델 폴더가 아님 (config.json 없음): $Model" }
$Model = (Resolve-Path $Model).Path                         # 실행한 위치 기준으로 먼저 절대 경로로 바꾼다
Set-Location $PSScriptRoot
$Tools = Join-Path $Root "tools"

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
$policyType = (Get-Content (Join-Path $Model "config.json") -Raw -Encoding UTF8 | ConvertFrom-Json).type
$useTrt = -not $NoTrt
if ($policyType -eq "act") {
    # ACT: 신경망 전체를 엔진 하나로 (trt_act.py). 엔진이 없으면 멈추지 않고 PyTorch 로 실행한다.
    $engine = Join-Path $Model "trt\act_fp16.engine"
    if ($useTrt -and -not (Test-Path $engine)) {
        Write-Warning "ACT TensorRT 엔진 없음: $engine → PyTorch 로 실행합니다.`n  엔진 만들기: & `"$Python`" $Root\common\trt_act.py build $Model"
        $useTrt = $false
    }
} elseif ($policyType -eq "pi05") {
    # pi05: 엔진 3개 (다듬기·영상·언어 앞부분, pi05\trt_pi05.py). 없는 엔진은 그 부분만 PyTorch 로 실행한다. 다듬기 횟수는 -Steps (기본: 학습 설정 10)
    $engine = Join-Path $Model "trt\pi05_step_fp16.engine"
    if ($Rtc) { $useTrt = $false }
    if ($useTrt -and -not (Test-Path $engine)) {
        Write-Warning "pi05 TensorRT 엔진 없음: $engine → PyTorch 로 실행합니다 (청크당 약 3배 느림).`n  엔진 만들기: & `"$Python`" $Root\pi05\trt_pi05.py build $Model"
        $useTrt = $false
    }
    if ($Task -eq "Grab and Move all cubes") { $Task = "Pick up all the cubes from the basket and place them on the white paper." }
} else {
    $engine = Join-Path $Model "trt\unet_fp16.engine"
    if ($useTrt -and -not (Test-Path $engine)) {
        throw "TensorRT 엔진 없음: $engine`n먼저: & `"$Python`" $Root\diffusion\trt_diffusion.py build $Model"
    }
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
$env:TRT_DISABLE      = $(if ($useTrt) { "0" } else { "1" })
$env:JOINT_OFFSETS    = $(if ($NoOffsets) { "none" } else { "" })
$env:ACT_SMOOTH       = $(if ($ActSmooth -gt 1) { "$ActSmooth" } else { "" })
$env:VIEW_WARP        = $(if ($NoWarp) { "none" } else { "" })
$env:DEBUG_REC        = $(if ($Rec) { "1" } else { "" })
$env:RECOVER          = $(if ($Recover) { "1" } else { "" })
$env:ASSIST           = $(if ($Assist) { "1" } else { "" })
$env:PI05_TRT         = $(if ($useTrt) { "1" } else { "0" })
$env:PI05_PRECISION   = $Pi05Precision
$env:PI05_STEPS       = $(if ($policyType -eq "pi05" -and $Steps -gt 0) { "$Steps" } else { "" })
if ($Assist) { Write-Host "[run_robot] 큐브 위치 보조 켬 (-Assist). 실행 중 [assist] 줄이 나와야 합니다" }
if (-not $NoWarp -and (Test-Path (Join-Path $Tools "view_warp.json"))) { Write-Host "[run_robot] 위 카메라 시점 보정 적용: tools\view_warp.json (끄려면 -NoWarp)" }
if (-not $NoOffsets -and (Test-Path (Join-Path $Tools "joint_offsets.json"))) { Write-Host "[run_robot] 관절 보정값 적용: $(Get-Content (Join-Path $Tools joint_offsets.json) -Raw -Encoding UTF8)" }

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

if ($Rtc) { $cmdArgs += "--inference.type=rtc" }
$mode = $(if ($policyType -eq "pi05") { "pi05, 엔진 $(if ($useTrt) { 'TensorRT' } else { 'PyTorch' })$(if ($Rtc) { ', RTC' })" } elseif (-not $useTrt) { "PyTorch (TensorRT 끔)" } elseif ($policyType -eq "act") { "ACT TensorRT (trt\act_fp16.engine)" } else { "TensorRT, $Scheduler $(if ($Steps -gt 0) { $Steps } else { 'default' }) steps, encoder fp16=$(-not $EncoderFp32)" })
Write-Host "[run_robot] $mode"
Write-Host "[run_robot] $Python $($cmdArgs -join ' ')"
if ($DryRun) { return }

& $Python @cmdArgs
exit $LASTEXITCODE
