#!/usr/bin/env bash
# π0.5 (pi05) 로 실물 SO-101 실행 (Ubuntu). 먼저 한 번: bash pi05/setup_pi05.sh
# 아래 변수를 자기 환경에 맞게 고치거나, 실행할 때 앞에 붙인다.
#   bash pi05/run_pi05.sh
#   ROBOT_PORT=/dev/ttyACM0 GRIPPER_CAM=/dev/video4 TOP_CAM=/dev/video0 bash pi05/run_pi05.sh
#   DURATION=60 REC=1 bash pi05/run_pi05.sh                    # 모델이 본 화면·명령을 tools/rec/ 에 저장
#   bash pi05/run_pi05.sh --policy.n_action_steps=25           # 25스텝마다 다시 보고 계획 (기본 50). 뒤에 붙인 인자는 lerobot-rollout 으로 전달
#   RTC=1 bash pi05/run_pi05.sh                                # 추론을 뒤에서 돌려 멈춤 없이 이어 붙임 (다듬기·앞부분 엔진은 쓰지 않는다)
#   STEPS=8 bash pi05/run_pi05.sh                              # 행동 다듬기 횟수 (기본: 학습 설정 10)
#   NO_TRT=1 bash pi05/run_pi05.sh                             # 엔진 없이 PyTorch 로 (비교용)
set -e
[ -n "$MODEL" ] && MODEL=$(cd "$MODEL" 2>/dev/null && pwd || echo "$MODEL")   # 상대 경로는 실행한 위치 기준
cd "$(dirname "$0")"

MODEL=${MODEL:-../model/pi05_final}        # 기본: <저장소>/model/pi05_final
ROBOT_PORT=${ROBOT_PORT:-/dev/ttyACM1}     # lerobot-find-port 로 확인한 팔로워암 포트
ROBOT_ID=${ROBOT_ID:-my_follower}          # 캘리브레이션할 때 쓴 --robot.id
TASK=${TASK:-Pick up all the cubes from the basket and place them on the white paper.}   # 학습 데이터의 문장과 같아야 한다
DURATION=${DURATION:-120}                  # 초
PY=${PYTHON:-python}

# ⚠ 학습 데이터는 카메라 이름이 반대로 녹화되어 있다. 모델이 본 그대로 맞춰야 한다.
#    overhead = 그리퍼(손목)에 달린 카메라,  wrist = 위에서 내려다보는 카메라
GRIPPER_CAM=${GRIPPER_CAM:-/dev/video2}    # 그리퍼 카메라 (lerobot-find-cameras opencv 로 확인)
TOP_CAM=${TOP_CAM:-/dev/video0}            # 위 카메라
CAMERAS="{ overhead: {type: opencv, index_or_path: ${GRIPPER_CAM}, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: ${TOP_CAM}, width: 640, height: 480, fps: 30} }"

[ -f "$MODEL/config.json" ] || { echo "[오류] 모델 폴더가 아님: $MODEL"; exit 1; }
for part in step vision prefix; do
  [ -f "$MODEL/trt/pi05_${part}_fp16.engine" ] || [ "$NO_TRT" = "1" ] || echo "[경고] 엔진 없음: $MODEL/trt/pi05_${part}_fp16.engine → 그 부분은 PyTorch 로 실행 (먼저: bash pi05/setup_pi05.sh $MODEL)"
done

export PYTHONIOENCODING=utf-8
export PI05_TRT=$([ "$NO_TRT" = "1" ] && echo 0 || echo 1)
export PI05_STEPS=${STEPS:-}
export DEBUG_REC=${REC:-}
EXTRA=()
[ "$RTC" = "1" ] && EXTRA+=(--inference.type=rtc)

"$PY" ../common/lerobot_trt.py rollout --strategy.type=base --policy.path="$MODEL" \
  --robot.type=so101_follower --robot.port="$ROBOT_PORT" --robot.id="$ROBOT_ID" --robot.cameras="$CAMERAS" \
  --task="$TASK" --duration="$DURATION" "${EXTRA[@]}" "$@"
