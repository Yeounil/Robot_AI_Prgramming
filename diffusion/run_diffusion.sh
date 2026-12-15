#!/usr/bin/env bash
# Diffusion Policy + TensorRT 로 실물 SO-101 실행. 아래 변수만 자기 환경에 맞게 고친다.
#   bash diffusion/run_diffusion.sh                       # 기본: TensorRT + DDIM 10
#   TRT_STEPS=20 bash diffusion/run_diffusion.sh          # DDIM 20 (조금 더 정확, 조금 느림)
#   TRT_ENCODER_FP16=1 bash diffusion/run_diffusion.sh    # 이미지 인코더도 fp16 (원본 해상도 모델이면 권장)
#   TRT_DISABLE=1 bash diffusion/run_diffusion.sh         # TensorRT 없이 원본 PyTorch (비교용)
set -e
[ -n "$MODEL" ] && MODEL=$(cd "$MODEL" 2>/dev/null && pwd || echo "$MODEL")   # 상대 경로는 실행한 위치 기준
cd "$(dirname "$0")"

MODEL=${MODEL:-../model/Final_cube_diffusion}   # <저장소>/model/Final_cube_diffusion
ROBOT_PORT=/dev/ttyACM1        # lerobot-find-port 로 확인한 팔로워암 포트
ROBOT_ID=my_follower           # 캘리브레이션할 때 쓴 --robot.id
TASK="Grab and Move all cubes"
DURATION=120                   # 초

# ⚠ 학습 데이터는 카메라 이름이 반대로 녹화되어 있다. 모델이 본 그대로 맞춰야 한다.
#    overhead = 그리퍼(손목)에 달린 카메라,  wrist = 위에서 내려다보는 카메라
GRIPPER_CAM=/dev/video2        # 그리퍼 카메라 (ls /dev/video* 로 확인)
TOP_CAM=/dev/video0            # 위 카메라
CAMERAS="{ overhead: {type: opencv, index_or_path: ${GRIPPER_CAM}, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: ${TOP_CAM}, width: 640, height: 480, fps: 30} }"

ROBOT_ARGS=(--robot.type=so101_follower --robot.port="$ROBOT_PORT" --robot.id="$ROBOT_ID" --robot.cameras="$CAMERAS")

if command -v lerobot-rollout >/dev/null 2>&1; then
  # LeRobot 에 lerobot-rollout 이 있으면 정책 실행은 이쪽 (0.6.1 은 record 가 데이터 수집 전용)
  python ../common/lerobot_trt.py rollout --strategy.type=base --policy.path="$MODEL" "${ROBOT_ARGS[@]}" \
    --task="$TASK" --duration="$DURATION" "$@"
else
  python ../common/lerobot_trt.py record --policy.path="$MODEL" "${ROBOT_ARGS[@]}" \
    --dataset.repo_id=local/eval_final_cube --dataset.single_task="$TASK" \
    --dataset.num_episodes=1 --dataset.episode_time_s="$DURATION" --dataset.push_to_hub=false "$@"
fi
