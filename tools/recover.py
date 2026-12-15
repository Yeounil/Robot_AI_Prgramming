"""(ACT·Diffusion 공용) 잡기를 놓치면 그 자리에서 헛손질하지 않고, 팔을 들어 위 카메라에 바구니가 보이게 한 뒤 처음부터 다시 추론한다.

  RECOVER=1   켜기 (common/run_robot.ps1 -Recover)

놓침 판정 (팔이 바구니 쪽으로 내려가 있을 때만)
  1) 빈손으로 닫힘: (바구니 안에서 그리퍼를 벌린 뒤) 그리퍼 명령이 '완전히 닫기'(< 6)인 채 10 스텝이 지났는데 실제 그리퍼도 6 아래까지 닫혔다.
     큐브를 잡고 있으면 큐브에 걸려 약 9 에서 멈춘다 (학습 데이터 314회 중 하위 1% 가 8.6).
  2) 같은 자리 반복: 종이 쪽으로 한 번도 가지 않고 닫기 시도를 3번 했다.
복구 동작: 좌우(shoulder_pan)와 손목 회전은 그대로 두고 제자리에서 위로만 든다 (약 1.6초, 천천히 출발·도착).
  든 높이는 사용자가 팔을 직접 들어 보인 자세 (lift -6.2, elbow -42.2, wrist_flex 78.4) 그대로.
  그리퍼는 벌린다. 도착하면 남은 행동 청크를 버리고 지금 화면으로 새로 추론한다.
"""
import os

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# 든 자세: shoulder_lift, elbow_flex, wrist_flex (°). pan·roll 은 놓친 자리 그대로.
# 사용자가 팔을 직접 들어 보인 자세를 읽은 값 그대로 (12/14 밤 측정)
UP = {1: -6.2, 2: -42.2, 3: 78.4}
UP_GRIPPER = 35.0                      # 벌린 채로 (닫힌 채 다시 내려가면 큐브를 민다)
LIFT_STEPS, COOLDOWN = 48, 45          # 48 스텝 = 1.6초
CLOSED_CMD, EMPTY_STATE, CLOSED_RUN = 6.0, 6.0, 10
IN_BASKET_PAN, IN_BASKET_LIFT = -15.0, 30.0


class Recovery:
    def __init__(self):
        self.state = None
        self.closed_run = 0
        self.attempts = 0
        self.prev_cmd = None
        self.plan = []
        self.cool = 0
        self.need_reset = False
        self.count = 0
        self.off = False
        self.opened = False       # 바구니 안에서 그리퍼를 한 번 벌린 뒤에만 '빈손으로 닫힘'을 본다 (출발할 때는 원래 닫혀 있다)

    def observe(self, obs):
        self.state = np.array([float(obs.get(f"{m}.pos", np.nan)) for m in MOTORS])

    def _start(self, why):
        s = self.state.copy()
        up = s.copy()
        for i, v in UP.items():
            up[i] = v
        up[5] = UP_GRIPPER
        ease = lambda x: x * x * (3 - 2 * x)          # 천천히 출발, 천천히 도착
        self.plan = [s + (up - s) * ease(k / LIFT_STEPS) for k in range(1, LIFT_STEPS + 1)]
        self.closed_run, self.attempts, self.opened = 0, 0, False
        self.count += 1
        print(f"[recover] 놓침 감지 ({why}) → 팔을 들고 다시 추론 (누적 {self.count}회)")

    def filter(self, action):
        """정책이 낸 명령 dict 를 받아, 복구 중이면 복구 동작으로 바꿔 돌려준다."""
        if self.off:                      # 끝나고 원위치로 돌아가는 중
            return action
        if self.state is None or np.isnan(self.state).any():
            return action
        if self.plan:
            a = self.plan.pop(0)
            if not self.plan:
                self.need_reset, self.cool = True, COOLDOWN
            return {**action, **{f"{m}.pos": float(a[i]) for i, m in enumerate(MOTORS)}}
        g = float(action.get("gripper.pos", np.nan))
        pan, lift, gs = self.state[0], self.state[1], self.state[5]
        if pan > 0:                       # 종이 쪽까지 갔다 = 한 번의 시도가 끝남
            self.attempts = 0
        if self.cool > 0:
            self.cool -= 1
            self.prev_cmd = g
            return action
        in_basket = pan < IN_BASKET_PAN and lift > IN_BASKET_LIFT
        if self.prev_cmd is not None and self.prev_cmd >= 15 > g and in_basket:
            self.attempts += 1
        self.prev_cmd = g
        self.closed_run = self.closed_run + 1 if g < CLOSED_CMD else 0
        if not in_basket:
            self.opened = False
        elif g > 20:
            self.opened = True
        why = None
        if in_basket and self.opened and self.closed_run >= CLOSED_RUN and gs < EMPTY_STATE:
            why = f"빈손으로 닫힘, 그리퍼 {gs:.1f}"
        elif in_basket and self.attempts >= 3:
            why = "같은 자리에서 3번째 시도"
        if why:
            self._start(why)
            return self.filter(action)
        return action


_RC = None


def install_return():
    """끝나고 원위치로 돌아갈 때 바로 접지 않고, 먼저 제자리에서 든 자세(UP)까지 올린 뒤 돌아간다 (바구니에 걸리지 않게). 항상 켜짐."""
    import time

    from lerobot.rollout.strategies.core import RolloutStrategy

    if getattr(RolloutStrategy, "_lift_return_installed", False):
        return
    orig = RolloutStrategy._return_to_initial_position

    def lift_then_return(hw, *args, **kwargs):
        if _RC is not None:
            _RC.off = True
        try:
            robot = hw.robot_wrapper
            obs = robot.get_observation()
            cur = {f"{m}.pos": float(obs[f"{m}.pos"]) for m in MOTORS}
            if cur["shoulder_lift.pos"] > UP[1] + 5:          # 이미 높이 있으면 건너뜀
                up = dict(cur)
                for i, v in UP.items():
                    up[f"{MOTORS[i]}.pos"] = v
                n = int(LIFT_STEPS / 30 * 50)
                print("[recover] 종료: 팔을 먼저 들고 원위치로")
                for k in range(1, n + 1):
                    x = k / n
                    e = x * x * (3 - 2 * x)
                    robot.send_action({j: cur[j] + (up[j] - cur[j]) * e for j in cur})
                    time.sleep(1 / 50)
        except Exception as ex:
            print(f"[recover] 종료 전 들기 실패 ({ex}) → 바로 원위치로")
        return orig(hw, *args, **kwargs)

    RolloutStrategy._return_to_initial_position = staticmethod(lift_then_return)
    RolloutStrategy._lift_return_installed = True


def install():
    if os.environ.get("RECOVER", "") not in ("1", "true", "on"):
        return None
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.robots.so_follower.so_follower import SOFollower

    if getattr(SOFollower, "_recover_installed", False):
        return None
    rc = Recovery()
    orig_obs, orig_send = SOFollower.get_observation, SOFollower.send_action

    def get_observation(self):
        obs = orig_obs(self)
        rc.observe(obs)
        return obs

    def send_action(self, action):
        return orig_send(self, rc.filter(action))

    def wrap(cls):                        # ACT 와 Diffusion 둘 다: 복구가 끝나면 남은 청크(와 누적 상태)를 버리고 새로 계획
        orig_select = cls.select_action

        def select_action(self, batch, *args, **kwargs):
            if rc.need_reset:
                rc.need_reset = False
                self.reset()
            return orig_select(self, batch, *args, **kwargs)

        cls.select_action = select_action

    wrap(ACTPolicy)
    wrap(DiffusionPolicy)
    try:                                  # pi05 는 transformers 가 있어야 불러올 수 있다
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        wrap(PI05Policy)
    except Exception:
        pass
    SOFollower.get_observation, SOFollower.send_action = get_observation, send_action
    SOFollower._recover_installed = True
    global _RC
    _RC = rc
    print("[recover] 놓치면 팔을 들어 다시 추론 (RECOVER=1)")
    return rc
