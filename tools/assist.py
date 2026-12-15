"""(ACT) 위 카메라에서 큐브를 찾아, 모델이 세운 계획의 '잡는 자세'를 실제 큐브 쪽으로 끌어당긴다.

  ASSIST=1   켜기 (common/run_robot.ps1 -Assist)

왜: 학습 때 큐브가 거의 같은 여섯 자리에 있어서, 모델은 '어느 칸'인지만 화면으로 고르고 정확한 위치는 외운 값으로 간다
    (학습 화면에서 큐브를 4 cm 옮겨도 겨누는 곳은 1 cm 만 따라감). 큐브가 1~2 cm 만 어긋나도 옆을 집는다.
방법
  1) 팔이 바구니를 가리지 않을 때(휴식·든 자세·종이 쪽) 위 카메라(시점 보정 후 = 학습 화면 좌표)에서 큐브 위치를 찾아 둔다.
  2) 모델이 새 행동 청크(100 스텝)를 낼 때, 그 안에서 그리퍼를 닫기 시작하는 스텝과 그때의 팔 자세(계획한 잡는 자세)를 읽는다.
  3) 학습 시연 204번의 (닫는 순간의 명령 자세 → 잡은 큐브의 화면 위치)에 맞춘 팔 기하 모델(ref/grasp_kin.npy)로,
     계획한 자세가 화면의 어디를 겨누는지 계산하고, 거기서 가장 가까운 실제 큐브를 잡도록 자세를 가장 적게 고친다.
  4) 두 자세의 차이를 청크에 더한다: 닫기 40 스텝 전부터 서서히 넣고, 닫은 뒤 서서히 뺀다. 손목 회전·그리퍼는 건드리지 않는다.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASKET = (45, 285, 125, 415)          # 큐브를 찾을 범위 (학습 화면 좌표: x0, x1, y0, y1)
MAX_DELTA = 25.0                      # 관절 하나라도 이보다 크게 고쳐야 하면 손대지 않는다 (°)
RAMP_IN, RAMP_END, HOLD, RAMP_OUT = 40, 8, 20, 30     # 닫기 40 스텝 전 ~ 8 스텝 전에 넣고, 20 스텝 유지, 30 스텝에 걸쳐 뺀다
DECAY = 15                            # 새 청크가 시작될 때 이전 보정을 빼는 스텝 수


LOG = os.path.join(HERE, "assist.log")


def say(msg):
    """화면에 찍고 assist.log 에도 남긴다 (실행 뒤에 보조가 실제로 걸렸는지 확인용)."""
    import time

    print(msg)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class GraspMap:
    """팔 기하 모델: 닫는 순간의 명령 자세 (pan, lift, elbow, wrist_flex) → 그때 그리퍼 사이에 있는 큐브의 화면 위치.

    학습 시연 204번의 잡기(ref/grasp_map.npz)에 맞춘 값 (ref/grasp_kin.npy). 에피소드를 빼고 검증한 오차는 중앙 8px(약 8 mm), 90% 21px.
    height() 는 그리퍼 끝 높이에 해당하는 값으로, 시연의 잡는 자세에서는 거의 일정하다 (바닥). 자세를 고칠 때 이 값을 유지한다.
    """

    def __init__(self, path=None):
        self.p = np.load(path or os.path.join(HERE, "ref", "grasp_kin.npy"))
        self.n = len(np.load(os.path.join(HERE, "ref", "grasp_map.npz"))["P"])

    def _rz(self, q):
        bx, by, p0, s, c0, L1, L2, L3, o1, o2, o3, z0 = self.p
        l, e, w = np.radians(q[1]), np.radians(q[2]), np.radians(q[3])
        r = c0 + L1 * np.sin(l + o1) + L2 * np.cos(l + e + o2) + L3 * np.cos(l + e + w + o3)
        z = L1 * np.cos(l + o1) - L2 * np.sin(l + e + o2) - L3 * np.sin(l + e + w + o3) - z0
        return r, z

    def pixel(self, q):
        r, _ = self._rz(q)
        a = np.radians(q[0]) * self.p[3] + self.p[2]
        return np.array([self.p[0] + r * np.sin(a), self.p[1] - r * np.cos(a)])

    def height(self, q):
        return self._rz(q)[1]

    def correct(self, q, px):
        """자세 q 를 가장 적게 바꿔서 화면 위치 px 를 잡게 하는 변화량 (°). 높이는 q 그대로."""
        from scipy.optimize import least_squares

        q = np.asarray(q, float)
        z0 = self.height(q)
        res = least_squares(lambda d: np.r_[self.pixel(q + d) - px, self.height(q + d) - z0, 0.03 * d], np.zeros(4))
        return res.x


def find_cubes_rgb(rgb):
    import cv2

    import calib_view

    pts = calib_view.find_cubes(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    x0, x1, y0, y1 = BASKET
    return np.array([p for p in pts if x0 <= p[0] <= x1 and y0 <= p[1] <= y1], float).reshape(-1, 2)


def grasp_index(g, start_open):
    """청크의 그리퍼 명령 g 에서 '벌린 뒤 닫기 시작'하는 스텝. 없으면 None."""
    opened = start_open
    for k in range(len(g)):
        if g[k] > 20:
            opened = True
        elif opened and g[k] < 15:
            return k
    return None


class Assist:
    def __init__(self, mean, std, top_key="wrist", verbose=True):
        self.map = GraspMap()
        self.mean, self.std = np.asarray(mean, float), np.asarray(std, float)
        self.top_key, self.verbose = top_key, verbose
        self.cubes = np.zeros((0, 2))
        self.state = None
        self.off = np.zeros((1, 4))       # 지금 청크에 넣은 보정 (스텝별)
        self.k = 0                        # 지금 청크에서 몇 스텝째인지
        self.last = None                  # 마지막 결정 (기록·시험용)

    def observe(self, obs):
        from recover import MOTORS

        self.state = np.array([float(obs.get(f"{m}.pos", np.nan)) for m in MOTORS])
        img = obs.get(self.top_key)
        if img is None or np.isnan(self.state).any():
            return
        pan, lift = self.state[0], self.state[1]
        if pan > 0 or lift < 5:           # 팔이 바구니 위에 뻗어 있지 않을 때만 큐브 위치를 새로 본다
            c = find_cubes_rgb(img)
            if len(c) or pan > 0:
                self.cubes = c

    def plan(self, chunk):
        """chunk: (T, 6) 실제 각도(°). 보정 (T, 4) 을 돌려준다."""
        T = len(chunk)
        prev = self.off[min(self.k, len(self.off) - 1)]
        off = prev[None, :] * (1 - smooth(np.arange(T) / DECAY))[:, None]
        self.last = None
        start_open = self.state is not None and self.state[5] > 20
        i = grasp_index(chunk[:, 5], start_open)
        if i is not None and len(self.cubes):
            q = chunk[i, :4]
            aim = self.map.pixel(q)
            j = int(np.argmin(np.linalg.norm(self.cubes - aim, axis=1)))
            delta = self.map.correct(q, self.cubes[j])
            if np.abs(delta).max() <= MAX_DELTA and np.linalg.norm(self.map.pixel(q + delta) - self.cubes[j]) < 5:
                k = np.arange(T)
                w = smooth((k - (i - RAMP_IN)) / (RAMP_IN - RAMP_END)) * (1 - smooth((k - (i + HOLD)) / RAMP_OUT))
                off = off + delta[None, :] * w[:, None]
                self.last = {"step": i, "cube": self.cubes[j], "delta": delta, "aim": aim}
                if self.verbose:
                    say(f"[assist] {i} 스텝 뒤 잡기: 모델이 겨눈 곳 ({aim[0]:.0f},{aim[1]:.0f}) → 큐브 ({self.cubes[j][0]:.0f},{self.cubes[j][1]:.0f}), "
                          f"pan {delta[0]:+.1f} lift {delta[1]:+.1f} elbow {delta[2]:+.1f} wrist {delta[3]:+.1f}°")
            elif self.verbose:
                say(f"[assist] 계획한 자리 ({aim[0]:.0f},{aim[1]:.0f}) 근처에 큐브 없음 (필요한 보정 {np.abs(delta).max():.0f}°) → 손대지 않음")
        if i is not None and not len(self.cubes) and self.verbose:
            say(f"[assist] {i} 스텝 뒤 잡기인데 화면에서 찾은 큐브가 없음 → 모델 그대로")
        self.off, self.k = off, 0
        return off

    def apply(self, actions):
        """actions: 정규화된 (B, T, 6) 텐서. 보정을 더해 돌려준다."""
        import torch

        a = actions.detach().float().cpu().numpy()
        chunk = a[0] * self.std + self.mean
        off = self.plan(chunk)
        add = np.zeros_like(a[0])
        add[:, :4] = off / self.std[:4]
        return actions + torch.as_tensor(add, dtype=actions.dtype, device=actions.device)[None]


def load_stats(model_dir):
    from safetensors.numpy import load_file

    st = load_file(os.path.join(model_dir, "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    return st["action.mean"], st["action.std"]


def install(model_dir=None):
    if os.environ.get("ASSIST", "") not in ("1", "true", "on"):
        return None
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.robots.so_follower.so_follower import SOFollower

    if getattr(ACTPolicy, "_assist_installed", False):
        return None
    box = {"a": None}
    orig_from = ACTPolicy.from_pretrained.__func__
    orig_chunk, orig_select, orig_obs = ACTPolicy.predict_action_chunk, ACTPolicy.select_action, SOFollower.get_observation

    def from_pretrained(cls, path, *args, **kwargs):
        policy = orig_from(cls, path, *args, **kwargs)
        try:
            mean, std = load_stats(str(path))
            box["a"] = Assist(mean, std)
            say(f"[assist] 큐브 위치 보조 켬 (시연 {box['a'].map.n}번의 잡기 자세 표)")
        except Exception as e:
            say(f"[assist] 켜지 못함 ({e}) → 모델 그대로 실행")
        return policy

    def predict_action_chunk(self, batch):
        out = orig_chunk(self, batch)
        if box["a"] is not None and self.config.temporal_ensemble_coeff is None:
            try:
                out = box["a"].apply(out)
            except Exception as e:
                say(f"[assist] 오류 ({e}) → 이번 청크는 모델 그대로")
        return out

    def select_action(self, batch, *args, **kwargs):
        out = orig_select(self, batch, *args, **kwargs)
        if box["a"] is not None:
            box["a"].k += 1
        return out

    def get_observation(self):
        obs = orig_obs(self)
        if box["a"] is not None:
            try:
                box["a"].observe(obs)
            except Exception as e:
                say(f"[assist] 화면 읽기 오류 ({e})")
        return obs

    ACTPolicy.from_pretrained = classmethod(from_pretrained)
    ACTPolicy.predict_action_chunk, ACTPolicy.select_action = predict_action_chunk, select_action
    SOFollower.get_observation = get_observation
    ACTPolicy._assist_installed = True
    return box
