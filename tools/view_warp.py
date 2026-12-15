"""위 카메라 영상을 학습 때 카메라 시점으로 바꿔서 모델에 넣는다 (2층 변환).

지금 위 카메라의 위치가 녹화 때와 다르면 화면 전체를 한 번 돌리고 옮기는 것으로는 맞출 수 없다: 바닥에 있는 큐브와
높이가 있는 팔이 화면에서 서로 다르게 옮겨지기 때문이다 (시차). 그래서 두 층으로 나눠 따로 변환한 뒤 합친다.
  H      바닥 층 (큐브·종이·바구니 바닥). calib_view.py cubes 로 구한다
  H_arm  팔 층 (보라색 팔 영역).           calib_view.py record + fit 으로 구한다
H_arm 이 없으면 화면 전체에 H 하나만 적용한다. view_warp.json 이 있으면 common/lerobot_trt.py / align_camera.py 가 자동 적용.

  VIEW_WARP=none   적용 끄기          VIEW_WARP=<경로>   다른 json 사용
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "view_warp.json")


def load_dict(path=None):
    path = path or os.environ.get("VIEW_WARP") or DEFAULT
    if path.lower() == "none" or not os.path.isfile(path):
        return None, None
    return json.load(open(path, encoding="utf-8")), path


def load(path=None):
    """(바닥 층 3x3 행렬 지금 화면→학습 화면, 위 카메라 번호, 파일 경로). 없으면 (None, None, None)."""
    d, path = load_dict(path)
    if d is None:
        return None, None, None
    return np.array(d["H"], dtype=np.float64), d.get("top_index", 0), path


def arm_region(img, rgb=True):
    """팔 영역 (보라색 + 그 사이에 낀 검은 모터). uint8 0/255."""
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV if rgb else cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (118, 70, 40), (150, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((25, 25), np.uint8)))
    if n <= 1:
        return np.zeros_like(m)
    area = np.bincount(lab[m > 0], minlength=n)
    area[0] = 0
    m = np.where(lab == int(np.argmax(area)), m, 0).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))


def apply(img, M, M_arm=None, rgb=True):
    import cv2

    h, w = img.shape[:2]
    base = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if M_arm is None:
        return base
    mask = arm_region(img, rgb)
    if not mask.any():
        return base
    old = cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_NEAREST)           # 바닥 층에 남은 팔 자국
    new = cv2.warpPerspective(mask, M_arm, (w, h), flags=cv2.INTER_NEAREST)       # 팔이 있어야 할 자리
    hole = cv2.dilate(old, np.ones((5, 5), np.uint8)) & ~new
    if hole.any():                                                                # 자국 중 새 팔에 안 덮이는 부분은 주변으로 메운다
        ys, xs = np.nonzero(hole)
        y0, y1, x0, x1 = max(ys.min() - 8, 0), min(ys.max() + 9, h), max(xs.min() - 8, 0), min(xs.max() + 9, w)
        base[y0:y1, x0:x1] = cv2.inpaint(base[y0:y1, x0:x1], hole[y0:y1, x0:x1], 3, cv2.INPAINT_TELEA)
    arm = cv2.warpPerspective(img, M_arm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    base[new > 0] = arm[new > 0]
    return base


def make(path=None):
    """RGB 프레임을 받아 변환된 프레임을 돌려주는 함수 (보정 파일이 없으면 None)."""
    d, path = load_dict(path)
    if d is None:
        return None
    M = np.array(d["H"], dtype=np.float64)
    M_arm = np.array(d["H_arm"], dtype=np.float64) if d.get("H_arm") is not None else None
    f = lambda img, rgb=True: apply(img, M, M_arm, rgb)
    f.layers = 2 if M_arm is not None else 1
    f.top_index = d.get("top_index", 0)
    f.path = path
    return f


def install(top_index=None):
    """LeRobot OpenCVCamera 가 내놓는 위 카메라 프레임에 변환을 끼워 넣는다. 적용하면 True."""
    f = make()
    if f is None:
        return False
    from lerobot.cameras.opencv.camera_opencv import ColorMode, OpenCVCamera

    if getattr(OpenCVCamera, "_view_warp_installed", False):
        return True
    top = str(f.top_index if top_index is None else top_index)
    orig = OpenCVCamera._postprocess_image

    def _postprocess_image(self, image):
        out = orig(self, image)
        if str(self.index_or_path) == top:
            out = f(out, rgb=self.color_mode == ColorMode.RGB)
        return out

    OpenCVCamera._postprocess_image = _postprocess_image
    OpenCVCamera._view_warp_installed = True
    print(f"[view_warp] 위 카메라 #{top} 영상을 학습 시점으로 변환 ({'바닥+팔 2층' if f.layers == 2 else '1층'}): {os.path.basename(f.path)}")
    return True
