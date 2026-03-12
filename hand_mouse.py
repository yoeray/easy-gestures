from __future__ import annotations

import ctypes
import math
import socket
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

# Reduce OpenCV jitter / thread weirdness
cv2.setNumThreads(1)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

_now = time.perf_counter
_sleep = time.sleep


# =========================
# CONFIG
# =========================
MODEL_PATH = "models/hand_landmarker.task"
TARGET_HANDEDNESS = "Left"  # mirrored webcam right hand usually shows as Left

# Rectangle sizing relative to calibrated hand scale
RECT_WIDTH_SCALE = 9
RECT_HEIGHT_SCALE = 4.7

# Smoothing for rectangle/pointer source
CENTER_ALPHA = 0.80
SCALE_ALPHA = 0.75
POINTER_ALPHA = 0.85

# Deadzone for screen mapping
DEADZONE_RATIO_X = 0.10
DEADZONE_RATIO_Y = 0.10

# Low-latency pinch logic from RAW fingertip distances
PINCH_ON_RATIO = 0.28
PINCH_OFF_RATIO = 0.45
PINCH_ON_FRAMES = 1
PINCH_OFF_FRAMES = 2

# Camera
CAM_WIDTH = 800
CAM_HEIGHT = 450
CAM_FPS = 80
CAMERA_WARMUP_SEC = 0.45
WARMUP_SLEEP_SEC = 0.010

# IPC
WORKER_HOST = "127.0.0.1"
WORKER_PORT = 50555

VERBOSE = False


# =========================
# WINDOWS MOUSE / KEYBOARD
# =========================
user32 = ctypes.windll.user32

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
VK_ESCAPE = 0x1B


def screen_size() -> tuple[int, int]:
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def set_cursor_pos(x: int, y: int) -> None:
    user32.SetCursorPos(int(x), int(y))


def mouse_left_down() -> None:
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)


def mouse_left_up() -> None:
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def escape_pressed() -> bool:
    return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)


# =========================
# MEDIAPIPE
# =========================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
PINKY_MCP = 17


# =========================
# HELPERS
# =========================
def log(msg: str) -> None:
    if VERBOSE:
        print(msg, flush=True)


def smooth_point(prev: tuple[int, int] | None, current: tuple[int, int], alpha: float) -> tuple[int, int]:
    if prev is None:
        return current
    x = int(prev[0] * (1.0 - alpha) + current[0] * alpha)
    y = int(prev[1] * (1.0 - alpha) + current[1] * alpha)
    return (x, y)


def smooth_value(prev: float | None, current: float, alpha: float) -> float:
    if prev is None:
        return current
    return prev * (1.0 - alpha) + current * alpha


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def apply_deadzone(norm_value: float, deadzone_ratio: float) -> float:
    centered = (norm_value - 0.5) * 2.0
    abs_val = abs(centered)

    if abs_val < deadzone_ratio:
        centered = 0.0
    else:
        sign = 1.0 if centered >= 0 else -1.0
        centered = sign * ((abs_val - deadzone_ratio) / max(1e-6, (1.0 - deadzone_ratio)))
        centered = max(-1.0, min(1.0, centered))

    return centered * 0.5 + 0.5


def lm_to_px(lm, width: int, height: int) -> tuple[int, int]:
    return int(lm.x * width), int(lm.y * height)


def distance_pts(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def distance_px(a, b, width: int, height: int) -> float:
    ax, ay = lm_to_px(a, width, height)
    bx, by = lm_to_px(b, width, height)
    return math.hypot(ax - bx, ay - by)


def midpoint(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)


def clamp_screen(x: int, y: int, screen_w: int, screen_h: int) -> tuple[int, int]:
    x = max(0, min(screen_w - 1, x))
    y = max(0, min(screen_h - 1, y))
    return x, y


def compute_hand_scale(hand_landmarks, width: int, height: int) -> float:
    wrist = hand_landmarks[WRIST]
    index_mcp = hand_landmarks[INDEX_MCP]
    middle_mcp = hand_landmarks[MIDDLE_MCP]
    pinky_mcp = hand_landmarks[PINKY_MCP]

    palm_width = distance_px(index_mcp, pinky_mcp, width, height)
    palm_height = distance_px(wrist, middle_mcp, width, height)
    return (palm_width + palm_height) / 2.0


def compute_hand_center(hand_landmarks, width: int, height: int) -> tuple[int, int]:
    indices = [WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]
    xs, ys = [], []

    for idx in indices:
        x, y = lm_to_px(hand_landmarks[idx], width, height)
        xs.append(x)
        ys.append(y)

    return int(sum(xs) / len(xs)), int(sum(ys) / len(ys))


def make_rect_from_center_scale(center_x: int, center_y: int, hand_scale: float):
    rect_w = int(hand_scale * RECT_WIDTH_SCALE)
    rect_h = int(hand_scale * RECT_HEIGHT_SCALE)

    x1 = int(center_x - rect_w / 2)
    y1 = int(center_y - rect_h / 2)
    x2 = int(center_x + rect_w / 2)
    y2 = int(center_y + rect_h / 2)

    return (x1, y1, x2, y2), rect_w, rect_h


def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def close_camera(cap):
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    return None


def map_point_to_screen(
    point: tuple[int, int],
    rect: tuple[int, int, int, int],
    screen_w: int,
    screen_h: int,
) -> tuple[int, int]:
    x1, y1, x2, y2 = rect
    px, py = point

    rel_x = clamp01((px - x1) / max(1, (x2 - x1)))
    rel_y = clamp01((py - y1) / max(1, (y2 - y1)))

    rel_x = apply_deadzone(rel_x, DEADZONE_RATIO_X)
    rel_y = apply_deadzone(rel_y, DEADZONE_RATIO_Y)

    sx = int(rel_x * (screen_w - 1))
    sy = int(rel_y * (screen_h - 1))
    return sx, sy


def release_mouse_if_needed(mouse_down_sent: bool) -> bool:
    if mouse_down_sent:
        mouse_left_up()
    return False


def open_command_socket() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((WORKER_HOST, WORKER_PORT))
    sock.setblocking(False)
    return sock


# =========================
# MAIN
# =========================
def main():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    screen_w, screen_h = screen_size()

    cap = open_camera()
    if cap is None:
        return

    command_sock = open_command_socket()

    calibrated = None
    smooth_center = None
    smooth_scale = None
    smooth_index_tip = None
    smooth_thumb_tip = None

    click_hold_latched = False
    mouse_down_sent = False

    pinch_on_counter = 0
    pinch_off_counter = 0

    camera_warmup_until = _now() + CAMERA_WARMUP_SEC

    drag_anchor_midpoint = None
    drag_anchor_midpoint_screen = None
    drag_anchor_cursor = None
    last_cursor_pos = None

    reset_requested = False

    with HandLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                if escape_pressed():
                    break

                # Commands from listener
                while True:
                    try:
                        data, _addr = command_sock.recvfrom(1024)
                    except BlockingIOError:
                        break
                    except Exception:
                        break

                    cmd = data.decode("utf-8", errors="ignore").strip().upper()
                    if cmd == "STOP":
                        return
                    elif cmd == "RESET":
                        reset_requested = True

                ok, frame = cap.read()
                if not ok:
                    if _now() < camera_warmup_until:
                        _sleep(WARMUP_SLEEP_SEC)
                        continue
                    break

                now = _now()
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int(now * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                target_hand_found = False

                if result.hand_landmarks and len(result.hand_landmarks) > 0:
                    hand_landmarks = result.hand_landmarks[0]

                    if result.handedness and len(result.handedness) > 0 and len(result.handedness[0]) > 0:
                        label = result.handedness[0][0].category_name
                    else:
                        label = "Unknown"

                    if label == TARGET_HANDEDNESS:
                        target_hand_found = True

                        raw_thumb_tip = lm_to_px(hand_landmarks[THUMB_TIP], w, h)
                        raw_index_tip = lm_to_px(hand_landmarks[INDEX_TIP], w, h)

                        raw_center = compute_hand_center(hand_landmarks, w, h)
                        raw_scale = compute_hand_scale(hand_landmarks, w, h)

                        smooth_center = smooth_point(smooth_center, raw_center, CENTER_ALPHA)
                        smooth_scale = smooth_value(smooth_scale, raw_scale, SCALE_ALPHA)

                        smooth_thumb_tip = smooth_point(smooth_thumb_tip, raw_thumb_tip, POINTER_ALPHA)
                        smooth_index_tip = smooth_point(smooth_index_tip, raw_index_tip, POINTER_ALPHA)

                        # First-time auto init
                        if calibrated is None and smooth_scale is not None and smooth_center is not None:
                            rect, rect_w, rect_h = make_rect_from_center_scale(
                                smooth_center[0], smooth_center[1], smooth_scale
                            )
                            calibrated = {
                                "hand_scale": smooth_scale,
                                "anchor_center": smooth_center,
                                "rect": rect,
                                "rect_w": rect_w,
                                "rect_h": rect_h,
                                "timestamp": now,
                            }

                        # External reset command
                        if reset_requested and smooth_scale is not None and smooth_center is not None:
                            rect, rect_w, rect_h = make_rect_from_center_scale(
                                smooth_center[0], smooth_center[1], smooth_scale
                            )
                            calibrated = {
                                "hand_scale": smooth_scale,
                                "anchor_center": smooth_center,
                                "rect": rect,
                                "rect_w": rect_w,
                                "rect_h": rect_h,
                                "timestamp": now,
                            }
                            click_hold_latched = False
                            pinch_on_counter = 0
                            pinch_off_counter = 0
                            drag_anchor_midpoint = None
                            drag_anchor_midpoint_screen = None
                            drag_anchor_cursor = None
                            reset_requested = False

                        raw_index_thumb_dist = distance_pts(raw_index_tip, raw_thumb_tip)
                        pinch_on_threshold = raw_scale * PINCH_ON_RATIO
                        pinch_off_threshold = raw_scale * PINCH_OFF_RATIO

                        if raw_index_thumb_dist <= pinch_on_threshold:
                            pinch_on_counter += 1
                            pinch_off_counter = 0
                        elif raw_index_thumb_dist >= pinch_off_threshold:
                            pinch_off_counter += 1
                            pinch_on_counter = 0
                        else:
                            pinch_on_counter = 0
                            pinch_off_counter = 0

                        if (not click_hold_latched) and pinch_on_counter >= PINCH_ON_FRAMES:
                            click_hold_latched = True

                        if click_hold_latched and pinch_off_counter >= PINCH_OFF_FRAMES:
                            click_hold_latched = False

                        if calibrated is not None and smooth_index_tip is not None and smooth_thumb_tip is not None:
                            if not click_hold_latched:
                                sx, sy = map_point_to_screen(
                                    smooth_index_tip,
                                    calibrated["rect"],
                                    screen_w,
                                    screen_h,
                                )
                                sx, sy = clamp_screen(sx, sy, screen_w, screen_h)
                                set_cursor_pos(sx, sy)
                                last_cursor_pos = (sx, sy)

                                drag_anchor_midpoint = None
                                drag_anchor_midpoint_screen = None
                                drag_anchor_cursor = None
                            else:
                                current_mid = midpoint(smooth_index_tip, smooth_thumb_tip)

                                if drag_anchor_midpoint is None:
                                    drag_anchor_midpoint = current_mid
                                    drag_anchor_midpoint_screen = map_point_to_screen(
                                        drag_anchor_midpoint,
                                        calibrated["rect"],
                                        screen_w,
                                        screen_h,
                                    )

                                    if last_cursor_pos is None:
                                        cx, cy = map_point_to_screen(
                                            smooth_index_tip,
                                            calibrated["rect"],
                                            screen_w,
                                            screen_h,
                                        )
                                        drag_anchor_cursor = clamp_screen(cx, cy, screen_w, screen_h)
                                    else:
                                        drag_anchor_cursor = last_cursor_pos

                                current_mid_screen = map_point_to_screen(
                                    current_mid,
                                    calibrated["rect"],
                                    screen_w,
                                    screen_h,
                                )

                                dx = current_mid_screen[0] - drag_anchor_midpoint_screen[0]
                                dy = current_mid_screen[1] - drag_anchor_midpoint_screen[1]

                                sx = drag_anchor_cursor[0] + dx
                                sy = drag_anchor_cursor[1] + dy
                                sx, sy = clamp_screen(sx, sy, screen_w, screen_h)

                                set_cursor_pos(sx, sy)
                                last_cursor_pos = (sx, sy)

                # If reset was requested but no good hand found yet, keep it pending
                if not target_hand_found:
                    drag_anchor_midpoint = None
                    drag_anchor_midpoint_screen = None
                    drag_anchor_cursor = None

                if click_hold_latched and not mouse_down_sent:
                    mouse_left_down()
                    mouse_down_sent = True
                    drag_anchor_midpoint = None
                    drag_anchor_midpoint_screen = None
                    drag_anchor_cursor = last_cursor_pos

                elif (not click_hold_latched) and mouse_down_sent:
                    mouse_left_up()
                    mouse_down_sent = False
                    drag_anchor_midpoint = None
                    drag_anchor_midpoint_screen = None
                    drag_anchor_cursor = None

        finally:
            mouse_down_sent = release_mouse_if_needed(mouse_down_sent)
            cap = close_camera(cap)
            try:
                command_sock.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
