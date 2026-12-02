"""
FACE MARIO - a 2D platformer controlled with your face and hands.

CONTROLS (webcam)
  * TILT HEAD to the LEFT  (ear toward left shoulder)  -> walk left
  * TILT HEAD to the RIGHT (ear toward right shoulder) -> walk right
  * Head straight                                       -> stand still
    (tilt more = walk faster)
  * Close your hand into a FIST           -> PUNCH
  * OPEN YOUR MOUTH                       -> JUMP (keep it open longer = jump higher)

KEYBOARD FALLBACK
  Arrows / A-D = move, SPACE / W = jump, F / J = punch
  C = recalibrate mouth, R = restart, P = pause, ESC = quit

FILES (same folder as this script)
  background.png        your background picture (optional, fallback sky is used)
  face_landmarker.task  downloaded automatically
  hand_landmarker.task  downloaded automatically

POWERS  (hit a gold ? box from below to get one at random)
  Fire Flower     punch throws a fireball
  Wizard Power    a magic shot that clears every enemy in front of you
  Shield          absorbs one hit
  Super Jump      you jump much higher for a while
  Star            short burst where touching enemies defeats them

FILES (same folder as this script)
  background.png        your background picture (optional)
  sprites/enemy_*.png   your enemy pictures (optional, drawn fallback used)

INSTALL
  pip install opencv-python mediapipe pygame numpy
"""

import math
import random
import threading
import time
import urllib.request
import zlib
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pygame
from interface import Interface
from effects import Effects, PALETTE, halo, spark
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

try:                      # optional: only needed to GENERATE challenge QR codes
    import qrcode
except ImportError:
    qrcode = None

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
FACE_MODEL = BASE_DIR / "face_landmarker.task"
HAND_MODEL = BASE_DIR / "hand_landmarker.task"
BACKGROUND_FILE = BASE_DIR / "background.png"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")

CAMERA_INDEX = 0
CAM_W, CAM_H = 640, 480
TRACK_W, TRACK_H = 480, 360  # smaller inference frame reduces CPU time; landmarks stay normalized

TILE = 48
ROWS = 12
SCREEN_W, SCREEN_H = 1024, TILE * ROWS  # 1024 x 576
FPS = 60

GRAVITY = 2200.0
MAX_FALL = 1100.0
WALK_SPEED = 300.0
ACCEL = 2400.0
FRICTION = 2600.0
JUMP_VEL = 820.0
JUMP_CUT = 0.45          # when mouth closes early, velocity is multiplied by this
COYOTE_TIME = 0.10
JUMP_BUFFER = 0.15
PUNCH_TIME = 0.24
PUNCH_COOLDOWN = 0.32
PUNCH_RANGE = 56
BIG_PUNCH_DAMAGE = 2
INVINCIBLE_TIME = 1.6

# --- powers ---
POWER_DURATION = {"star": 9.0, "superjump": 12.0, "wizard": 18.0, "fire": 22.0}
POWER_NAMES = {"fire": "FIRE FLOWER", "wizard": "WIZARD POWER",
               "shield": "SHIELD", "superjump": "SUPER JUMP", "star": "STAR"}
FIREBALL_SPEED = 520.0
WIZARD_SPEED = 620.0
SUPER_JUMP_VEL = 1180.0
SPRITE_DIR = BASE_DIR / "sprites"

TILT_DEADZONE = 6.0      # lower deadzone makes intentional small tilts register sooner
TILT_FULL = 18.0         # degrees of tilt for full walking speed
TILT_RELEASE = 3.8       # hysteresis: stop walking once tilt drops below this
MOUTH_MIN_THRESHOLD = 0.048
MOUTH_EXTRA = 0.035      # calibrated closed-mouth baseline + adaptive margin

FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
HEAD_SIZE = 56

# --- QR challenges ---
PLAYER_NAME = "Player 1"          # change this to your name (shown on your QR)
CHALLENGE_DIR = BASE_DIR / "challenges"
QR_PREFIX = "FACEMARIO"
QR_SALT = "face-mario-v1"


def ensure_model(path, url):
    if path.exists() and path.stat().st_size > 0:
        return
    print(f"Downloading {path.name} ...")
    tmp = path.with_suffix(".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    print("  done.")


# ------------------------------------------------------------
# QR CHALLENGE HELPERS
# ------------------------------------------------------------
def sanitize_name(name):
    clean = "".join(ch for ch in str(name) if ch.isalnum() or ch in " _-.")
    return clean.strip()[:12] or "Player"


def _checksum(body):
    return format(zlib.crc32((body + QR_SALT).encode("utf-8")) & 0xFFFFFFFF, "08x")


def make_challenge_text(seed, score, name):
    body = f"{QR_PREFIX}|seed={int(seed)}|score={int(score)}|name={sanitize_name(name)}"
    return f"{body}|chk={_checksum(body)}"


def parse_challenge_text(text):
    """Returns {'seed','score','name'} or None if this is not a valid Face Mario QR."""
    try:
        if not text or not text.startswith(QR_PREFIX + "|"):
            return None
        body, _, chk = text.strip().rpartition("|chk=")
        if not body or chk.strip().lower() != _checksum(body):
            return None
        fields = dict(part.split("=", 1) for part in body.split("|")[1:])
        seed, score = int(fields["seed"]), int(fields["score"])
        if not (0 <= seed <= 999999 and 0 <= score <= 9999999):
            return None
        return {"seed": seed, "score": score, "name": sanitize_name(fields.get("name", "Player"))}
    except Exception:
        return None


def qr_matrix(text):
    if qrcode is None:
        return None
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_L, border=0, box_size=1)
    qr.add_data(text)
    qr.make(fit=True)
    return qr.get_matrix()


def qr_to_surface(matrix, target=220, border=4):
    n = len(matrix) + border * 2
    px = max(3, target // n)
    surf = pygame.Surface((n * px, n * px))
    surf.fill((255, 255, 255))
    for yy, row in enumerate(matrix):
        for xx, on in enumerate(row):
            if on:
                pygame.draw.rect(surf, (0, 0, 0), ((xx + border) * px, (yy + border) * px, px, px))
    return surf


def decode_qr_file(path):
    """Read a QR from an image file (used when a PNG is dragged onto the window)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return ""
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
        return text or ""
    except Exception:
        return ""


# ------------------------------------------------------------
# VISION THREAD  (camera + face + hands, never blocks the game)
# ------------------------------------------------------------
class VisionState:
    def __init__(self):
        self.lock = threading.Lock()
        self.camera_ok = False
        self.face_found = False
        self.hand_found = False
        self.mouth_ratio = 0.0
        self.head_roll = 0.0
        self.fist = False
        self.head_rgba = None      # (bytes, w, h)
        self.preview = None        # (bytes, w, h) RGB
        self.fps = 0.0
        self.scan_enabled = False
        self.qr_text = ""


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def count_curled_fingers(landmarks):
    """Count folded fingers using two scale-independent fist cues."""
    if len(landmarks) < 21:
        return 0

    wrist = landmarks[0]
    curled = 0
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        tip_to_mcp = dist(landmarks[tip], landmarks[mcp])
        pip_to_mcp = dist(landmarks[pip], landmarks[mcp])
        tip_to_wrist = dist(landmarks[tip], wrist)
        pip_to_wrist = dist(landmarks[pip], wrist)

        # A fingertip is curled when it bends back toward the knuckle or palm.
        curled_joint = tip_to_mcp < pip_to_mcp * 1.18
        folded_toward_palm = tip_to_wrist < pip_to_wrist * 1.12
        if curled_joint or folded_toward_palm:
            curled += 1

    return curled


class VisionWorker(threading.Thread):
    def __init__(self, state):
        super().__init__(daemon=True)
        self.s = state
        self.running = True
        self.stop_event = threading.Event()
        self.cap = None
        self.fist_frames = 0
        self.open_hand_frames = 0
        self.fist_state = False

    def stop(self):
        self.running = False
        self.stop_event.set()
        if self.cap is not None:
            self.cap.release()

    def run(self):
        face = None
        hands = None
        cap = None
        try:
            ensure_model(FACE_MODEL, FACE_MODEL_URL)
            ensure_model(HAND_MODEL, HAND_MODEL_URL)
            if self.stop_event.is_set():
                return

            face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(FACE_MODEL)),
                running_mode=vision.RunningMode.VIDEO, num_faces=1,
                min_face_detection_confidence=0.45, min_tracking_confidence=0.45))
            hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45))

            cap = cv2.VideoCapture(CAMERA_INDEX)
            self.cap = cap
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            # Keep only the newest camera frame; stale buffered frames add gesture latency.
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if not cap.isOpened():
                print("Could not open camera. Keyboard controls still work.")
                return
            with self.s.lock:
                self.s.camera_ok = True

            t0 = time.monotonic()
            last_ts = -1
            qr_detector = cv2.QRCodeDetector()
            frame_no = 0
            last_t = time.monotonic()
            while self.running and not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    if self.stop_event.wait(0.01):
                        break
                    continue
                raw = frame                 # un-mirrored copy: QR codes must not be flipped
                frame = cv2.flip(frame, 1)  # mirror: your right = screen right
                frame_no += 1
                if self.s.scan_enabled and frame_no % 3 == 0:
                    try:
                        qr_text, _, _ = qr_detector.detectAndDecode(raw)
                        if qr_text:
                            with self.s.lock:
                                self.s.qr_text = qr_text
                    except Exception:
                        pass
                h, w = frame.shape[:2]
                # Run both landmark models on a smaller frame for lower latency.
                # MediaPipe returns normalized coordinates, so the same landmarks
                # map back onto the full-resolution preview and face cutout.
                tracking_frame = cv2.resize(frame, (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
                ts = int((time.monotonic() - t0) * 1000)
                if ts <= last_ts:
                    ts = last_ts + 1
                last_ts = ts
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                fr = face.detect_for_video(img, ts)
                hr = hands.detect_for_video(img, ts)

                preview = frame.copy()
                face_found = bool(fr.face_landmarks)
                mouth_ratio, head, roll = 0.0, None, 0.0
                if face_found:
                    lm = fr.face_landmarks[0]
                    face_h = dist(lm[10], lm[152]) + 1e-6
                    mouth_ratio = dist(lm[13], lm[14]) / face_h
                    # head tilt (roll) from outer eye corners, in the mirrored image
                    ea, eb = lm[33], lm[263]
                    left_eye, right_eye = (ea, eb) if ea.x < eb.x else (eb, ea)
                    roll = math.degrees(math.atan2((right_eye.y - left_eye.y) * h,
                                                   (right_eye.x - left_eye.x) * w))
                    # roll < 0: head tilted toward screen-left (your left in the mirror)
                    cv2.line(preview, (int(left_eye.x * w), int(left_eye.y * h)),
                             (int(right_eye.x * w), int(right_eye.y * h)), (0, 255, 255), 2)
                    head = self.cut_head(frame, lm, w, h)
                    pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in FACE_OVAL], np.int32)
                    cv2.polylines(preview, [pts], True, (0, 255, 0), 2)

                hand_found = bool(hr.hand_landmarks)
                fist = False
                if hand_found:
                    hl = hr.hand_landmarks[0]
                    # Combine knuckle-relative and wrist-relative checks because fist
                    # landmarks vary slightly with hand angle and camera distance.
                    curled = count_curled_fingers(hl)
                    if curled >= 3:
                        self.fist_frames += 1
                        self.open_hand_frames = 0
                        if self.fist_frames >= 1:
                            self.fist_state = True
                    else:
                        self.open_hand_frames += 1
                        self.fist_frames = 0
                        if self.open_hand_frames >= 2:
                            self.fist_state = False
                    fist = self.fist_state
                    for p in hl:
                        cv2.circle(preview, (int(p.x * w), int(p.y * h)), 3,
                                   (0, 0, 255) if fist else (255, 200, 0), -1)
                else:
                    self.fist_frames = 0
                    self.open_hand_frames += 1
                    if self.open_hand_frames >= 2:
                        self.fist_state = False
                    fist = self.fist_state

                small = cv2.resize(preview, (224, 168))
                small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                now = time.monotonic()
                fps = 1.0 / max(now - last_t, 1e-3)
                last_t = now
                with self.s.lock:
                    self.s.face_found = face_found
                    self.s.mouth_ratio = mouth_ratio
                    if face_found:
                        self.s.head_roll = self.s.head_roll * 0.5 + roll * 0.5  # smoothing
                    self.s.hand_found = hand_found
                    self.s.fist = fist
                    if head is not None:
                        self.s.head_rgba = head
                    self.s.preview = (small.tobytes(), 224, 168)
                    self.s.fps = self.s.fps * 0.9 + fps * 0.1
        except Exception as error:
            print(f"Camera tracking stopped: {error}")
        finally:
            self.running = False
            with self.s.lock:
                self.s.camera_ok = False
            if cap is not None:
                cap.release()
            self.cap = None
            for tracker in (face, hands):
                if tracker is not None:
                    try:
                        tracker.close()
                    except Exception as error:
                        print(f"Could not close MediaPipe tracker: {error}")

    @staticmethod
    def cut_head(frame, lm, w, h):
        pts = np.array([(lm[i].x * w, lm[i].y * h) for i in FACE_OVAL], np.float32)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        pad = 0.08 * (x1 - x0)
        x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad * 2))
        x1, y1 = int(min(w, x1 + pad)), int(min(h, y1 + pad))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        crop = frame[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], np.uint8)
        local = (pts - [x0, y0]).astype(np.int32)
        hull = cv2.convexHull(local)
        cv2.fillConvexPoly(mask, hull, 255)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2RGBA)
        rgba[:, :, 3] = mask
        ch, cw = rgba.shape[:2]
        scale = HEAD_SIZE / max(ch, cw)
        nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
        rgba = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)
        return (rgba.tobytes(), nw, nh)


# ------------------------------------------------------------
# GESTURE INPUT  (turns raw vision data into game actions)
# ------------------------------------------------------------
class GestureInput:
    def __init__(self, state):
        self.s = state
        self.calib_samples = []
        self.roll_samples = []
        self.roll_base = 0.0
        self.tilt = 0.0
        self.calibrating = True
        self.calib_start = time.monotonic()
        self.threshold = MOUTH_MIN_THRESHOLD + 0.02
        self.mouth_open = False
        self.prev_mouth = False
        self.prev_fist = False
        self.jump_pressed = False   # rising edge this frame
        self.jump_held = False
        self.punch_pressed = False
        self.move = 0
        self.speed = 0.0
        self._smooth_tilt = 0.0
        self._smooth_speed = 0.0
        self._last_update = time.monotonic()
        self.head_surface = None
        self.preview_surface = None
        self._head_bytes = None

    def recalibrate(self):
        self.calib_samples = []
        self.roll_samples = []
        self.calibrating = True
        self.calib_start = time.monotonic()
        self.prev_mouth = False
        self.prev_fist = False
        self.mouth_open = False
        self.move = 0
        self.speed = 0.0

    def update(self):
        with self.s.lock:
            face, ratio = self.s.face_found, self.s.mouth_ratio
            hand, fist, roll = self.s.hand_found, self.s.fist, self.s.head_roll
            head, prev = self.s.head_rgba, self.s.preview

        if head is not None and head[0] is not self._head_bytes:
            self._head_bytes = head[0]
            self.head_surface = pygame.image.frombuffer(head[0], (head[1], head[2]), "RGBA").convert_alpha()
        if prev is not None:
            self.preview_surface = pygame.image.frombuffer(prev[0], (prev[1], prev[2]), "RGB")

        if self.calibrating:
            if face:
                self.calib_samples.append(ratio)
                self.roll_samples.append(roll)
            if time.monotonic() - self.calib_start > 2.0 and len(self.calib_samples) >= 10:
                base = float(np.median(self.calib_samples))
                self.threshold = max(MOUTH_MIN_THRESHOLD, base + MOUTH_EXTRA)
                self.roll_base = float(np.median(self.roll_samples))
                self.calibrating = False

        if face and not self.calibrating:
            if self.mouth_open:
                self.mouth_open = ratio > self.threshold * 0.75   # hysteresis
            else:
                self.mouth_open = ratio > self.threshold
        else:
            self.mouth_open = False

        self.jump_pressed = self.mouth_open and not self.prev_mouth
        self.jump_held = self.mouth_open
        self.prev_mouth = self.mouth_open

        self.punch_pressed = fist and not self.prev_fist
        self.prev_fist = fist

        # Smooth the face roll without adding a long confirmation delay. The
        # hysteresis band prevents a neutral head from flickering left/right.
        now = time.monotonic()
        dt = min(0.05, max(0.001, now - self._last_update))
        self._last_update = now
        raw_tilt = roll - self.roll_base if face and not self.calibrating else 0.0
        alpha = 1.0 - math.exp(-dt * 24.0)
        self._smooth_tilt += (raw_tilt - self._smooth_tilt) * alpha
        self.tilt = self._smooth_tilt
        limit = TILT_RELEASE if self.move != 0 else TILT_DEADZONE
        if abs(self.tilt) < limit or (self.move != 0 and self.tilt * self.move < TILT_RELEASE):
            self.move = 0
        else:
            self.move = -1 if self.tilt < 0 else 1
        target_speed = 0.0
        if self.move:
            k = (abs(self.tilt) - TILT_RELEASE) / max(1.0, TILT_FULL - TILT_RELEASE)
            target_speed = max(0.42, min(1.0, k))
        speed_alpha = 1.0 - math.exp(-dt * 16.0)
        self._smooth_speed += (target_speed - self._smooth_speed) * speed_alpha
        self.speed = self._smooth_speed
        self.hand, self.face, self.fist, self.ratio = hand, face, fist, ratio


# ------------------------------------------------------------
# LEVEL
# ------------------------------------------------------------
class Level:
    def __init__(self, seed=3, length=230):
        rng = random.Random(seed)
        self.length = length
        self.tiles = {}   # (cx, cy) -> 'ground' | 'brick' | 'q' | 'used' | 'pipe'
        self.coins = []
        self.power_boxes = []      # (cx, cy) of gold ? boxes holding a power-up
        self.enemy_spawns = []
        x = 0
        gap_cooldown = 0
        while x < length:
            if gap_cooldown:
                gap_cooldown -= 1
            elif 18 < x < length - 20 and rng.random() < 0.07:
                x += rng.randint(1, 2)
                gap_cooldown = 2
                continue
            self.tiles[(x, ROWS - 1)] = "ground"
            self.tiles[(x, ROWS - 2)] = "ground"
            x += 1

        x = 14
        while x < length - 20:
            kind = rng.random()
            if kind < 0.35:          # floating platform with ? block and coins
                y = ROWS - 5
                width = rng.randint(3, 6)
                for i in range(width):
                    self.tiles[(x + i, y)] = "q" if i == width // 2 else "brick"
                if rng.random() < 0.78:      # more ? blocks reward a skill or power-up
                    self.power_boxes.append((x + width // 2, y))
                for i in range(width):
                    self.coins.append(pygame.Rect((x + i) * TILE + 14, (y - 1) * TILE + 10, 20, 28))
            elif kind < 0.55 and (x, ROWS - 2) in self.tiles and (x + 1, ROWS - 2) in self.tiles:
                hgt = rng.randint(1, 2)  # pipe
                for i in range(2):
                    for j in range(hgt):
                        self.tiles[(x + i, ROWS - 3 - j)] = "pipe"
            elif kind < 0.7:         # staircase
                if all((x + i, ROWS - 2) in self.tiles for i in range(2)):
                    for i in range(2):
                        for j in range(i + 1):
                            self.tiles[(x + i, ROWS - 3 - j)] = "brick"
            x += rng.randint(7, 12)

        for cx in range(20, length - 15, 1):
            if (cx, ROWS - 2) in self.tiles and (cx, ROWS - 3) not in self.tiles and rng.random() < 0.30:
                r = rng.random()
                if r < 0.42:
                    kind = "basic"
                elif r < 0.68:
                    kind = "punch"
                elif r < 0.86:
                    kind = "runner"
                else:
                    kind = "brawler"
                _, eh = {"basic": (0, 40), "punch": (0, 58), "runner": (0, 54), "brawler": (0, 62)}[kind]
                self.enemy_spawns.append((cx * TILE, (ROWS - 3) * TILE + 8))
        # one boss near the end of the course, guarding the flag
        bcx = length - 20
        if (bcx, ROWS - 2) in self.tiles:
            self.enemy_spawns.append((bcx * TILE, (ROWS - 3) * TILE - 52))

        # Optional hazards are seeded with the level, so QR challenge courses
        # remain deterministic. Keep them away from the start, finish and gaps.
        self.obstacles = []
        cx = 30
        while cx < length - 22:
            enemy_clear = all(abs(spawn_x - cx * TILE) > 88 for spawn_x, _ in self.enemy_spawns)
            if ((cx, ROWS - 2) in self.tiles and
                    (cx + 1, ROWS - 2) in self.tiles and
                    (cx, ROWS - 3) not in self.tiles and enemy_clear and rng.random() < 0.68):
                kind = rng.choices(
                    ["spikes", "spinner", "mover", "falling"],
                    weights=[4, 3, 2, 1], k=1
                )[0]
                self.obstacles.append(Obstacle(cx * TILE + 7, (ROWS - 2) * TILE, kind,
                                               phase=rng.random() * math.tau))
            cx += rng.randint(24, 34)

        self.flag_x = (length - 8) * TILE
        for cx in range(length - 12, length):
            self.tiles[(cx, ROWS - 1)] = "ground"
            self.tiles[(cx, ROWS - 2)] = "ground"

    def solid(self, cx, cy):
        return (cx, cy) in self.tiles

    def rects_near(self, rect):
        x0, x1 = rect.left // TILE - 1, rect.right // TILE + 1
        y0, y1 = rect.top // TILE - 1, rect.bottom // TILE + 1
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                if (cx, cy) in self.tiles:
                    yield (cx, cy), pygame.Rect(cx * TILE, cy * TILE, TILE, TILE)


def move_and_collide(body, level, dt):
    """Axis-separated tile collision. body needs x,y,vx,vy,w,h. Returns (hit_wall, on_ground, head_tiles)."""
    hit_wall, on_ground, head_hits = False, False, []
    body.x += body.vx * dt
    r = body.rect()
    for _, t in level.rects_near(r):
        if r.colliderect(t):
            if body.vx > 0:
                body.x = t.left - body.w
            elif body.vx < 0:
                body.x = t.right
            body.vx = 0
            hit_wall = True
            r = body.rect()
    body.y += body.vy * dt
    r = body.rect()
    for key, t in level.rects_near(r):
        if r.colliderect(t):
            if body.vy > 0:
                body.y = t.top - body.h
                on_ground = True
            elif body.vy < 0:
                body.y = t.bottom
                head_hits.append(key)
            body.vy = 0
            r = body.rect()
    return hit_wall, on_ground, head_hits


# ------------------------------------------------------------
# ENTITIES
# ------------------------------------------------------------
class Particle:
    def __init__(self, x, y, color, vx=None, vy=None, life=0.6, size=5):
        self.x, self.y = x, y
        self.vx = vx if vx is not None else random.uniform(-200, 200)
        self.vy = vy if vy is not None else random.uniform(-450, -150)
        self.life, self.max_life, self.color, self.size = life, life, color, size

    def update(self, dt):
        self.vy += GRAVITY * 0.6 * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt


class FloatText:
    def __init__(self, x, y, text):
        self.x, self.y, self.text, self.life = x, y, text, 0.8


class PowerUp:
    """A power-up sitting on the ground, waiting to be picked up."""
    W, H = 40, 40

    def __init__(self, x, y, kind):
        self.x, self.y = float(x), float(y)
        self.kind = kind
        self.vy = -240.0
        self.timer = 0.0

    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.W, self.H)

    def update(self, dt, level):
        self.timer += dt
        self.vy = min(self.vy + GRAVITY * dt, MAX_FALL)
        y0 = self.y
        self.y += self.vy * dt
        r = self.rect()
        for _, t in level.rects_near(r):
            if r.colliderect(t):
                if self.vy > 0:
                    self.y = t.top - self.H
                    self.vy = 0
                r = self.rect()

    def draw(self, surf, cam):
        x, y = int(self.x - cam), int(self.y)
        bob = int(math.sin(self.timer * 5) * 3)
        y += bob
        c = {"fire": (240, 80, 40), "wizard": (140, 80, 220), "shield": (60, 180, 240),
             "superjump": (90, 210, 90), "star": (255, 220, 60)}[self.kind]
        pygame.draw.circle(surf, (255, 255, 255), (x + 20, y + 20), 19)
        pygame.draw.circle(surf, c, (x + 20, y + 20), 15)
        if self.kind == "fire":
            for i in range(5):
                a = i * 1.256 + self.timer * 3
                pygame.draw.circle(surf, (255, 220, 120),
                                   (int(x + 20 + math.cos(a) * 7), int(y + 20 + math.sin(a) * 7)), 3)
        elif self.kind == "wizard":
            pygame.draw.polygon(surf, (255, 255, 255), [(x + 20, y + 8), (x + 30, y + 32), (x + 10, y + 32)])
        elif self.kind == "shield":
            pygame.draw.arc(surf, (255, 255, 255), (x + 10, y + 10, 20, 20), 0.6, 5.7, 3)
        elif self.kind == "superjump":
            pygame.draw.polygon(surf, (255, 255, 255), [(x + 20, y + 7), (x + 28, y + 20), (x + 12, y + 20)])
            pygame.draw.polygon(surf, (255, 255, 255), [(x + 20, y + 16), (x + 28, y + 30), (x + 12, y + 30)])
        else:
            pygame.draw.polygon(surf, (255, 255, 255),
                                [(x + 20, y + 5), (x + 25, y + 16), (x + 35, y + 20), (x + 25, y + 24),
                                 (x + 20, y + 35), (x + 15, y + 24), (x + 5, y + 20), (x + 15, y + 16)])



class Obstacle:
    """Small, readable hazards with deterministic movement and fair telegraphs."""
    def __init__(self, x, ground_y, kind, phase=0.0):
        self.kind = kind
        self.base_x = float(x)
        self.base_y = float(ground_y)
        self.x = float(x)
        self.y = float(90 if kind == "falling" else ground_y - (20 if kind == "spikes" else 36))
        self.phase = phase
        self.timer = 0.0
        self.warning = 0.0
        self.cooldown = 0.0
        self.vy = 0.0
        self.falling = False
        self.destroyed = False
        self.w, self.h = {
            "spikes": (36, 20), "spinner": (36, 36),
            "mover": (48, 28), "falling": (34, 36)
        }[kind]

    def rect(self):
        if self.kind == "spikes":
            return pygame.Rect(int(self.x + 3), int(self.y + 8), self.w - 6, self.h - 8)
        if self.kind == "falling" and not self.falling:
            return pygame.Rect(0, 0, 0, 0)
        return pygame.Rect(int(self.x + 2), int(self.y + 2), self.w - 4, self.h - 4)

    def update(self, dt, player):
        if self.destroyed:
            return
        self.timer += dt
        if self.kind == "spinner":
            self.x = self.base_x + math.sin(self.timer * 1.7 + self.phase) * 25
        elif self.kind == "mover":
            self.x = self.base_x + math.sin(self.timer * 1.15 + self.phase) * 43
        elif self.kind == "falling":
            self.cooldown = max(0.0, self.cooldown - dt)
            if not self.falling and self.cooldown <= 0:
                near = abs(player.rect().centerx - self.base_x) < 112
                below = player.rect().centery > self.y + 20
                if near and below:
                    self.warning += dt
                    if self.warning >= 0.42:
                        self.falling = True
                        self.vy = 80.0
                else:
                    self.warning = max(0.0, self.warning - dt * 2.5)
            if self.falling:
                self.vy = min(760.0, self.vy + 1850.0 * dt)
                self.y += self.vy * dt
                if self.y + self.h >= self.base_y:
                    self.y = self.base_y - self.h
                    self.falling = False
                    self.y = 90.0
                    self.warning = 0.0
                    self.cooldown = 1.8

    def draw(self, surf, cam, t):
        if self.destroyed:
            return
        x, y = int(self.x - cam), int(self.y)
        if self.kind == "spikes":
            for i in range(3):
                left = x + i * 12
                pygame.draw.polygon(surf, (224, 75, 83),
                                    [(left, y + self.h), (left + 6, y), (left + 12, y + self.h)])
                pygame.draw.line(surf, (255, 180, 165), (left + 6, y + 3),
                                 (left + 6, y + self.h - 2), 2)
        elif self.kind == "spinner":
            cx, cy = x + self.w // 2, y + self.h // 2
            angle = self.timer * 7.0
            for i in range(4):
                a = angle + i * math.pi / 2
                end = (int(cx + math.cos(a) * 18), int(cy + math.sin(a) * 18))
                pygame.draw.line(surf, (220, 230, 239), (cx, cy), end, 7)
                pygame.draw.circle(surf, (255, 120, 90), end, 4)
            pygame.draw.circle(surf, (105, 122, 148), (cx, cy), 8)
            pygame.draw.circle(surf, (245, 245, 255), (cx, cy), 3)
        elif self.kind == "mover":
            r = pygame.Rect(x, y + 4, self.w, self.h - 4)
            pygame.draw.rect(surf, (74, 92, 120), r, border_radius=5)
            pygame.draw.rect(surf, (178, 205, 222), r, 2, border_radius=5)
            pygame.draw.line(surf, (250, 185, 91), (x + 8, y + 9), (x + self.w - 8, y + 9), 3)
            pygame.draw.circle(surf, (245, 245, 255), (x + 12, y + 18), 3)
            pygame.draw.circle(surf, (245, 245, 255), (x + self.w - 12, y + 18), 3)
        else:
            if not self.falling:
                if self.warning > 0:
                    pygame.draw.circle(surf, (255, 95, 75),
                                       (int(self.base_x - cam), int(self.base_y - 8)), 5)
                    pygame.draw.circle(surf, (255, 190, 130),
                                       (int(self.base_x - cam), int(self.base_y - 8)), 11, 2)
                return
            pygame.draw.polygon(surf, (120, 116, 112),
                                [(x + 4, y + 8), (x + 13, y), (x + 29, y + 4),
                                 (x + self.w, y + 22), (x + 25, y + self.h),
                                 (x + 7, y + 29)])
            pygame.draw.line(surf, (205, 197, 180), (x + 13, y + 6), (x + 24, y + 14), 2)


class Projectile:
    """Fireball (burns one enemy) or wizard shot (clears the row)."""

    def __init__(self, x, y, direction, kind):
        self.x, self.y = float(x), float(y)
        self.dir = direction
        self.kind = kind
        self.dead = False
        self.t = 0.0
        self.w = self.h = 18 if kind == "fire" else 22

    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.w, self.h)

    def update(self, dt, level):
        self.t += dt
        self.x += self.dir * (FIREBALL_SPEED if self.kind == "fire" else WIZARD_SPEED) * dt
        self.y += math.sin(self.t * 12) * 12 * dt
        r = self.rect()
        for _, t in level.rects_near(r):
            if r.colliderect(t):
                self.dead = True
                return
        if self.t > 2.2:
            self.dead = True

    def draw(self, surf, cam):
        x, y = int(self.x - cam), int(self.y)
        cx, cy = x + self.w // 2, y + self.h // 2
        halo(surf,(cx,cy),self.kind,26)
        for i in range(1,7):
            d = min(self.t*500, i*6)
            ty = cy + math.sin(self.t*23-i*.6)*i*.6
            pygame.draw.circle(surf, PALETTE[self.kind], (cx-self.dir*d,ty), max(1,6-i))
        if self.kind == "fire":
            pygame.draw.circle(surf, (255, 140, 40), (cx, cy), 9)
            pygame.draw.circle(surf, (255, 240, 150), (cx, cy), 5)
            pygame.draw.circle(surf, (255, 90, 20), (cx - self.dir * 8, cy), 6)
            for i in range(4):
                pygame.draw.circle(surf, (255, 180, 60),
                                   (int(cx - self.dir * (10 + i * 4)), int(cy + math.sin(self.t * 20 + i) * 4)), 3)
        else:
            pygame.draw.circle(surf, (200, 160, 255), (cx, cy), 11, 3)
            pygame.draw.circle(surf, (255, 255, 255), (cx, cy), 5)
            for i in range(6):
                a = i * 1.047 + self.t * 8
                pygame.draw.circle(surf, (170, 120, 255),
                                   (int(cx + math.cos(a) * 13), int(cy + math.sin(a) * 13)), 3)


class Enemy:
    def __init__(self, x, y, kind="basic"):
        self.kind = kind
        sizes = {"basic": (40, 40), "punch": (46, 58), "runner": (44, 54),
                 "brawler": (54, 62), "boss": (86, 92)}
        hp = {"basic": 1, "punch": 1, "runner": 1, "brawler": 2, "boss": 4}
        speed = {"basic": 80.0, "punch": 95.0, "runner": 165.0, "brawler": 70.0, "boss": 50.0}
        self.w, self.h = sizes[kind]
        self.hp = hp[kind]
        self.max_hp = self.hp
        self.display_hp = float(self.hp)
        self.speed = speed[kind]
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = -self.speed, 0.0
        self.alive = True
        self.dead_timer = 0.0
        self.squashed = False
        self.anim = random.random() * 10
        self.active = False
        self.hurt_flash = 0.0

    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.w, self.h)

    def update(self, dt, level):
        self.anim += dt
        self.display_hp += (self.hp - self.display_hp) * (1 - math.exp(-dt * 10))
        self.hurt_flash = max(0.0, self.hurt_flash - dt)
        if not self.alive:
            self.dead_timer += dt
            if not self.squashed:
                self.vy += GRAVITY * dt
                self.x += self.vx * dt
                self.y += self.vy * dt
            return
        self.vy = min(self.vy + GRAVITY * dt, MAX_FALL)
        old_vx = self.vx
        hit_wall, on_ground, _ = move_and_collide(self, level, dt)
        if self.vx == 0:
            self.vx = old_vx
        if hit_wall:
            self.vx = -old_vx
        elif on_ground:
            ahead = self.x + (self.w + 2 if self.vx > 0 else -2)
            if not level.solid(int(ahead // TILE), int((self.y + self.h + 4) // TILE)):
                self.vx = -self.vx
        if self.y > SCREEN_H + 200:
            self.alive = False
            self.dead_timer = 99

    def damage(self, direction=1, squash=False, amount=1):
        """Returns True when this hit finishes the enemy off."""
        self.hp -= max(1, int(amount))
        self.hurt_flash = 0.18
        if self.hp > 0:
            self.vx = 120 * direction
            return False
        self.kill(squash, direction)
        return True

    def kill(self, squash, direction=1):
        self.alive = False
        self.squashed = squash
        if not squash:
            self.vx = 260 * direction
            self.vy = -520

    def draw(self, surf, cam, sprites=None, t=0.0):
        x, y = int(self.x - cam), int(self.y)
        if self.hurt_flash > 0:
            x += int(math.sin(self.hurt_flash * 80) * self.hurt_flash * 28)
        if self.squashed and self.kind != "basic":
            pygame.draw.ellipse(surf, (133, 82, 66), (x, y+self.h-12, self.w, 12))
            return
        if sprites and self.kind in sprites and not self.squashed:
            img = sprites[self.kind]
            bob = int(math.sin(self.anim * 9) * 2)
            r = img.get_rect(midbottom=(x + self.w // 2, y + self.h + bob))
            if self.alive and self.vx > 0:
                img = pygame.transform.flip(img, True, False)
            surf.blit(img, r)
            if self.max_hp > 1:
                self.draw_hp(surf, x, y)
            return
        if self.kind in ("punch", "runner", "brawler", "boss"):
            self.draw_kind(surf, x, y)
            if self.max_hp > 1:
                self.draw_hp(surf, x, y)
            return
        if self.squashed:
            pygame.draw.ellipse(surf, (120, 60, 20), (x, y + 28, self.w, 12))
            return
        step = math.sin(self.anim * 12) * 4 if self.alive else 0
        pygame.draw.ellipse(surf, (40, 20, 10), (x - 2 + step, y + 30, 18, 10))
        pygame.draw.ellipse(surf, (40, 20, 10), (x + 24 - step, y + 30, 18, 10))
        pygame.draw.ellipse(surf, (150, 75, 30), (x, y, self.w, 34))
        pygame.draw.rect(surf, (230, 200, 160), (x + 10, y + 22, 20, 10), border_radius=4)
        for ex in (x + 11, x + 25):
            pygame.draw.ellipse(surf, (255, 255, 255), (ex, y + 8, 8, 12))
            pygame.draw.ellipse(surf, (0, 0, 0), (ex + 2, y + 12, 4, 7))
        pygame.draw.line(surf, (0, 0, 0), (x + 8, y + 6), (x + 18, y + 10), 3)
        pygame.draw.line(surf, (0, 0, 0), (x + 32, y + 6), (x + 22, y + 10), 3)
        if self.max_hp > 1:
            self.draw_hp(surf, x, y)

    def draw_kind(self, surf, x, y):
        """Drawn fallback art for each enemy type (used when no sprite file exists)."""
        w, h = self.w, self.h
        step = math.sin(self.anim * 12) * 4 if self.alive else 0
        if self.kind == "punch":
            pygame.draw.ellipse(surf, (40, 20, 10), (x + 2 + step, y + h - 10, 16, 10))
            pygame.draw.ellipse(surf, (40, 20, 10), (x + w - 18 - step, y + h - 10, 16, 10))
            pygame.draw.ellipse(surf, (90, 50, 30), (x + 2, y, w - 4, h - 16))
            pygame.draw.circle(surf, (240, 150, 120), (x + 4, y + 16), 9)
            pygame.draw.circle(surf, (240, 150, 120), (x + w - 4, y + 16), 9)
            pygame.draw.ellipse(surf, (240, 220, 200), (x + 8, y + 8, w - 16, 18))
            pygame.draw.circle(surf, (30, 30, 30), (x + 15, y + 16), 4)
            pygame.draw.circle(surf, (30, 30, 30), (x + w - 15, y + 16), 4)
            pygame.draw.circle(surf, (200, 40, 40), (x + 15, y + 16), 2)
            pygame.draw.circle(surf, (200, 40, 40), (x + w - 15, y + 16), 2)
        elif self.kind == "runner":
            pygame.draw.ellipse(surf, (40, 20, 10), (x + 4 + step, y + h - 10, 14, 9))
            pygame.draw.ellipse(surf, (40, 20, 10), (x + w - 18 - step, y + h - 10, 14, 9))
            pygame.draw.ellipse(surf, (230, 90, 60), (x + 6, y + 4, w - 12, h - 14))
            pygame.draw.ellipse(surf, (255, 190, 170), (x + 10, y + 12, w - 20, 16))
            pygame.draw.circle(surf, (30, 30, 30), (x + 16, y + 20), 4)
            pygame.draw.circle(surf, (30, 30, 30), (x + w - 16, y + 20), 4)
            pygame.draw.ellipse(surf, (140, 20, 20), (x + 12, y + h - 12, w - 24, 10))
        elif self.kind == "brawler":
            pygame.draw.ellipse(surf, (40, 20, 10), (x + 2 + step, y + h - 10, 18, 10))
            pygame.draw.ellipse(surf, (40, 20, 10), (x + w - 20 - step, y + h - 10, 18, 10))
            pygame.draw.circle(surf, (230, 100, 120), (x + w // 2, y + 24), 22)
            pygame.draw.circle(surf, (255, 200, 180), (x + w // 2, y + 20), 15)
            pygame.draw.circle(surf, (220, 60, 90), (x + 6, y + 30), 11)
            pygame.draw.circle(surf, (220, 60, 90), (x + w - 6, y + 30), 11)
            pygame.draw.circle(surf, (255, 190, 190), (x + 6, y + 27), 5)
            pygame.draw.circle(surf, (255, 190, 190), (x + w - 6, y + 27), 5)
            pygame.draw.circle(surf, (40, 30, 30), (x + w // 2 - 6, y + 18), 4)
            pygame.draw.circle(surf, (40, 30, 30), (x + w // 2 + 6, y + 18), 4)
        else:  # boss
            pygame.draw.ellipse(surf, (40, 20, 10), (x + 4 + step, y + h - 12, 24, 12))
            pygame.draw.ellipse(surf, (40, 20, 10), (x + w - 28 - step, y + h - 12, 24, 12))
            pygame.draw.rect(surf, (215, 200, 200), (x + 6, y + 16, w - 12, h - 22), border_radius=8)
            for i in range(5):
                px_ = x + 8 + i * 18
                pygame.draw.rect(surf, (120, 120, 120), (px_, y + 20 + (i % 2) * 12, 6, 6))
            pygame.draw.circle(surf, (255, 255, 255), (x + 18, y + 26), 12)
            pygame.draw.circle(surf, (255, 255, 255), (x + w - 18, y + 26), 12)
            pygame.draw.circle(surf, (30, 30, 30), (x + 18, y + 28), 6)
            pygame.draw.circle(surf, (30, 30, 30), (x + w - 18, y + 28), 6)
            pygame.draw.ellipse(surf, (255, 140, 120), (x + 14, y + 30, w - 28, 22))
            pygame.draw.ellipse(surf, (120, 20, 20), (x + 24, y + 38, w - 48, 12))
            pygame.draw.circle(surf, (75, 180, 235), (x + 24, y + 24), 8, 3)
            pygame.draw.circle(surf, (75, 180, 235), (x + w - 24, y + 24), 8, 3)

    def draw_hp(self, surf, x, y):
        w = self.w
        pygame.draw.rect(surf, (0, 0, 0), (x, y - 10, w, 6))
        pygame.draw.rect(surf, (240, 60, 60), (x + 1, y - 9, int((w - 2) * self.display_hp / self.max_hp), 4))


class Player:
    def __init__(self, x, y):
        self.w, self.h = 34, 62
        self.reset(x, y)

    def reset(self, x, y):
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = 0.0, 0.0
        self.on_ground = False
        self.facing = 1
        self.walk_phase = 0.0
        self.coyote = 0.0
        self.jump_buffer = 0.0
        self.punch_timer = 0.0
        self.punch_cd = 0.0
        self.punch_arm = 1
        self.invincible = 0.0
        self.dead = False
        self.jumping = False
        self.star_mode = False
        self.stride = self.landing = 0.
        self.cast_kind = None
        self.punch_started = False
        self.punch_hit_targets = set()
        self.form = None
        self.transform_flash = 0.0
        self.transform_time = 0.0

    def transform(self, kind):
        self.form = kind
        self.transform_flash = 0.72
        self.transform_time = 0.0

    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.w, self.h)

    @property
    def punch_ready(self):
        return min(1., max(0., 1-self.punch_cd/PUNCH_COOLDOWN))

    def punch_rect(self):
        if self.punch_timer <= 0:
            return None
        if self.facing > 0:
            return pygame.Rect(int(self.x + self.w - 4), int(self.y + 14), PUNCH_RANGE, 30)
        return pygame.Rect(int(self.x - PUNCH_RANGE + 4), int(self.y + 14), PUNCH_RANGE, 30)

    def update(
        self, dt, level, move, jump_pressed, jump_held, punch_pressed, sounds,
        speed=1.0, super_jump=False
    ):
        if move:
            self.facing = move
            top = WALK_SPEED * speed
            self.vx += move * ACCEL * dt
            if abs(self.vx) > top:
                self.vx = max(-top, min(top, self.vx - move * FRICTION * dt)) if self.vx * move > 0 else self.vx
        else:
            if self.vx > 0:
                self.vx = max(0, self.vx - FRICTION * dt)
            elif self.vx < 0:
                self.vx = min(0, self.vx + FRICTION * dt)

        self.coyote = COYOTE_TIME if self.on_ground else self.coyote - dt
        self.jump_buffer = JUMP_BUFFER if jump_pressed else self.jump_buffer - dt
        self.just_jumped = self.jump_buffer > 0 and self.coyote > 0
        if self.just_jumped:
            self.vy = -SUPER_JUMP_VEL if super_jump else -JUMP_VEL
            self.jump_buffer = self.coyote = 0
            self.jumping = True
            sounds.play("jump")
        if self.jumping and not jump_held and self.vy < 0:
            self.vy *= JUMP_CUT
            self.jumping = False

        self.punch_cd -= dt
        self.punch_timer = max(0.0, self.punch_timer - dt)
        self.punch_started = False
        self.transform_flash = max(0.0, self.transform_flash - dt)
        self.transform_time += dt
        if punch_pressed and self.punch_cd <= 0:
            self.punch_timer = PUNCH_TIME
            self.punch_cd = PUNCH_COOLDOWN
            self.punch_arm *= -1
            self.punch_started = True
            self.punch_hit_targets.clear()
            sounds.play("punch")

        self.vy = min(self.vy + GRAVITY * dt, MAX_FALL)
        was_grounded = self.on_ground
        _, self.on_ground, head_hits = move_and_collide(self, level, dt)
        self.landing = max(0., self.landing - dt * 6)
        if self.on_ground and not was_grounded:
            self.landing = 1.
        self.stride += (min(1., abs(self.vx)/WALK_SPEED) - self.stride) * (1 - math.exp(-dt*14))
        if self.on_ground:
            self.jumping = False
        if self.x < 0:
            self.x, self.vx = 0, 0
        if abs(self.vx) > 10 and self.on_ground:
            self.walk_phase += abs(self.vx) * dt * 0.045
        else:
            self.walk_phase %= math.tau
        self.invincible -= dt
        return head_hits

    def draw(self, surf, cam, head_surface, t, victory=False, power_kind=None):
        if self.invincible > 0 and int(t * 20) % 2 == 0:
            return
        star = self.star_mode
        x, y = int(self.x - cam), int(self.y)
        if victory:
            y -= int(10*abs(math.sin(t*5)))
        cx = x + self.w // 2
        f = self.facing
        swing = math.sin(self.walk_phase) * self.stride if self.on_ground else min(1., max(-1., self.vy / JUMP_VEL))
        bob = math.sin(t*3)*1.25*(1-self.stride) if self.on_ground else 0
        y += round(bob - abs(swing)*2 + self.landing*4)
        cx += round(self.vx/WALK_SPEED*3)
        if self.dead:
            cx += round(math.sin(t*15)*4)
        hip_y = y + 46
        leg_len = 16
        for side in (1, -1):
            ang = swing * side if self.on_ground else ((0.6 - swing*.3) if side == 1 else (-0.3 + swing*.5))
            fx = cx + side * 5 + math.sin(ang) * leg_len * f
            fy = hip_y + math.cos(ang) * leg_len
            pygame.draw.line(surf, (30, 60, 200), (cx + side * 5, hip_y), (fx, fy), 9)
            pygame.draw.ellipse(surf, (90, 50, 20), (fx - 8 + 3 * f, fy - 3, 16, 8))
        form_colors = {
            "fire": (246, 104, 57), "wizard": (164, 116, 231),
            "shield": (73, 177, 226), "superjump": (89, 194, 126),
            "star": (255, 220, 60)
        }
        body = form_colors.get(power_kind, (255, 220, 60) if star else (210, 30, 30))
        if power_kind:
            halo(surf, (cx, y + 33), power_kind, 30)
        if self.transform_flash > 0:
            pulse = int(26 + 18 * (self.transform_flash / .72))
            pygame.draw.circle(surf, (255, 255, 235), (cx, y + 31), pulse, 2)
        pygame.draw.rect(surf, body, (x + 3, y + 22, self.w - 6, 20), border_radius=6)
        pygame.draw.rect(surf, (30, 60, 200), (x + 5, y + 32, self.w - 10, 16), border_radius=4)
        pygame.draw.circle(surf, (255, 220, 0), (x + 11, y + 35), 3)
        pygame.draw.circle(surf, (255, 220, 0), (x + self.w - 11, y + 35), 3)

        shoulder = (cx, y + 27)
        punching = self.punch_timer > 0
        ext = 0
        if punching:
            p = 1 - self.punch_timer / PUNCH_TIME
            ext = -0.20 * math.sin(p/.14*math.pi) if p < .14 else math.sin((p-.14)/.86*math.pi)**.7
        back_ang = -swing * 0.8
        bx = shoulder[0] - f * 4 + math.sin(back_ang) * 14 * f
        by = shoulder[1] + math.cos(back_ang) * 14
        if victory or self.dead:
            bx, by = shoulder[0]-f*19, shoulder[1]-12
        pygame.draw.line(surf, body, shoulder, (bx, by), 7)
        pygame.draw.circle(surf, (255, 255, 255), (int(bx), int(by)), 6)
        if punching:
            hx = shoulder[0] + f * (10 + ext * 34)
            hy = shoulder[1] - 2 - (8 * ext if self.cast_kind else 0)
            if self.cast_kind:
                halo(surf, (hx,hy), self.cast_kind, 24)
                pygame.draw.circle(surf, PALETTE[self.cast_kind], (hx,hy), 12 + int(3*ext), 2)
            pygame.draw.line(surf, body, shoulder, (hx, hy), 8)
            pygame.draw.circle(surf, (255, 255, 255), (int(hx), int(hy)), 10)
            pygame.draw.circle(surf, (200, 200, 200), (int(hx), int(hy)), 10, 2)
            if ext > 0.7:
                for i in range(3):
                    lx = hx + f * 14
                    pygame.draw.line(surf, (255, 240, 120), (lx, hy - 8 + i * 8), (lx + f * 12, hy - 10 + i * 10), 2)
        else:
            fa = swing * 0.8
            fx2 = shoulder[0] + f * 4 + math.sin(fa) * 14 * f
            fy2 = shoulder[1] + math.cos(fa) * 14
            if victory or self.dead:
                fx2, fy2 = shoulder[0]+f*22, shoulder[1]-16
            pygame.draw.line(surf, body, shoulder, (fx2, fy2), 7)
            pygame.draw.circle(surf, (255, 255, 255), (int(fx2), int(fy2)), 6)

        head_cx, head_cy = cx, y + 4
        if head_surface is not None:
            bob = int(abs(math.sin(self.walk_phase)) * 2)
            r = head_surface.get_rect(center=(head_cx, head_cy - bob))
            surf.blit(head_surface, r)
            pygame.draw.ellipse(surf, body, (head_cx - 26, r.top - 8, 52, 16))
            pygame.draw.rect(surf, body, (head_cx - 18, r.top - 16, 36, 12), border_radius=8)
            pygame.draw.circle(surf, (255, 255, 255), (head_cx, r.top - 9), 5)
        else:
            pygame.draw.circle(surf, (255, 205, 160), (head_cx, head_cy), 22)
            pygame.draw.circle(surf, (0, 0, 0), (head_cx + 8 * f, head_cy - 4), 3)
            pygame.draw.rect(surf, (80, 40, 10), (head_cx - 4 + 6 * f, head_cy + 6, 14, 4))
            pygame.draw.ellipse(surf, body, (head_cx - 24, head_cy - 26, 48, 18))


# ------------------------------------------------------------
# SOUND (generated, no files needed)
# ------------------------------------------------------------
class Sounds:
    def __init__(self):
        self.sounds = {}
        self.music_volume = 0.34
        self.effects_volume = 0.50
        self.music_muted = False
        self.effects_muted = False
        try:
            pygame.mixer.init(44100, -16, 1, 512)
            self.sounds = {
                "jump": pygame.mixer.Sound(str(BASE_DIR / "audio" / "jump.wav")),
                "punch": pygame.mixer.Sound(str(BASE_DIR / "audio" / "punch.wav")),
                "coin": self.tone([(988, 0.05), (1319, 0.15)]),
                "stomp": self.tone([(300, 0.04), (180, 0.08)]),
                "die": pygame.mixer.Sound(str(BASE_DIR / "audio" / "die.wav")),
                "win": self.tone([(523, 0.1), (659, 0.1), (784, 0.1), (1047, 0.3)]),
            }
        except (pygame.error, OSError) as exc:
            print(f"Sound effects unavailable: {exc}")

        self.music_playing = False
        self.music_loaded = False
        if pygame.mixer.get_init():
            try:
                pygame.mixer.music.load(str(BASE_DIR / "audio" / "theme.ogg"))
                pygame.mixer.music.set_volume(self.music_volume)
                pygame.mixer.music.play(-1)
                self.music_loaded = self.music_playing = True
            except (pygame.error, OSError) as exc:
                print(f"Background music unavailable: {exc}")

    def set_music_playing(self, playing):
        if self.music_loaded and playing != self.music_playing:
            if playing:
                pygame.mixer.music.unpause()
            else:
                pygame.mixer.music.pause()
            self.music_playing = playing

    @staticmethod
    def tone(notes, vol=0.25):
        sr = 44100
        parts = []
        for freq, dur in notes:
            t = np.arange(int(sr * dur)) / sr
            wave = np.sign(np.sin(2 * np.pi * freq * t)) * np.linspace(1, 0.2, t.size)
            parts.append(wave)
        data = (np.concatenate(parts) * vol * 32767).astype(np.int16)
        channels = pygame.mixer.get_init()[2]
        if channels > 1:
            data = np.repeat(data[:, None], channels, axis=1)
        return pygame.sndarray.make_sound(data)

    def play(self, name):
        s = self.sounds.get(name)
        if s:
            s.set_volume(0.0 if self.effects_muted else self.effects_volume)
            s.play()

    def set_music_volume(self, value):
        self.music_volume = max(0.0, min(1.0, float(value)))
        pygame.mixer.music.set_volume(0.0 if self.music_muted else self.music_volume)

    def set_effects_volume(self, value):
        self.effects_volume = max(0.0, min(1.0, float(value)))

    def toggle_music_muted(self):
        self.music_muted = not self.music_muted
        pygame.mixer.music.set_volume(0.0 if self.music_muted else self.music_volume)

    def toggle_effects_muted(self):
        self.effects_muted = not self.effects_muted


# ------------------------------------------------------------
# GAME
# ------------------------------------------------------------
class Game:
    def __init__(self):
        pygame.mixer.pre_init(44100,-16,1,512)
        pygame.init()
        self.windowed_size = (SCREEN_W, SCREEN_H)
        self.fullscreen = False
        self.display = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        self.screen = pygame.Surface((SCREEN_W, SCREEN_H))
        self.viewport = pygame.Rect(0, 0, SCREEN_W, SCREEN_H)
        self.mouse_pos = (0, 0)
        pygame.display.set_caption("SuperJump")
        self.interface = Interface(self.screen)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 22, bold=True)
        self.big = pygame.font.SysFont("arial", 56, bold=True)
        self.small = pygame.font.SysFont("arial", 15)
        self.sounds = Sounds()
        self.background = self.load_background()
        self.tile_cache = self.make_tiles()
        self.sprites = self.load_sprites()

        self.vstate = VisionState()
        self.worker = VisionWorker(self.vstate)
        self.worker.start()
        self.gest = GestureInput(self.vstate)
        self.lives = 3
        self.score = 0
        self.coins = 0
        self.challenge = None        # {'seed','score','name'} when playing a friend's level
        self.scanning = False
        self.last_bad_qr = ""
        self.notice, self.notice_until = "", 0.0
        self.new_level()
        self.menu = "lobby"
        self.menu_from_play = False

    def update_viewport(self):
        display_w, display_h = self.display.get_size()
        scale = min(display_w / SCREEN_W, display_h / SCREEN_H)
        width = max(1, round(SCREEN_W * scale))
        height = max(1, round(SCREEN_H * scale))
        self.viewport = pygame.Rect((display_w - width) // 2, (display_h - height) // 2,
                                    width, height)

    def logical_mouse_pos(self, pos):
        scale_x = SCREEN_W / self.viewport.width
        scale_y = SCREEN_H / self.viewport.height
        return (round((pos[0] - self.viewport.x) * scale_x),
                round((pos[1] - self.viewport.y) * scale_y))

    def toggle_fullscreen(self):
        if self.fullscreen:
            self.display = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
            self.fullscreen = False
        else:
            self.windowed_size = self.display.get_size()
            desktop = pygame.display.get_desktop_sizes()[0]
            self.display = pygame.display.set_mode(desktop, pygame.FULLSCREEN)
            self.fullscreen = True
        self.update_viewport()

    def load_sprites(self):
        """Load the enemy pictures from sprites/. Falls back to drawn art."""
        out = {}
        wanted = {"enemy_punch": 46, "enemy_brawler": 54, "enemy_runner": 44, "enemy_boss": 86}
        for name, size in wanted.items():
            path = None
            for ext in (".png", ".jpg", ".jpeg", ".bmp"):
                cand = SPRITE_DIR / (name + ext)
                if cand.exists():
                    path = cand
                    break
            if path is None:
                continue
            try:
                img = pygame.image.load(str(path)).convert_alpha()
                big = max(img.get_width(), img.get_height())
                if big > 0:
                    k = size / big
                    img = pygame.transform.smoothscale(
                        img, (max(1, int(img.get_width() * k)), max(1, int(img.get_height() * k))))
                out[name.removeprefix("enemy_")] = img
            except Exception as e:
                print("Could not load", path, e)
        if out:
            print("Loaded sprites:", ", ".join(sorted(out)))
        return out

    def load_background(self):
        if BACKGROUND_FILE.exists():
            img = pygame.image.load(str(BACKGROUND_FILE)).convert()
            scale = SCREEN_H / img.get_height()
            return pygame.transform.smoothscale(img, (int(img.get_width() * scale), SCREEN_H))
        bg = pygame.Surface((SCREEN_W, SCREEN_H))
        for yy in range(SCREEN_H):
            k = yy / SCREEN_H
            bg.fill((int(92 + 60 * k), int(148 + 60 * k), 252), (0, yy, SCREEN_W, 1))
        for i in range(6):
            cx = 80 + i * 170
            cy = 70 + (i % 3) * 40
            for dx, r in ((0, 26), (26, 34), (56, 26)):
                pygame.draw.circle(bg, (255, 255, 255), (cx + dx, cy), r)
        for i in range(4):
            pygame.draw.circle(bg, (60, 170, 70), (120 + i * 260, SCREEN_H - 60), 120)
        return bg

    def make_tiles(self):
        tiles = {}
        g = pygame.Surface((TILE, TILE))
        g.fill((152, 84, 51))
        for x, y, width in [(2, 15, 8), (31, 5, 6), (23, 24, 10), (8, 38, 6), (39, 41, 5)]:
            pygame.draw.rect(g, (122, 67, 49), (x, y, width, 4))
            pygame.draw.rect(g, (194, 118, 66), (x + 2, y, width - 2, 2))
        tiles["ground"] = g
        gt = g.copy()
        pygame.draw.rect(gt, (44, 116, 68), (0, 0, TILE, 10))
        for x, depth in [(0, 5), (6, 8), (12, 4), (18, 7), (24, 10), (30, 5), (36, 8), (42, 4)]:
            pygame.draw.rect(gt, (44, 116, 68), (x, 5, 6, depth))
        pygame.draw.rect(gt, (111, 191, 71), (0, 0, TILE, 6))
        pygame.draw.rect(gt, (189, 229, 103), (0, 0, TILE, 2))
        tiles["grass"] = gt
        b = pygame.Surface((TILE, TILE)); b.fill((180, 80, 40))
        for row in range(4):
            yy = row * 12
            pygame.draw.line(b, (90, 40, 20), (0, yy), (TILE, yy), 2)
            off = 0 if row % 2 == 0 else -TILE // 4
            for xx in range(off, TILE + 1, TILE // 2):
                pygame.draw.line(b, (90, 40, 20), (xx, yy), (xx, yy + 12), 2)
        tiles["brick"] = b
        q = pygame.Surface((TILE, TILE)); q.fill((250, 180, 30))
        pygame.draw.rect(q, (150, 80, 0), q.get_rect(), 3)
        txt = self.font.render("?", True, (120, 50, 0)) if hasattr(self, "font") else None
        if txt:
            q.blit(txt, txt.get_rect(center=(TILE // 2, TILE // 2)))
        tiles["q"] = q
        u = pygame.Surface((TILE, TILE)); u.fill((140, 100, 60))
        pygame.draw.rect(u, (80, 50, 30), u.get_rect(), 3)
        tiles["used"] = u
        p = pygame.Surface((TILE, TILE)); p.fill((40, 180, 60))
        pygame.draw.rect(p, (20, 110, 30), (0, 0, 8, TILE)); pygame.draw.rect(p, (120, 230, 120), (12, 0, 6, TILE))
        tiles["pipe"] = p
        pt = p.copy(); pygame.draw.rect(pt, (20, 110, 30), (0, 0, TILE, 10)); tiles["pipe_top"] = pt
        return tiles

    def new_level(self, seed=None):
        self.fx = Effects()
        self.interface.mouse_jump = False
        self.seed = random.randint(0, 9999) if seed is None else int(seed)
        self.rng = random.Random(self.seed * 7919 + 13)   # same seed -> same enemies & power-ups
        self.level = Level(seed=self.seed)
        self.player = Player(3 * TILE, (ROWS - 4) * TILE)
        self.enemies = []
        for x, y in self.level.enemy_spawns:
            boss = abs(x - (self.level.length - 20) * TILE) < TILE
            self.enemies.append(Enemy(x, y, "boss" if boss else
                                      self.rng.choice(["basic", "basic", "punch", "runner", "brawler"])))
        self.projectiles, self.powerups = [], []
        self.active_power = None
        self.power_timer = 0.0
        self.shield = False
        self.particles, self.texts = [], []
        self.cam = 0.0
        self.state = "play"
        self.time_left = 300.0
        self.paused = False
        self.state_timer = 0.0
        self.level_start_score = self.score
        self.qr_made, self.qr_surface, self.qr_path, self.qr_error = False, None, None, ""
        self.record_beaten = False
        self.set_scanning(False)

    def give_power(self, kind):
        self.active_power = kind
        self.power_timer = POWER_DURATION.get(kind, 15.0)
        self.player.transform(kind)
        name = POWER_NAMES[kind]
        self.texts.append(FloatText(self.player.x, self.player.y - 40, name))
        self.sounds.play("coin")
        self.fx.emit(*self.player.rect().center, kind, 1.35)
        self.burst(*self.player.rect().center, PALETTE[kind], 10)
        if kind == "shield":
            self.shield = True
        print("Power:", name)

    def spawn_powerup(self, cx, cy):
        kind = self.rng.choice(["fire", "wizard", "shield", "superjump", "star"])
        self.powerups.append(PowerUp(cx * TILE + 4, cy * TILE - 8, kind))
        self.burst(cx * TILE + 24, cy * TILE, (255, 255, 180), 12)

    @property
    def power_fraction(self):
        return min(1., max(0., self.power_timer / POWER_DURATION.get(self.active_power,15.)))

    def power_active(self, kind):
        return self.active_power == kind and self.power_timer > 0

    def respawn(self):
        self.player.reset(max(3 * TILE, self.cam + 3 * TILE), (ROWS - 6) * TILE)
        while not self.level.solid(int((self.player.x + 17) // TILE), ROWS - 2):
            self.player.x += TILE
        self.player.invincible = INVINCIBLE_TIME
        self.active_power = None
        self.power_timer = 0.0
        self.shield = False
        self.projectiles = []
        self.state = "play"

    def hurt(self):
        if self.player.invincible > 0 or self.state != "play":
            return
        if self.shield:
            self.shield = False
            self.active_power = None
            self.power_timer = 0.0
            self.player.invincible = INVINCIBLE_TIME
            self.fx.emit(*self.player.rect().center, "shield", 1.4, 2)
            self.sounds.play("stomp")
            self.texts.append(FloatText(self.player.x, self.player.y - 30, "SHIELD BLOCKED!"))
            self.burst(self.player.x + 17, self.player.y + 20, (120, 220, 255), 16)
            return
        self.fx.emit(*self.player.rect().center, "hurt", 1.25, 3)
        self.sounds.play("die")
        self.lives -= 1
        self.player.dead = True
        self.player.vy = -700
        self.state = "dying"
        self.state_timer = 0

    # ---------------- QR challenge ----------------
    def run_score(self):
        return self.score - self.level_start_score

    def notify(self, msg, secs=3.0):
        self.notice, self.notice_until = msg, time.monotonic() + secs

    def set_scanning(self, on):
        self.scanning = bool(on)
        self.last_bad_qr = ""
        with self.vstate.lock:
            self.vstate.scan_enabled = self.scanning
            self.vstate.qr_text = ""

    def toggle_scan(self):
        if self.scanning:
            self.set_scanning(False)
        elif not self.vstate.camera_ok:
            self.notify("No camera - drag a challenge .png onto the window instead", 4.0)
        else:
            self.set_scanning(True)

    def poll_scan(self):
        with self.vstate.lock:
            text, self.vstate.qr_text = self.vstate.qr_text, ""
        if text:
            self.handle_qr_text(text)

    def handle_qr_text(self, text):
        data = parse_challenge_text(text)
        if data:
            self.start_challenge(data)
        elif text != self.last_bad_qr:
            self.last_bad_qr = text
            self.notify("Use a SuperJump challenge QR")

    def start_challenge(self, data):
        self.challenge = data
        self.lives, self.score, self.coins = 3, 0, 0
        self.new_level(seed=data["seed"])
        self.notify(f"CHALLENGE LOADED: beat {data['score']} by {data['name']}", 4.0)
        self.sounds.play("win")

    def make_result_qr(self):
        text = make_challenge_text(self.seed, self.run_score(), PLAYER_NAME)
        matrix = qr_matrix(text)
        if matrix is None:
            self.qr_error = "pip install qrcode  (to enable QR)"
            return
        self.qr_surface = qr_to_surface(matrix, 210)
        try:
            CHALLENGE_DIR.mkdir(exist_ok=True)
            path = CHALLENGE_DIR / f"challenge_{self.seed}_{self.run_score()}.png"
            pygame.image.save(qr_to_surface(matrix, 600), str(path))
            self.qr_path = path
        except Exception as error:
            print("Could not save QR image:", error)

    def combat_hit(self, enemy, kind, direction, damage=1):
        finished = enemy.damage(direction, amount=damage)
        heavy = finished and enemy.max_hp > 1
        self.fx.emit(*enemy.rect().center, kind, 1.6 if heavy else .95, 4 if heavy else 1.7)
        if heavy or not finished:
            self.texts.append(FloatText(enemy.x, enemy.y - 44, "FINISH!" if heavy else "-1 HP"))
        return finished

    def burst(self, x, y, color, n=12):
        for _ in range(min(n, 120 - len(self.particles))):
            self.particles.append(Particle(x, y, color))

    # --------------------------------------------------------
    def update(self, dt):
        self.fx.update(dt)
        g = self.gest
        g.update()
        keys = pygame.key.get_pressed()
        move = g.move
        speed = g.speed if g.move else 1.0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            move, speed = -1, 1.0
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            move, speed = 1, 1.0
        kjump_held = keys[pygame.K_SPACE] or keys[pygame.K_w] or keys[pygame.K_UP]
        jump_pressed = g.jump_pressed or self.key_jump
        jump_held = g.jump_held or kjump_held or self.interface.mouse_jump
        punch_pressed = g.punch_pressed or self.key_punch
        self.key_jump = self.key_punch = False

        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.life > 0]
        for t in self.texts:
            t.y -= 60 * dt
            t.life -= dt
        self.texts = [t for t in self.texts if t.life > 0]

        if self.state in ("gameover", "win"):
            self.state_timer += dt
            if not self.qr_made:
                self.qr_made = True
                self.make_result_qr()
            if self.state_timer > 2.0 and (jump_pressed or punch_pressed):
                retry_seed = None
                if self.state == "gameover":
                    self.lives, self.score, self.coins = 3, 0, 0
                    if self.challenge:                    # retry the friend's level
                        retry_seed = self.challenge["seed"]
                else:
                    self.challenge = None
                self.new_level(seed=retry_seed)
            return

        if self.state == "dying":
            self.state_timer += dt
            self.player.vy += GRAVITY * dt
            self.player.y += self.player.vy * dt
            if self.state_timer > 1.8:
                if self.lives <= 0:
                    self.state, self.state_timer = "gameover", 0
                else:
                    self.respawn()
            return

        if self.active_power:
            self.power_timer -= dt
            if self.power_timer <= 0:
                self.active_power = None
                self.player.form = None
                self.shield = False

        self.time_left -= dt
        if self.time_left <= 0:
            self.time_left = 300
            self.hurt()
            return

        pl = self.player
        if self.challenge and not self.record_beaten and self.run_score() > self.challenge["score"]:
            self.record_beaten = True
            self.texts.append(FloatText(pl.x, pl.y - 60, "NEW RECORD!"))
            self.sounds.play("win")
        pl.star_mode = self.power_active("star")
        head_hits = pl.update(
            dt,
            self.level,
            move,
            jump_pressed,
            jump_held,
            punch_pressed,
            self.sounds,
            speed,
            super_jump=self.power_active("superjump"),
        )
        pl.cast_kind = self.active_power if self.active_power in ("fire", "wizard") else None
        if pl.landing == 1.:
            self.fx.emit(*pl.rect().midbottom, "dust", .48)
        if pl.just_jumped:
            self.fx.emit(*pl.rect().midbottom, "superjump" if self.power_active("superjump") else "dust",
                         1.3 if self.power_active("superjump") else .55)
        if pl.punch_started:
            self.fx.emit(pl.rect().centerx + pl.facing*34, pl.y + 25, "punch", 1.45, 4)
            self.fx.cinematic = max(self.fx.cinematic, .12)
            self.texts.append(FloatText(pl.x - 8, pl.y - 28, "BIG PUNCH!"))
            if pl.cast_kind:
                self.fx.emit(pl.rect().centerx + pl.facing*30, pl.y+21, pl.cast_kind, .9, 1)
                if pl.cast_kind == "wizard":
                    self.fx.cinematic = .32
        for key in head_hits:
            kind = self.level.tiles.get(key)
            if kind == "q" and key in self.level.power_boxes:
                self.level.power_boxes.remove(key)
                self.level.tiles[key] = "used"
                self.spawn_powerup(key[0], key[1])
                self.sounds.play("coin")
                self.texts.append(FloatText(key[0] * TILE + 10, key[1] * TILE - 28, "POWER!"))
            elif kind == "q":
                self.level.tiles[key] = "used"
                self.coins += 1
                self.score += 200
                self.sounds.play("coin")
                self.texts.append(FloatText(key[0] * TILE + 10, key[1] * TILE - 20, "+200"))
                self.burst(key[0] * TILE + 24, key[1] * TILE, (255, 220, 0), 8)
            elif kind == "brick":
                self.burst(key[0] * TILE + 24, key[1] * TILE + 24, (180, 80, 40), 6)

        if pl.y > SCREEN_H + 50:
            self.hurt()
            return

        prect = pl.rect()
        for obstacle in self.level.obstacles:
            obstacle.update(dt, pl)
            hazard_rect = obstacle.rect()
            if not obstacle.destroyed and hazard_rect.width and prect.colliderect(hazard_rect):
                if self.power_active("star"):
                    obstacle.destroyed = True
                    self.fx.emit(*hazard_rect.center, "star", 1.0, 1.8)
                    self.score += 100
                elif pl.invincible <= 0:
                    self.hurt()
                    return
        for c in self.level.coins[:]:
            if prect.colliderect(c):
                self.level.coins.remove(c)
                self.fx.emit(*c.center, "star", .5)
                self.coins += 1
                self.score += 100
                self.sounds.play("coin")
                if self.coins % 100 == 0:
                    self.lives += 1

        # power-ups lying on the ground
        for p in self.powerups[:]:
            p.update(dt, self.level)
            if p.rect().colliderect(prect):
                self.powerups.remove(p)
                self.give_power(p.kind)

        # shots: fireball burns one enemy, wizard clears the row
        for pr in self.projectiles[:]:
            first_frame = pr.t == 0.
            pr.update(dt, self.level)
            if pr.kind == "wizard" and (first_frame or pr.t <= 0.02):
                # the magic shot clears every enemy in front of the player, in its lane
                for e in self.enemies:
                    if not e.alive:
                        continue
                    er = e.rect()
                    ahead = (er.left >= pr.x - 8) if pr.dir > 0 else (er.right <= pr.x + pr.w + 8)
                    close = abs(er.centerx - pl.x) < SCREEN_W * 0.7
                    if ahead and close and abs(er.centery - (pl.y + 20)) < 150:
                        self.fx.arc(pr.rect().center,er.center)
                        if self.combat_hit(e, pr.kind, pr.dir):
                            self.score += 300
                            self.texts.append(FloatText(e.x, e.y - 16, "ZAP! +300"))
                        self.burst(e.x + e.w / 2, e.y + e.h / 2, (200, 160, 255), 16)
            elif pr.kind == "fire":
                for e in self.enemies:
                    if e.alive and pr.rect().colliderect(e.rect()):
                        if self.combat_hit(e, pr.kind, pr.dir):
                            self.score += 300
                            self.texts.append(FloatText(e.x, e.y - 16, "BURN! +300"))
                        self.burst(pr.x, pr.y, (255, 170, 60), 14)
                        pr.dead = True
                        break
            if pr.dead:
                self.projectiles.remove(pr)

        punch = pl.punch_rect()
        if punch and pl.punch_started:
            # Big Punch breaks ordinary brick tiles, but leaves question blocks,
            # ground and pipes intact so the original level logic is preserved.
            for key, tile_rect in list(self.level.rects_near(punch)):
                if self.level.tiles.get(key) == "brick" and punch.colliderect(tile_rect):
                    self.level.tiles.pop(key, None)
                    self.score += 50
                    self.fx.emit(*tile_rect.center, "punch", 1.05, 2.5)
                    self.burst(*tile_rect.center, (196, 113, 67), 10)
                    self.texts.append(FloatText(tile_rect.x, tile_rect.y - 18, "BREAK! +50"))
            for obstacle in self.level.obstacles:
                if (not obstacle.destroyed and obstacle.kind in ("spinner", "mover", "falling")
                        and punch.colliderect(obstacle.rect())):
                    obstacle.destroyed = True
                    self.score += 100
                    self.fx.emit(*obstacle.rect().center, "punch", 1.25, 3)
                    self.burst(*obstacle.rect().center, (220, 230, 239), 12)
                    self.texts.append(FloatText(obstacle.x, obstacle.y - 18, "SMASH! +100"))
        if punch and pl.punch_started and self.power_active("fire"):
            self.projectiles.append(Projectile(punch.right if pl.facing > 0 else punch.left - 18,
                                               pl.y + 20, pl.facing, "fire"))
        if punch and pl.punch_started and self.power_active("wizard"):
            self.projectiles.append(Projectile(punch.right if pl.facing > 0 else punch.left - 22,
                                               pl.y + 18, pl.facing, "wizard"))

        for e in self.enemies:
            if not e.active and e.x < self.cam + SCREEN_W + 100:
                e.active = True
            if not e.active:
                continue
            e.update(dt, self.level)
            if not e.alive:
                continue
            er = e.rect()
            if punch and punch.colliderect(er) and e not in pl.punch_hit_targets:
                pl.punch_hit_targets.add(e)
                finished = self.combat_hit(e, "punch", pl.facing, BIG_PUNCH_DAMAGE)
                self.score += 300
                self.sounds.play("stomp")
                self.texts.append(FloatText(e.x, e.y - 20, ("POW! +300" if finished else "HIT!")))
                self.burst(e.x + e.w / 2, e.y + e.h / 2, (255, 240, 120), 14)
                if not finished:
                    pl.vx = -pl.facing * 180
                continue
            if prect.colliderect(er):
                if self.power_active("star"):
                    self.fx.emit(*e.rect().center, "star", 1.25, 2.4)
                    e.kill(False, pl.facing)
                    self.score += 300
                    self.sounds.play("stomp")
                    self.burst(e.x + e.w / 2, e.y + e.h / 2, (255, 220, 80), 16)
                    continue
                if pl.vy > 0 and prect.bottom - er.top < 30:
                    self.fx.emit(*er.midtop, "punch", 1.1, 2)
                    e.kill(True)
                    pl.vy = -JUMP_VEL * 0.6
                    self.score += 200
                    self.sounds.play("stomp")
                    self.texts.append(FloatText(e.x, e.y - 20, "+200"))
                else:
                    self.hurt()
                    return
        self.enemies = [e for e in self.enemies if e.alive or e.dead_timer < 1.5]

        if pl.x > self.level.flag_x:
            self.state, self.state_timer = "win", 0
            self.score += int(self.time_left) * 10
            self.sounds.play("win")

        target = pl.x - SCREEN_W * 0.4
        self.cam += (target - self.cam) * min(1, dt * 8)
        self.cam = max(0, min(self.cam, self.level.length * TILE - SCREEN_W))

    def draw_dynamic_sky(self, surface, t):
        """Subtle day/night cycle layered over the supplied background art."""
        daylight = 0.5 + 0.5 * math.sin(self.fx.time * 0.035 - math.pi / 2)
        night = 1.0 - daylight
        if night > 0.02:
            tint = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            tint.fill((9, 19, 55, int(78 * night)))
            surface.blit(tint, (0, 0))
        # Slow parallax clouds keep the scene alive without obscuring platforms.
        cloud_color = (int(250 - 78 * night), int(251 - 70 * night), int(255 - 44 * night))
        for i in range(5):
            cx = int((i * 238 - self.cam * .12 + self.fx.time * (10 + i % 3 * 3)) %
                     (SCREEN_W + 180)) - 90
            cy = 54 + (i % 3) * 39 + int(math.sin(t * .35 + i) * 5)
            for dx, dy, radius in ((0, 5, 16), (18, -4, 21), (39, 5, 17), (20, 10, 18)):
                pygame.draw.circle(surface, cloud_color, (cx + dx, cy + dy), radius)
        # Sun fades into a moon as the cycle moves into night.
        orb_x = int((self.fx.time * 7) % (SCREEN_W + 100)) - 50
        orb_y = 94 + int(math.sin(self.fx.time * .035) * 23)
        if daylight > .35:
            pygame.draw.circle(surface, (255, 224, 135), (orb_x, orb_y), 18)
            pygame.draw.circle(surface, (255, 244, 196), (orb_x, orb_y), 13)
        if night > .32:
            moon_x = SCREEN_W - 112
            moon_y = 82
            pygame.draw.circle(surface, (226, 236, 255), (moon_x, moon_y), 17)
            pygame.draw.circle(surface, (48, 65, 111), (moon_x + 8, moon_y - 6), 16)
            for i in range(24):
                sx = (i * 83 + 29) % SCREEN_W
                sy = 18 + (i * 47) % 220
                twinkle = 1 + int((math.sin(t * 2.2 + i) + 1) * 1.2 * night)
                pygame.draw.circle(surface, (210, 225, 255), (sx, sy), twinkle)

    # --------------------------------------------------------
    def draw(self, t):
        s = self.screen
        bw = self.background.get_width()
        off = -int(self.cam * 0.3) % bw
        x = off - bw
        while x < SCREEN_W:
            s.blit(self.background, (x, 0))
            x += bw

        self.draw_dynamic_sky(s, t)
        self.fx.ambient(s,self.cam)
        shake_x, _ = self.fx.offset()
        cam = int(self.cam) + shake_x
        c0, c1 = cam // TILE - 1, (cam + SCREEN_W) // TILE + 1
        for (cx, cy), kind in self.level.tiles.items():
            if c0 <= cx <= c1:
                img = kind
                if kind == "ground" and (cx, cy - 1) not in self.level.tiles:
                    img = "grass"
                if kind == "pipe" and self.level.tiles.get((cx, cy - 1)) != "pipe":
                    img = "pipe_top"
                s.blit(self.tile_cache[img], (cx * TILE - cam, cy * TILE))

        for obstacle in self.level.obstacles:
            if cam - 100 < obstacle.x < cam + SCREEN_W + 100:
                obstacle.draw(s, cam, t)

        for c in self.level.coins:
            if cam - 40 < c.x < cam + SCREEN_W:
                wdt = max(4, int(abs(math.sin(t * 4 + c.x)) * c.w))
                pygame.draw.ellipse(s, (255, 210, 0), (c.centerx - wdt // 2 - cam, c.y, wdt, c.h))
                pygame.draw.ellipse(s, (200, 140, 0), (c.centerx - wdt // 2 - cam, c.y, wdt, c.h), 2)

        fx = self.level.flag_x - cam
        pygame.draw.rect(s, (220, 220, 220), (fx, 2 * TILE, 6, (ROWS - 4) * TILE))
        pygame.draw.circle(s, (255, 215, 0), (fx + 3, 2 * TILE), 9)
        wave = int(math.sin(t * 6) * 4)
        pygame.draw.polygon(s, (40, 200, 60), [(fx + 6, 2 * TILE + 10), (fx + 56, 2 * TILE + 26 + wave), (fx + 6, 2 * TILE + 44)])

        for p in self.powerups:
            if cam - 60 < p.x < cam + SCREEN_W:
                p.draw(s, cam)
        for e in self.enemies:
            if e.active and cam-120 < e.x < cam+SCREEN_W+80:
                if e.alive and e.kind != "basic":
                    distance = self.player.rect().centerx - e.rect().centerx
                    if abs(distance) < (240 if e.kind == "boss" else 135) and distance*e.vx > 0 and abs(e.y-self.player.y)<100:
                        spark(s,(e.rect().centerx-cam, e.y-20),6+int(math.sin(t*16)*2),PALETTE["hurt"])
                e.draw(s, cam, self.sprites, t)
        if not self.player.dead:
            self.fx.aura(s,self.player,cam,self.active_power or ("shield" if self.shield else None))
        self.player.draw(s, cam, self.gest.head_surface, t, self.state == "win",
                         self.active_power if self.active_power else self.player.form)
        for pr in self.projectiles:
            pr.draw(s, cam)

        for p in self.particles:
            pygame.draw.rect(s, p.color, (p.x - cam, p.y, p.size, p.size))
        for ft in self.texts:
            shadow = self.interface.glyphs(ft.text, 24, (30,28,43))
            s.blit(shadow,(ft.x-cam+1, ft.y+2))
            img = self.interface.glyphs(ft.text,24,(255,249,225))
            s.blit(img, (ft.x - cam, ft.y))

        self.fx.draw(s,cam)
        self.fx.framing(s)
        shake_x, shake_y = self.fx.offset()
        if shake_x or shake_y:
            s.scroll(shake_x, shake_y)
            sky_fill = (72, 125, 196)
            if shake_x > 0:
                s.fill(sky_fill, (0, 0, shake_x, SCREEN_H))
            elif shake_x < 0:
                s.fill(sky_fill, (SCREEN_W + shake_x, 0, -shake_x, SCREEN_H))
            if shake_y > 0:
                s.fill(sky_fill, (0, 0, SCREEN_W, shake_y))
            elif shake_y < 0:
                s.fill(sky_fill, (0, SCREEN_H + shake_y, SCREEN_W, -shake_y))
        self.interface.draw(self)

    def run(self):
        self.key_jump = self.key_punch = False
        running = True
        try:
            while running:
                dt = min(self.clock.tick(FPS) / 1000.0, 1 / 30)
                t = pygame.time.get_ticks() / 1000.0
                self.mouse_pos = self.logical_mouse_pos(pygame.mouse.get_pos())
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                    elif ev.type == pygame.VIDEORESIZE and not self.fullscreen:
                        self.windowed_size = (max(640, ev.w), max(360, ev.h))
                        self.display = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
                        self.update_viewport()
                    elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                        mouse_pos = self.logical_mouse_pos(ev.pos)
                        if self.menu == "lobby":
                            if 332 <= mouse_pos[0] <= 692:
                                if 210 <= mouse_pos[1] <= 262:
                                    self.menu = None
                                    self.lives, self.score, self.coins = 3, 0, 0
                                    self.challenge = None
                                    self.new_level()
                                elif 278 <= mouse_pos[1] <= 330:
                                    self.menu_from_play = False
                                    self.menu = "settings"
                                elif 346 <= mouse_pos[1] <= 398:
                                    self.menu_from_play = False
                                    self.menu = "instructions"
                                elif 414 <= mouse_pos[1] <= 466:
                                    running = False
                        elif self.menu == "pause":
                            if 296 <= mouse_pos[0] <= 728:
                                if 377 <= mouse_pos[1] <= 397:
                                    self.menu_from_play = True
                                    self.menu = "settings"
                                elif 408 <= mouse_pos[1] <= 428:
                                    self.menu_from_play = True
                                    self.menu = "instructions"
                        elif self.menu == "settings":
                            if 280 <= mouse_pos[0] <= 744:
                                if 214 <= mouse_pos[1] <= 234:
                                    self.sounds.set_music_volume((mouse_pos[0] - 280) / 464)
                                elif 306 <= mouse_pos[1] <= 326:
                                    self.sounds.set_effects_volume((mouse_pos[0] - 280) / 464)
                            if 680 <= mouse_pos[0] <= 744:
                                if 198 <= mouse_pos[1] <= 218:
                                    self.sounds.toggle_music_muted()
                                elif 290 <= mouse_pos[1] <= 310:
                                    self.sounds.toggle_effects_muted()
                        elif self.state == "play" and not self.scanning and not self.paused:
                            if self.interface.buttons["jump"].collidepoint(mouse_pos):
                                self.key_jump = self.interface.mouse_jump = True
                            elif self.interface.buttons["punch"].collidepoint(mouse_pos):
                                self.key_punch = True
                    elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                        self.interface.mouse_jump = False
                    elif ev.type == pygame.MOUSEMOTION and ev.buttons[0] and self.menu == "settings":
                        mouse_pos = self.logical_mouse_pos(ev.pos)
                        if 214 <= mouse_pos[1] <= 234:
                            self.sounds.set_music_volume((mouse_pos[0] - 280) / 464)
                        elif 306 <= mouse_pos[1] <= 326:
                            self.sounds.set_effects_volume((mouse_pos[0] - 280) / 464)
                    elif ev.type == pygame.WINDOWFOCUSLOST:
                        self.interface.mouse_jump = False
                    elif ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_ESCAPE:
                            if self.menu in ("settings", "instructions"):
                                self.menu = "pause" if self.menu_from_play else "lobby"
                            elif self.menu == "pause":
                                self.menu = None
                                self.paused = False
                            elif self.menu == "lobby":
                                running = False
                            elif self.scanning:
                                self.set_scanning(False)
                            else:
                                self.menu_from_play = True
                                self.menu = "pause"
                                self.paused = True
                        elif ev.key == pygame.K_F11 or (
                                ev.key == pygame.K_RETURN and ev.mod & pygame.KMOD_ALT):
                            self.toggle_fullscreen()
                        elif ev.key in (pygame.K_SPACE, pygame.K_w, pygame.K_UP):
                            self.key_jump = True
                        elif ev.key in (pygame.K_f, pygame.K_j):
                            self.key_punch = True
                        elif ev.key == pygame.K_q:
                            self.toggle_scan()
                        elif ev.key == pygame.K_c:
                            self.gest.recalibrate()
                        elif ev.key == pygame.K_p:
                            if self.menu is None:
                                self.menu_from_play = True
                                self.menu = "pause"
                                self.paused = True
                            elif self.menu == "pause":
                                self.menu = None
                                self.paused = False
                        elif ev.key == pygame.K_s and self.menu == "pause":
                            self.menu_from_play = True
                            self.menu = "settings"
                        elif ev.key == pygame.K_i and self.menu == "pause":
                            self.menu_from_play = True
                            self.menu = "instructions"
                        elif ev.key == pygame.K_r:
                            self.lives, self.score, self.coins = 3, 0, 0
                            self.challenge = None
                            self.new_level()
                    elif ev.type == pygame.DROPFILE:
                        self.last_bad_qr = ""
                        dropped = decode_qr_file(ev.file)
                        if dropped:
                            self.handle_qr_text(dropped)
                        else:
                            self.notify("No QR code found in that image")
                if self.scanning:
                    self.gest.update()      # game is frozen while the QR is being scanned
                    self.poll_scan()
                elif self.menu is not None:
                    self.gest.update()
                elif not self.paused:
                    self.update(dt)
                else:
                    self.gest.update()
                self.sounds.set_music_playing(self.menu is None and self.state == "play" and not self.paused and not self.scanning)
                self.draw(t)
                self.display.fill((0, 0, 0))
                scaled = pygame.transform.scale(self.screen, self.viewport.size)
                self.display.blit(scaled, self.viewport)
                pygame.display.flip()
        finally:
            self.worker.stop()
            self.worker.join()
            pygame.quit()


def main():
    Game().run()


if __name__ == "__main__":
    main()
