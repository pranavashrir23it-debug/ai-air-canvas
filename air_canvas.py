"""
AI Air Canvas - Gesture-Based Virtual Freehand Drawing Application
---------------------------------------------------------------------
Uses OpenCV to capture live webcam feed and MediaPipe for real-time
hand landmark tracking. Draw smooth freehand lines in mid-air, change colors,
erase mistakes, adjust brush stroke thickness, and save your artwork.
"""

import os
import sys
import time
import math
import urllib.request
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import cv2

# Import MediaPipe
# pyrefly: ignore [missing-import]
import mediapipe as mp

# Model URL for MediaPipe Tasks API
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_FILENAME = "hand_landmarker.task"


def ensure_model_file():
    """Ensure hand_landmarker.task model file is downloaded locally."""
    if not os.path.exists(MODEL_FILENAME):
        print(f"[+] Downloading MediaPipe hand landmark model ({MODEL_FILENAME})...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILENAME)
            print("[+] Model downloaded successfully!")
        except Exception as e:
            print(f"[!] Error downloading model file: {e}")


class HandDetector:
    """Robust Hand Detector supporting both MediaPipe Tasks API and Legacy mp.solutions.hands."""

    def __init__(self, max_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7):
        self.max_hands = max_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.use_tasks_api = False
        self.detector = None

        # Check if mp.solutions.hands is available
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            print("[+] Using MediaPipe Solutions Hands API")
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            self.mp_draw = mp.solutions.drawing_utils
        else:
            print("[+] Using MediaPipe Tasks HandLandmarker API")
            self.use_tasks_api = True
            ensure_model_file()
            # pyrefly: ignore [missing-import]
            from mediapipe.tasks import python
            # pyrefly: ignore [missing-import]
            from mediapipe.tasks.python import vision

            base_options = python.BaseOptions(model_asset_path=MODEL_FILENAME)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=max_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_tracking_confidence
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def find_hand(self, img_bgr):
        """Processes BGR image and extracts hand landmarks and finger posture."""
        h, w, c = img_bgr.shape
        img_rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        landmarks_list = []
        is_index_up = False
        is_middle_up = False

        if not self.use_tasks_api:
            results = self.hands.process(img_rgb)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    for idx, lm in enumerate(hand_landmarks.landmark):
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        landmarks_list.append((cx, cy))
                    # Draw skeleton line for visual feedback
                    self.mp_draw.draw_landmarks(img_bgr, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            results = self.detector.detect(mp_image)
            if results.hand_landmarks and len(results.hand_landmarks) > 0:
                hand_landmarks = results.hand_landmarks[0]
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmarks_list.append((cx, cy))

                # Draw simplified hand skeleton lines
                connections = [
                    (0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (5,9),(9,10),(10,11),(11,12),
                    (9,13),(13,14),(14,15),(15,16),
                    (13,17),(17,18),(18,19),(19,20),(0,17)
                ]
                for p1, p2 in connections:
                    cv2.line(img_bgr, landmarks_list[p1], landmarks_list[p2], (220, 220, 220), 1, cv2.LINE_AA)
                for pt in landmarks_list:
                    cv2.circle(img_bgr, pt, 3, (0, 255, 255), -1, cv2.LINE_AA)

        if len(landmarks_list) >= 21:
            # Landmark 8: Index Tip, Landmark 6: Index PIP
            # Landmark 12: Middle Tip, Landmark 10: Middle PIP
            is_index_up = landmarks_list[8][1] < landmarks_list[6][1]
            is_middle_up = landmarks_list[12][1] < landmarks_list[10][1]

        return landmarks_list, is_index_up, is_middle_up


class AirCanvasApp:
    """Main Air Canvas Application managing camera, freehand drawing canvas, toolbar, and gesture logic."""

    def __init__(self):
        # Color Palette (BGR)
        self.colors = {
            "RED": (0, 0, 255),
            "ORANGE": (0, 140, 255),
            "YELLOW": (0, 255, 255),
            "GREEN": (0, 255, 0),
            "CYAN": (255, 255, 0),
            "BLUE": (255, 0, 0),
            "PURPLE": (255, 0, 255),
            "PINK": (180, 105, 255),
            "WHITE": (255, 255, 255),
            "BROWN": (19, 69, 139),
            "ERASER": (0, 0, 0)
        }

        self.toolbar_items = ["RED", "ORANGE", "YELLOW", "GREEN", "CYAN", "BLUE", "PURPLE", "PINK", "WHITE", "BROWN", "ERASER", "CLEAR ALL"]

        self.active_color_name = "RED"
        self.draw_color = self.colors["RED"]

        self.brush_thickness = 7
        self.eraser_thickness = 45

        self.prev_x, self.prev_y = 0, 0
        self.paint_canvas = None

        self.toolbar_height = 65
        self.status_msg = "Ready! Raise index finger to draw."
        self.status_time = time.time()

        # Initialize Hand Detector
        self.detector = HandDetector()

    def set_status(self, msg):
        """Sets temporary banner message on HUD."""
        self.status_msg = msg
        self.status_time = time.time()

    def create_toolbar(self, width):
        """Draws a sleek, modern header toolbar with colors, eraser, and clear option."""
        toolbar = np.zeros((self.toolbar_height, width, 3), dtype=np.uint8)
        toolbar[:] = (25, 25, 30)  # Sleek dark background

        item_count = len(self.toolbar_items)
        box_width = width // item_count

        for i, name in enumerate(self.toolbar_items):
            x1 = i * box_width
            x2 = (i + 1) * box_width if i < item_count - 1 else width
            margin = 4
            rect_x1, rect_y1 = x1 + margin, margin + 2
            rect_x2, rect_y2 = x2 - margin, self.toolbar_height - margin - 2

            if name == "CLEAR ALL":
                color_bgr = (50, 50, 65)
                text_color = (255, 255, 255)
                label = "CLEAR ALL"
                is_active = False
            elif name == "ERASER":
                color_bgr = (40, 40, 40)
                text_color = (255, 255, 255)
                label = "ERASER"
                is_active = (self.active_color_name == "ERASER")
            else:
                color_bgr = self.colors[name]
                text_color = (0, 0, 0) if name in ["YELLOW", "GREEN", "CYAN", "WHITE", "PINK", "ORANGE"] else (255, 255, 255)
                label = name
                is_active = (self.active_color_name == name)

            # Highlight active selection
            if is_active:
                cv2.rectangle(toolbar, (rect_x1 - 2, rect_y1 - 2), (rect_x2 + 2, rect_y2 + 2), (0, 255, 255), 2, cv2.LINE_AA)

            cv2.rectangle(toolbar, (rect_x1, rect_y1), (rect_x2, rect_y2), color_bgr, -1, cv2.LINE_AA)
            cv2.rectangle(toolbar, (rect_x1, rect_y1), (rect_x2, rect_y2), (140, 140, 140), 1, cv2.LINE_AA)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.42
            thickness = 1
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
            text_x = rect_x1 + (rect_x2 - rect_x1 - text_size[0]) // 2
            text_y = rect_y1 + (rect_y2 - rect_y1 + text_size[1]) // 2
            cv2.putText(toolbar, label, (text_x, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)

        return toolbar

    def process_toolbar_click(self, cx, width):
        """Processes color / tool selection when index finger touches the toolbar."""
        item_count = len(self.toolbar_items)
        box_width = width // item_count
        idx = min(cx // box_width, item_count - 1)
        selected_name = self.toolbar_items[idx]

        if selected_name == "CLEAR ALL":
            if self.paint_canvas is not None:
                self.paint_canvas[:] = 0
            self.set_status("Canvas Cleared!")
        elif selected_name == "ERASER":
            self.active_color_name = "ERASER"
            self.draw_color = self.colors["ERASER"]
            self.set_status("Selected Tool: ERASER")
        else:
            self.active_color_name = selected_name
            self.draw_color = self.colors[selected_name]
            self.set_status(f"Selected Color: {selected_name}")

    def open_working_camera(self):
        """Tries multiple camera indices and backends with warm-up frames to find a live, non-black webcam feed."""
        print("[+] Probing available webcam feeds...")
        backends = [cv2.CAP_ANY, cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform.startswith("win") else [cv2.CAP_ANY]

        for cam_idx in [0, 1, 2, 3]:
            for backend in backends:
                cap = cv2.VideoCapture(cam_idx, backend)
                if not cap.isOpened():
                    continue

                # Set preferred 720p resolution
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

                # Read a few warm-up frames to let camera sensor auto-expose
                valid_frame = False
                for _ in range(8):
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        brightness = float(np.mean(frame))
                        if brightness > 3.0:
                            valid_frame = True
                            print(f"[+] Connected to working webcam index {cam_idx} (backend={backend}, brightness={brightness:.1f})")
                            return cap
                    time.sleep(0.04)

                cap.release()

        print("[!] Warning: Could not detect bright webcam feed. Falling back to default camera index 0.")
        fallback_cap = cv2.VideoCapture(0)
        fallback_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        fallback_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return fallback_cap

    def run(self):
        """Main application execution loop."""
        cap = self.open_working_camera()

        if cap is None or not cap.isOpened():
            print("[!] Error: Could not access any webcam camera!")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        window_name = "AI Air Canvas - OpenCV & MediaPipe"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        prev_time = time.time()
        fps = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[!] Failed to grab frame from camera.")
                break

            # Mirror frame for natural drawing interaction
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape

            # Initialize canvas buffer if needed
            if self.paint_canvas is None or self.paint_canvas.shape != frame.shape:
                self.paint_canvas = np.zeros_like(frame)

            # Find hand landmarks
            landmarks, is_index_up, is_middle_up = self.detector.find_hand(frame)

            if len(landmarks) >= 21:
                cx, cy = landmarks[8]     # Index finger tip coordinate

                # 1. TOOLBAR SELECTION AREA (Top of screen)
                if cy <= self.toolbar_height:
                    self.prev_x, self.prev_y = 0, 0
                    if is_index_up:
                        self.process_toolbar_click(cx, w)
                    cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2, cv2.LINE_AA)

                # 2. FREEHAND DRAWING CANVAS AREA
                else:
                    # DRAWING MODE: Index finger UP, Middle finger DOWN
                    if is_index_up and not is_middle_up:
                        if self.prev_x == 0 and self.prev_y == 0:
                            self.prev_x, self.prev_y = cx, cy

                        if self.active_color_name == "ERASER":
                            cv2.line(self.paint_canvas, (self.prev_x, self.prev_y), (cx, cy), (0, 0, 0), self.eraser_thickness, cv2.LINE_AA)
                            cv2.circle(frame, (cx, cy), self.eraser_thickness // 2, (200, 200, 200), 2, cv2.LINE_AA)
                        else:
                            cv2.line(self.paint_canvas, (self.prev_x, self.prev_y), (cx, cy), self.draw_color, self.brush_thickness, cv2.LINE_AA)
                            cv2.circle(frame, (cx, cy), self.brush_thickness, self.draw_color, -1, cv2.LINE_AA)

                        self.prev_x, self.prev_y = cx, cy

                    # HOVER MODE: Index + Middle finger UP (Selection / Cursor Move without drawing)
                    elif is_index_up and is_middle_up:
                        self.prev_x, self.prev_y = 0, 0
                        cv2.circle(frame, (cx, cy), 8, self.draw_color, 2, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)

                    else:
                        self.prev_x, self.prev_y = 0, 0

            else:
                self.prev_x, self.prev_y = 0, 0

            # Merge paint canvas overlay cleanly onto camera frame
            gray_canvas = cv2.cvtColor(self.paint_canvas, cv2.COLOR_BGR2GRAY)
            painted_mask = gray_canvas > 5
            frame[painted_mask] = self.paint_canvas[painted_mask]

            # Render top toolbar header
            toolbar = self.create_toolbar(w)
            frame[0:self.toolbar_height, 0:w] = toolbar

            # Calculate FPS
            curr_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_time, 0.001))
            prev_time = curr_time

            # HUD Display (Bottom overlay)
            hud_bg = np.zeros((35, w, 3), dtype=np.uint8)
            hud_bg[:] = (20, 20, 25)
            frame[h-35:h, 0:w] = cv2.addWeighted(frame[h-35:h, 0:w], 0.3, hud_bg, 0.7, 0)

            hud_text = f"FPS: {int(fps)}  |  COLOR: {self.active_color_name}  |  BRUSH SIZE: {self.brush_thickness}px  |  KEYS: 'C'=Clear, 'E'=Eraser, 'S'=Save, '+/-'=Size, 'Q'=Quit"
            cv2.putText(frame, hud_text, (15, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

            # Display active status banner if recent
            if time.time() - self.status_time < 2.0:
                cv2.rectangle(frame, (w // 2 - 200, self.toolbar_height + 10), (w // 2 + 200, self.toolbar_height + 42), (40, 40, 40), -1)
                cv2.rectangle(frame, (w // 2 - 200, self.toolbar_height + 10), (w // 2 + 200, self.toolbar_height + 42), (0, 255, 255), 1)
                cv2.putText(frame, self.status_msg, (w // 2 - 180, self.toolbar_height + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            # Show rendered frame
            cv2.imshow(window_name, frame)

            # Keyboard Shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                print("[+] Exiting Air Canvas...")
                break
            elif key == ord('c') or key == ord('C'):
                self.paint_canvas[:] = 0
                self.set_status("Canvas Cleared (Shortcut 'C')")
            elif key == ord('e') or key == ord('E'):
                self.active_color_name = "ERASER"
                self.draw_color = self.colors["ERASER"]
                self.set_status("Selected Tool: ERASER")
            elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8'), ord('9'), ord('0')]:
                # Map 1-9 to first 9 colors, 0 to 10th color (Brown)
                idx = 9 if key == ord('0') else key - ord('1')
                if idx < len(self.toolbar_items) - 2:
                    name = self.toolbar_items[idx]
                    self.active_color_name = name
                    self.draw_color = self.colors[name]
                    self.set_status(f"Selected Color: {name}")
            elif key == ord('+') or key == ord('='):
                self.brush_thickness = min(self.brush_thickness + 2, 35)
                self.set_status(f"Brush Thickness: {self.brush_thickness}px")
            elif key == ord('-') or key == ord('_'):
                self.brush_thickness = max(self.brush_thickness - 2, 1)
                self.set_status(f"Brush Thickness: {self.brush_thickness}px")
            elif key == ord('s') or key == ord('S'):
                filename = f"air_canvas_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(filename, frame)
                print(f"[+] Saved snapshot to {filename}")
                self.set_status(f"Saved: {filename}")

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 65)
    print(" AI AIR CANVAS - REAL-TIME FREEHAND GESTURE DRAWING SYSTEM")
    print("=" * 65)
    print(" Control Instructions:")
    print("  * Index Finger UP (alone)   -> Draw freehand line")
    print("  * Index + Middle Finger UP  -> Hover Mode (Move cursor without drawing)")
    print("  * Top Toolbar Selection     -> Touch color/eraser/clear with index finger")
    print(" Keyboard Shortcuts:")
    print("  * 'c' : Clear Canvas")
    print("  * 'e' : Select Eraser")
    print("  * '1-0' : Select Colors (Red, Orange, Yellow, Green, Cyan, Blue, Purple, Pink, White, Brown)")
    print("  * '+' / '-' : Adjust Brush Stroke Thickness")
    print("  * 's' : Save Artwork Snapshot")
    print("  * 'q' or ESC : Quit Application")
    print("=" * 65)

    app = AirCanvasApp()
    app.run()
