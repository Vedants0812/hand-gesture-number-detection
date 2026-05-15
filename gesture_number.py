import cv2
import mediapipe as mp
import numpy as np
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ─── Finger-combination → digit mapping ───────────────────────────────────────
# fingers = [thumb, index, middle, ring, pinky]  True = extended

GESTURE_MAP = {
    (False, False, False, False, False): 0,   # fist
    (False, True,  False, False, False): 1,   # index
    (False, True,  True,  False, False): 2,   # index + middle
    (False, True,  True,  True,  False): 3,   # index + middle + ring
    (False, True,  True,  True,  True ): 4,   # four fingers (no thumb)
    (True,  True,  True,  True,  True ): 5,   # all five
    (True,  False, False, False, True ): 6,   # shaka  (thumb + pinky)
    (True,  True,  False, False, True ): 7,   # thumb + index + pinky
    (True,  True,  True,  False, False): 8,   # thumb + index + middle
    (True,  True,  True,  True,  False): 9,   # thumb + index + middle + ring
}

# 100: both hands showing fist simultaneously (detected separately below)


def get_finger_states(lm, is_right: bool) -> tuple:
    """Return (thumb, index, middle, ring, pinky) as booleans."""

    # Thumb: compare tip-x vs IP-x, mirrored for left/right hand
    if is_right:
        thumb_open = lm[4].x < lm[3].x
    else:
        thumb_open = lm[4].x > lm[3].x

    # Other four fingers: tip-y above PIP-y = extended
    index_open  = lm[8].y  < lm[6].y
    middle_open = lm[12].y < lm[10].y
    ring_open   = lm[16].y < lm[14].y
    pinky_open  = lm[20].y < lm[18].y

    return (thumb_open, index_open, middle_open, ring_open, pinky_open)


def fingers_to_digit(states: tuple) -> int:
    """Map finger state tuple to 0-9, or -1 if unknown gesture."""
    return GESTURE_MAP.get(states, -1)


def draw_rounded_rect(img, pt1, pt2, color, radius=15, thickness=-1):
    """Draw a filled rounded rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.circle(overlay, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y2 - radius), radius, color, thickness)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)


def draw_ui(frame, left_digit, right_digit, number, fps):
    h, w = frame.shape[:2]

    # ── semi-transparent top bar ──────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, "Hand Gesture Number Recognition",
                (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}",
                (w - 100, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1)

    # ── left-hand panel ───────────────────────────────────────────────────────
    draw_rounded_rect(frame, (14, 85), (170, 175), (30, 100, 200))
    cv2.putText(frame, "LEFT HAND", (22, 108), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 220, 255), 1)
    cv2.putText(frame, "TENS DIGIT", (22, 126), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (140, 190, 230), 1)
    left_txt = str(left_digit) if left_digit >= 0 else "?"
    cv2.putText(frame, left_txt, (60, 168),
                cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 3)

    # ── right-hand panel ──────────────────────────────────────────────────────
    draw_rounded_rect(frame, (14, 195), (170, 285), (30, 160, 100))
    cv2.putText(frame, "RIGHT HAND", (22, 218), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 255, 210), 1)
    cv2.putText(frame, "UNITS DIGIT", (22, 236), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (140, 230, 190), 1)
    right_txt = str(right_digit) if right_digit >= 0 else "?"
    cv2.putText(frame, right_txt, (60, 278),
                cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255, 255, 255), 3)

    # ── big result box ────────────────────────────────────────────────────────
    box_x, box_y = w - 190, 85
    draw_rounded_rect(frame, (box_x, box_y), (w - 14, box_y + 200), (40, 40, 40))
    cv2.putText(frame, "NUMBER", (box_x + 20, box_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    if number is not None:
        num_str = str(number)
        font_scale = 3.5 if number < 100 else 2.8
        (tw, _), _ = cv2.getTextSize(num_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 4)
        tx = box_x + (176 - tw) // 2
        cv2.putText(frame, num_str, (tx, box_y + 160),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 220, 120), 4)
    else:
        cv2.putText(frame, "---", (box_x + 28, box_y + 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (90, 90, 90), 3)

    # ── hint bar at bottom ────────────────────────────────────────────────────
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 36), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay2, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame,
                "Left hand = tens  |  Right hand = units  |  Both fists = 100  |  Q = quit",
                (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)


def main():
    print("Starting Hand Gesture Number Recognition...")
    print("Press Q to quit.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open camera. Check your webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.70,
        min_tracking_confidence=0.55,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed – exiting.")
                break

            frame = cv2.flip(frame, 1)          # mirror so it feels natural
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            left_digit  = -1
            right_digit = -1

            if results.multi_hand_landmarks:
                for hand_lm, hand_info in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):
                    label    = hand_info.classification[0].label   # "Left" / "Right"
                    is_right = (label == "Right")
                    states   = get_finger_states(hand_lm.landmark, is_right)
                    digit    = fingers_to_digit(states)

                    # Draw skeleton
                    mp_drawing.draw_landmarks(
                        frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # Show digit near wrist
                    wrist = hand_lm.landmark[0]
                    h, w  = frame.shape[:2]
                    wx, wy = int(wrist.x * w), int(wrist.y * h)
                    digit_str = str(digit) if digit >= 0 else "?"
                    cv2.putText(frame, digit_str, (wx - 20, wy + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 100), 3)

                    if label == "Left":
                        left_digit = digit
                    else:
                        right_digit = digit

            # ── compute final number ──────────────────────────────────────────
            number = None

            # Special case: 100 — both hands showing fist (0+0 = 0, but
            # we detect it as a special gesture when both are detected as 0)
            if left_digit == 0 and right_digit == 0:
                number = 100

            elif left_digit >= 0 and right_digit >= 0:
                candidate = left_digit * 10 + right_digit
                if candidate > 0:          # 00 → treated as 100 above
                    number = candidate

            elif right_digit >= 0 and left_digit < 0:
                # Only right hand: single digit 1-9
                if right_digit > 0:
                    number = right_digit

            elif left_digit >= 0 and right_digit < 0:
                # Only left hand: tens only (10,20,...,90)
                if left_digit > 0:
                    number = left_digit * 10

            # ── FPS ───────────────────────────────────────────────────────────
            now      = time.time()
            fps      = 1.0 / (now - prev_time + 1e-9)
            prev_time = now

            draw_ui(frame, left_digit, right_digit, number, fps)
            cv2.imshow("Hand Gesture Numbers (1-100)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    main()
