# Hand Gesture Number Recognition (1–100)

Recognizes numbers **1 to 100** from your webcam using hand gestures.  
Built with **MediaPipe Hands** + **OpenCV**.

---

## How it works

| Hand | Role | Example |
|------|------|---------|
| Left hand | **Tens digit** (0–9) | Show "3" → means 30s |
| Right hand | **Units digit** (0–9) | Show "7" → means 7 |
| Combined | Left × 10 + Right | 3 + 7 → **37** |
| Both fists | Special: **100** | ✊✊ |

---

## Gesture Guide (same for both hands)

| Gesture | Number | Fingers extended |
|---------|--------|-----------------|
| ✊ Fist | 0 | None |
| ☝️ Index | 1 | Index |
| ✌️ Peace | 2 | Index + Middle |
| 🤟 Three | 3 | Index + Middle + Ring |
| 🖐 Four | 4 | Index + Middle + Ring + Pinky |
| ✋ Five | 5 | All five |
| 🤙 Shaka | 6 | Thumb + Pinky |
| 🤘 Rock | 7 | Thumb + Index + Pinky |
| 🤌 Eight | 8 | Thumb + Index + Middle |
| 🖖 Nine | 9 | Thumb + Index + Middle + Ring |

---

## Examples

- **Single digit (1–9)**: Right hand only → show gesture for that digit
- **Tens (10, 20 … 90)**: Left hand only → show gesture for tens digit
- **Any two-digit number**: Both hands → left = tens, right = units
- **100**: Both fists (✊✊)

---

## Setup

```bash
# 1. Clone / download this folder

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python gesture_number.py
```

Press **Q** to quit.

---

## Requirements

- Python 3.9+
- Webcam
- Good lighting (front-lit, plain background works best)

---

## Tips for best accuracy

- Keep your hand **30–60 cm** from the camera
- Make sure fingers are clearly **separated** and not overlapping
- Use a **plain background** (not cluttered)
- Good **front lighting** helps; avoid backlight

---

## Project structure

```
gesture_numbers/
├── gesture_number.py   # Main app
├── requirements.txt    # Dependencies
└── README.md           # This file
```
