"""
Air Theremin - play music with your hands using just a webcam.

  Right half of the screen  -> PITCH hand: raise / lower your index finger
  Left half of the screen   -> VOLUME hand: widen / close thumb-index gap
                               (no volume hand = medium volume)

Keys:  1 = sine   2 = triangle   3 = warm (default)
       S = toggle scale snap (pentatonic)   Q / Esc = quit

Install:  pip install opencv-python numpy sounddevice mediapipe==0.10.14
"""
import math
import time

import cv2
import numpy as np
import sounddevice as sd
import mediapipe as mp

SAMPLE_RATE = 44100
BLOCK = 512
MIDI_LOW, MIDI_HIGH = 48, 84          # C3 .. C6 (three octaves)
PENTATONIC = [0, 2, 4, 7, 9]          # C major pentatonic - always sounds musical
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ALLOWED = [m for m in range(MIDI_LOW, MIDI_HIGH + 1) if m % 12 in PENTATONIC]


def midi_to_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def midi_to_name(m):
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def midi_to_y(m, h):
    t = (m - MIDI_LOW) / (MIDI_HIGH - MIDI_LOW)
    return int((0.9 - t * 0.8) * h)


class Synth:
    """Phase-continuous oscillator with glide, so there are no clicks."""

    def __init__(self):
        self.target_freq = midi_to_freq(60)
        self.target_amp = 0.0
        self.freq = self.target_freq
        self.amp = 0.0
        self.phase = 0.0
        self.wave = "warm"

    def callback(self, outdata, frames, time_info, status):
        new_freq = self.freq + (self.target_freq - self.freq) * 0.25
        new_amp = self.amp + (self.target_amp - self.amp) * 0.2
        freqs = np.linspace(self.freq, new_freq, frames, endpoint=False)
        amps = np.linspace(self.amp, new_amp, frames, endpoint=False)
        phases = self.phase + np.cumsum(2 * np.pi * freqs / SAMPLE_RATE)
        self.phase = phases[-1] % (2 * np.pi)
        self.freq, self.amp = new_freq, new_amp

        if self.wave == "sine":
            w = np.sin(phases)
        elif self.wave == "triangle":
            w = (2 / np.pi) * np.arcsin(np.sin(phases))
        else:  # warm: sine plus a few harmonics
            w = (np.sin(phases) + 0.35 * np.sin(2 * phases) + 0.15 * np.sin(3 * phases)) / 1.5
        outdata[:, 0] = (0.35 * amps * w).astype(np.float32)


def main():
    synth = Synth()
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=2, model_complexity=0,
                           min_detection_confidence=0.6, min_tracking_confidence=0.5)
    draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    snap = True
    pitch_y = None
    vol = 0.0
    midi = 60
    prev, fps = time.time(), 0.0

    with sd.OutputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK, channels=1,
                         dtype="float32", callback=synth.callback):
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read from webcam.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # Split hands by screen side (more reliable than handedness labels)
            pitch_hand = vol_hand = None
            if res.multi_hand_landmarks:
                for lm in res.multi_hand_landmarks:
                    draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
                    if lm.landmark[0].x > 0.5:
                        pitch_hand = lm
                    else:
                        vol_hand = lm

            # Guide lines for playable notes
            for m in ALLOWED:
                y = midi_to_y(m, h)
                cv2.line(frame, (w // 2, y), (w - 50, y), (90, 90, 90), 1)
                cv2.putText(frame, midi_to_name(m), (w - 45, y + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
            cv2.line(frame, (w // 2, 0), (w // 2, h), (120, 120, 120), 1)

            # Pitch: height of index fingertip
            if pitch_hand:
                y = pitch_hand.landmark[8].y
                pitch_y = y if pitch_y is None else 0.6 * pitch_y + 0.4 * y
                t = float(np.clip((0.9 - pitch_y) / 0.8, 0, 1))
                midi = MIDI_LOW + t * (MIDI_HIGH - MIDI_LOW)
                if snap:
                    midi = min(ALLOWED, key=lambda n: abs(n - midi))
                synth.target_freq = midi_to_freq(midi)
                tip = pitch_hand.landmark[8]
                cv2.circle(frame, (int(tip.x * w), int(tip.y * h)), 12, (0, 220, 255), -1)

            # Volume: thumb-index gap, normalised by hand size
            if vol_hand:
                p = vol_hand.landmark
                d = math.dist((p[4].x * w, p[4].y * h), (p[8].x * w, p[8].y * h))
                size = math.dist((p[0].x * w, p[0].y * h), (p[9].x * w, p[9].y * h)) + 1e-6
                target = float(np.clip((d / size - 0.25) / 0.85, 0, 1))
            else:
                target = 0.7
            vol = 0.7 * vol + 0.3 * target
            synth.target_amp = vol if pitch_hand else 0.0

            # Volume bar
            bar_h = int(synth.target_amp * (h - 120))
            cv2.rectangle(frame, (20, h - 60 - (h - 120)), (45, h - 60), (80, 80, 80), 1)
            cv2.rectangle(frame, (20, h - 60 - bar_h), (45, h - 60), (0, 200, 120), -1)
            cv2.putText(frame, "VOL", (14, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Current note and status
            if pitch_hand:
                label = f"{midi_to_name(midi)}  {midi_to_freq(midi):.0f} Hz"
                cv2.putText(frame, label, (w // 2 - 110, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 2)
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
            prev = now
            status = f"wave: {synth.wave} | snap: {'on' if snap else 'off'} | {fps:.0f} FPS"
            cv2.putText(frame, status, (70, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Air Theremin", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                snap = not snap
            if key == ord("1"):
                synth.wave = "sine"
            if key == ord("2"):
                synth.wave = "triangle"
            if key == ord("3"):
                synth.wave = "warm"

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
