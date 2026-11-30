import cv2
import numpy as np
from voice import StringVoice
from pyo import WGVerb, Disto, ButHP, ButLP


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


class String:
    def __init__(self, c):
        self.c = np.array(c)  # np array of form [[start_x, start_y], [end_x, end_y]]
        self.k = 30000  # strength of the springs
        self.rest_length = 20
        self.damping = .98
        self.generate_points()
        self.string_pos_prev = self.string_pos.copy()
        self.v = np.zeros(shape=self.string_pos.shape)
        self.a = np.zeros(shape=self.string_pos.shape)
        self.voice = StringVoice(400)

    def set_pitch(self):
        normal_length = (len(self.string_pos)-1) * (self.rest_length-2)
        actual_length = np.linalg.norm(self.string_pos[-1] - self.string_pos[0])
        tension = (actual_length - normal_length) / len(self.string_pos)
        self.voice.set_pitch(max(1, int(tension*30)))

    def generate_points(self):
        delta = self.c[1] - self.c[0]
        l = np.linalg.norm(delta)
        n = max(1, round(l/self.rest_length))
        self.string_pos = self.c[0] + np.arange(n+1)[:, None] * (self.rest_length / l) * delta
        self.string_pos[-1] = self.c[1]

    def apply_physics(self, dt, finger, finger_prev):
        self.a.fill(0)
        d = self.string_pos[1:] - self.string_pos[:-1]
        dist = np.linalg.norm(d, axis=1)
        safe_dist = np.maximum(dist, 1e-12)
        scale = self.k * (dist - self.rest_length + 2.0) / safe_dist
        F = scale[:, None] * d
        self.a[1:]  -= F
        self.a[:-1] += F
    
        self.a[0].fill(0)
        self.a[-1].fill(0)

        U = finger - finger_prev
        for i in range(len(self.string_pos) - 1):
                R = self.string_pos[i+1] - self.string_pos[i]
                den = cross(R, U)
                if abs(den) < 0.001: continue
                t = cross((finger_prev - self.string_pos[i]), U) / den
                s = cross((finger_prev - self.string_pos[i]), R) / den
                if 0 <= t <= 1 and 0 <= s <= 1:
                    self.a[i] += U * 1000
                    self.a[i+1] += U * 1000
                    amp = float(min(1.0, np.linalg.norm(U)/200))
                    normal_length = (len(self.string_pos)-1) * (self.rest_length-2)
                    actual_length = np.linalg.norm(self.string_pos[-1] - self.string_pos[0])
                    tension = (actual_length - normal_length) / len(self.string_pos)
                    if int(tension*30) > 30:
                        self.voice.pluck(max(1, int(tension*30)), amp)
                    # play_note(400, amp)
                    break
    
        self.a[0].fill(0)
        self.a[-1].fill(0)
    
        self.v[:] = (self.string_pos - self.string_pos_prev) * self.damping
        self.string_pos_prev[:] = self.string_pos
        self.string_pos += self.v + self.a * (dt ** 2)
        self.string_pos[0] = self.c[0]
        self.string_pos[-1] = self.c[-1]
        self.string_pos_prev[0] = self.c[0]
        self.string_pos_prev[-1] = self.c[1]

    def draw(self, frame, dt, finger, finger_prev):
        self.string_pos[0] = self.c[0]
        self.string_pos[-1] = self.c[1]
        p_vec = np.array((-self.c[0][1] + self.c[1][1], self.c[0][0] - self.c[1][0]), dtype=float)
        p_vec /= np.linalg.norm(p_vec)
        start = [self.c[0] - p_vec*10, self.c[0]+p_vec*10]
        end = [self.c[1] - p_vec*10, self.c[1]+p_vec*10]
        self.apply_physics(dt, finger, finger_prev)
        frame = cv2.line(frame, start[0].astype(int), start[1].astype(int), (255, 255, 255), 2)
        frame = cv2.line(frame, end[0].astype(int), end[1].astype(int), (255, 255, 255), 2)
        cv2.polylines(frame, [self.string_pos.astype(int)], False, (255, 255, 255), 1)
        return frame


class StringBatch:
    def __init__(self):
        self.frame = None
        self.detection = None

        self.lines = []
        self.activated = 0  # to prevent a short misread to ruin everything
        self.moving = 0  # check if one hand is already moving a node. if it is, the other hand can't do anything
        self.ioobm = None  # index of object being moved
        self.output = None

        self.right = np.zeros(2)
        self.right_prev = np.zeros(2)
        self.left = np.zeros(2)
        self.left_prev = np.zeros(2)
        self.dry = None

    def analyze(self, height, width):
        self.right_prev = self.right.copy()
        self.left_prev = self.left.copy()
        hand_landmarks_list = self.detection.hand_landmarks
        handedness_list = self.detection.handedness
        active = []
        for idx in range(len(handedness_list)):
            thumb = hand_landmarks_list[idx][4]
            index = hand_landmarks_list[idx][8]
            if handedness_list[idx][0].index == 1:  # right hand
                self.right = np.array([hand_landmarks_list[idx][8].x*width, hand_landmarks_list[idx][8].y*height])
            if handedness_list[idx][0].index == 0:  # left hand
                self.left = np.array([hand_landmarks_list[idx][8].x*width, hand_landmarks_list[idx][8].y*height])
            dist = np.sqrt((thumb.x - index.x) ** 2 + (thumb.y - index.y) ** 2)


            wrist = hand_landmarks_list[idx][0]
            base = hand_landmarks_list[idx][5]
            c_dist = np.sqrt((wrist.x - base.x) ** 2 + (wrist.y - base.y) ** 2)

            if dist/c_dist * 10 < 3:
                pos = (int((thumb.x * width + index.x * width) / 2), int((thumb.y * height + index.y * height) / 2))
                self.frame = cv2.circle(self.frame, pos, 10, (255, 255, 255), 3)

                active.append(pos)
        if len(active) == 2:
            if self.activated and self.lines:
                self.activated = 3
                self.lines[-1].c = np.asarray(active, dtype=float)
            else:
                new = String(active)
                self.lines.append(new)
                self.dry = self.lines[0].voice.signal
                for line in self.lines[1:]:
                    self.dry = self.dry + line.voice.signal

                preamp = self.dry * 5.5
                distorted = Disto(
                    preamp,
                    drive=0.95,
                    slope=0.85
                )

                tight = ButHP(
                    distorted,
                    freq=90
                )

                metal = ButLP(
                    tight,
                    freq=4800,
                    mul=0.18
                )
            
                reverb = WGVerb(
                    metal,
                    feedback=0.4,
                    cutoff=2600,
                    bal=1.0,       # Wet signal only
                    mul=0.04
                )
            
                self.output = (metal + reverb).mix(2).out()
                self.activated = 3
        elif len(active) == 1:
            if self.moving and self.ioobm is not None:
                self.lines[self.ioobm[0]].c[self.ioobm[1]] = active[0]
                self.lines[self.ioobm[0]].set_pitch()
                self.moving = 3
            else:
                for i in range(len(self.lines)):
                    start = self.lines[i].c[0]
                    end = self.lines[i].c[1]

                    if (active[0][0] - start[0]) ** 2 + (active[0][1] - start[1]) ** 2 < 100:
                        self.ioobm = (i, 0)
                        self.moving = 3
                        break
                    if (active[0][0] - end[0]) ** 2 + (active[0][1] - end[1]) ** 2 < 100:
                        self.ioobm = (i, 1)
                        self.moving = 3
                        break
        else:
            if self.moving:
                self.moving -= 1
            if self.activated:
                self.activated -= 1

    def draw_ocsillating(self):
        dt = 1/240
        for line in self.lines:
            for _ in range(4):
                self.frame = line.draw(self.frame, dt, self.right, self.right_prev)

    def generate_lines(self, frame, detection, height, width):
        self.frame = frame
        self.detection = detection
        self.analyze(height, width)
        self.draw_ocsillating()
        return self.frame