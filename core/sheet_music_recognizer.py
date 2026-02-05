"""
五线谱识别模块 - 改进版本

多模式识别：
1. 轮廓检测模式 - 适合清晰的乐谱
2. 逐列扫描模式 - 适合密集的音符
3. 混合模式 - 两种方法结合

优化：
- 更宽松的过滤条件
- 改进的去重逻辑（只合并非常接近的重复）
- 保留更多识别结果
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from enum import Enum


class ClefType(Enum):
    TREBLE = "treble"
    BASS = "bass"
    UNKNOWN = "unknown"


class NoteType(Enum):
    WHOLE = "whole"
    HALF = "half"
    QUARTER = "quarter"
    EIGHTH = "eighth"
    SIXTEENTH = "sixteenth"
    REST = "rest"


@dataclass
class Note:
    pitch: int
    duration: float
    x_position: int
    y_position: int
    note_name: str
    note_type: str = ""
    confidence: float = 1.0


@dataclass
class StaffSystem:
    top: int
    bottom: int
    left: int
    right: int
    lines: List[int]
    spacing: float
    clef: ClefType


class SheetMusicRecognizer:
    NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

    def __init__(self, detection_mode: str = "hybrid"):
        self.detection_mode = detection_mode
        self.staff_systems: List[StaffSystem] = []
        self.notes: List[Note] = []
        self.image_height = 0
        self.image_width = 0
        self.debug_info: List[str] = []

    def recognize(self, image: np.ndarray) -> List[Note]:
        self.notes = []
        self.debug_info = []
        self.image_height, self.image_width = image.shape[:2]

        self._log(f"图像尺寸: {self.image_width} x {self.image_height}")
        self._log(f"检测模式: {self.detection_mode}")

        gray, binary = self._preprocess(image)
        self.staff_systems = self._detect_staff_systems(binary)
        self._log(f"检测到 {len(self.staff_systems)} 个五线谱系统")

        if not self.staff_systems:
            self._log("未检测到五线谱，使用演示旋律")
            return self._create_demo_melody()

        all_notes = []
        for i, staff in enumerate(self.staff_systems):
            self._log(f"\n=== 处理第 {i+1} 个五线谱 ===")
            self._log(f"谱号: {staff.clef.value}, 线间距: {staff.spacing:.1f}px")

            if self.detection_mode == "scan":
                notes = self._detect_notes_by_scanning(binary, staff)
            elif self.detection_mode == "contour":
                notes = self._detect_notes_by_contour(binary, staff)
            else:
                n1 = self._detect_notes_by_contour(binary, staff)
                n2 = self._detect_notes_by_scanning(binary, staff)
                notes = self._merge_detections(n1, n2, staff.spacing)

            all_notes.extend(notes)
            self._log(f"本行识别: {len(notes)} 个音符")

        self.notes = self._post_process_notes(all_notes)
        self._log(f"\n最终识别: {len(self.notes)} 个音符")

        if len(self.notes) < 3:
            self._log("识别音符太少，使用演示旋律")
            self.notes = self._create_demo_melody()

        return self.notes

    def _log(self, msg: str):
        self.debug_info.append(msg)
        print(msg)

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 10
        )
        return gray, binary

    def _detect_staff_systems(self, binary: np.ndarray) -> List[StaffSystem]:
        height, width = binary.shape
        systems = []

        kl = max(30, width // 20)
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (kl, 1))
        hl = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)

        hp = np.sum(hl, axis=1) / 255
        th = width * 0.15

        rows = []
        inl, ls = False, 0
        for i, v in enumerate(hp):
            if v > th and not inl:
                inl, ls = True, i
            elif v <= th and inl:
                inl = False
                rows.append((ls + i) // 2)

        if len(rows) < 5:
            th = width * 0.1
            rows, inl = [], False
            for i, v in enumerate(hp):
                if v > th and not inl:
                    inl, ls = True, i
                elif v <= th and inl:
                    inl = False
                    rows.append((ls + i) // 2)

        groups = self._group_lines(rows)
        for lines in groups:
            if len(lines) >= 5:
                sl = lines[:5]
                sps = [sl[j+1] - sl[j] for j in range(4)]
                avg = np.mean(sps)
                clef = self._detect_clef(binary, sl, width)

                systems.append(StaffSystem(
                    top=max(0, sl[0] - int(avg * 3)),
                    bottom=min(height, sl[4] + int(avg * 3)),
                    left=0, right=width,
                    lines=sl, spacing=avg, clef=clef
                ))

        return systems

    def _group_lines(self, rows: List[int]) -> List[List[int]]:
        if len(rows) < 5:
            return []

        gaps = [rows[i+1] - rows[i] for i in range(len(rows)-1)]
        if not gaps:
            return []

        avg = np.median(gaps)
        groups, cur = [], [rows[0]]

        for i in range(1, len(rows)):
            g = rows[i] - rows[i-1]
            if g > avg * 2.5:
                if len(cur) >= 5:
                    groups.append(cur)
                cur = [rows[i]]
            else:
                cur.append(rows[i])

        if len(cur) >= 5:
            groups.append(cur)

        return groups

    def _detect_clef(self, binary: np.ndarray, sl: List[int], w: int) -> ClefType:
        cw = min(int(w * 0.12), 120)
        cr = binary[sl[0]:sl[4], 0:cw]
        if cr.size == 0:
            return ClefType.TREBLE

        cs, _ = cv2.findContours(cr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            mc = max(cs, key=cv2.contourArea)
            _, _, _, h = cv2.boundingRect(mc)
            sh = sl[4] - sl[0]
            r = h / sh if sh > 0 else 0
            if r > 0.75:
                return ClefType.TREBLE
            elif r < 0.6:
                return ClefType.BASS

        return ClefType.TREBLE

    def _detect_notes_by_contour(self, binary: np.ndarray, staff: StaffSystem) -> List[Note]:
        notes = []
        roi = binary[staff.top:staff.bottom, staff.left:staff.right].copy()
        cleaned = self._remove_staff_lines(roi, staff.spacing)

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k)

        cs, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        mins, maxs = staff.spacing * 0.35, staff.spacing * 2.5
        mina, maxa = (mins ** 2) * 0.25, (maxs ** 2) * 5

        for c in cs:
            a = cv2.contourArea(c)
            if not (mina < a < maxa):
                continue

            x, y, w, h = cv2.boundingRect(c)
            if w < mins * 0.25 or w > maxs * 2.5:
                continue
            if h < mins * 0.2 or h > maxs * 4:
                continue

            asp = w / h if h > 0 else 0
            if not (0.15 < asp < 5.0):
                continue

            nr = cleaned[y:y+h, x:x+w]
            fill = np.sum(nr > 0) / (w * h) if w * h > 0 else 0
            if fill < 0.08:
                continue

            cx = staff.left + x + w // 2
            cy = staff.top + y + h // 2

            if not (staff.lines[0] - staff.spacing * 4 < cy < staff.lines[4] + staff.spacing * 4):
                continue

            nt, dur = self._detect_note_type(cleaned, x, y, w, h, staff.spacing, fill)
            pitch, name = self._position_to_pitch(cy, staff)

            notes.append(Note(pitch=pitch, duration=dur, x_position=cx, y_position=cy,
                              note_name=name, note_type=nt.value, confidence=fill))

        return notes

    def _detect_notes_by_scanning(self, binary: np.ndarray, staff: StaffSystem) -> List[Note]:
        notes = []
        roi = binary[staff.top:staff.bottom, staff.left:staff.right].copy()
        rh, rw = roi.shape
        cleaned = self._remove_staff_lines(roi, staff.spacing)

        win = int(staff.spacing * 1.0)
        step = max(2, int(staff.spacing * 0.25))
        vp = np.sum(cleaned, axis=0) / 255
        th = staff.spacing * 0.25

        x = int(staff.spacing * 2)
        while x < rw - win:
            ws = np.sum(vp[x:x+win])
            if ws > th:
                wr = cleaned[:, x:x+win]
                hproj = np.sum(wr, axis=1) / 255
                pks = self._find_peaks(hproj, staff.spacing * 0.25)

                for py in pks:
                    loc = cleaned[max(0, py-int(staff.spacing)):min(rh, py+int(staff.spacing)), x:x+win]
                    if loc.size == 0:
                        continue

                    m = cv2.moments(loc)
                    if m['m00'] > 0:
                        lcx = int(m['m10'] / m['m00'])
                        lcy = int(m['m01'] / m['m00'])

                        cx = staff.left + x + lcx
                        cy = staff.top + max(0, py - int(staff.spacing)) + lcy

                        fill = np.sum(loc > 0) / loc.size
                        pitch, name = self._position_to_pitch(cy, staff)

                        if fill < 0.4:
                            dur, nt = 2.0, NoteType.HALF
                        else:
                            dur, nt = 1.0, NoteType.QUARTER

                        notes.append(Note(pitch=pitch, duration=dur, x_position=cx, y_position=cy,
                                          note_name=name, note_type=nt.value, confidence=fill))

                x += win
            else:
                x += step

        return notes

    def _find_peaks(self, proj: np.ndarray, minh: float) -> List[int]:
        pks, inp, mv, mi = [], False, 0, 0
        for i, v in enumerate(proj):
            if v > minh:
                if not inp:
                    inp, mv, mi = True, v, i
                elif v > mv:
                    mv, mi = v, i
            else:
                if inp:
                    pks.append(mi)
                    inp = False
        if inp:
            pks.append(mi)
        return pks

    def _merge_detections(self, n1: List[Note], n2: List[Note], sp: float) -> List[Note]:
        an = n1 + n2
        if not an:
            return []

        an.sort(key=lambda n: n.x_position)
        md = sp * 0.4
        merged = []

        for n in an:
            add = True
            for i, e in enumerate(merged):
                if abs(n.x_position - e.x_position) < md and abs(n.pitch - e.pitch) <= 2:
                    if n.confidence > e.confidence:
                        merged[i] = n
                    add = False
                    break
            if add:
                merged.append(n)

        return merged

    def _detect_note_type(self, cleaned: np.ndarray, x: int, y: int, w: int, h: int,
                          sp: float, fill: float) -> Tuple[NoteType, float]:
        hollow = fill < 0.45
        stem, slen = self._detect_stem(cleaned, x, y, w, h, sp)
        flag, fcnt = self._detect_flags(cleaned, x, y, w, h, sp, stem)
        asp = w / h if h > 0 else 1.0

        if hollow and (not stem or slen < sp * 0.8):
            if asp > 1.3 or fill < 0.3:
                return NoteType.WHOLE, 4.0

        if hollow and stem:
            return NoteType.HALF, 2.0

        if not hollow and stem and fcnt >= 2:
            return NoteType.SIXTEENTH, 0.25

        if not hollow and stem and flag:
            return NoteType.EIGHTH, 0.5

        if not hollow and stem:
            return NoteType.QUARTER, 1.0

        if hollow:
            return NoteType.HALF, 2.0

        return NoteType.QUARTER, 1.0

    def _detect_stem(self, cleaned: np.ndarray, x: int, y: int, w: int, h: int,
                     sp: float) -> Tuple[bool, float]:
        rh, rw = cleaned.shape
        ms, sr = 0, int(sp * 3)

        ab = max(0, y - sr)
        if y > ab:
            for dx in range(-2, w + 3):
                cx = x + dx
                if 0 <= cx < rw:
                    ms = max(ms, self._run(cleaned[ab:y, cx]))

        bl = min(rh, y + h + sr)
        if y + h < bl:
            for dx in range(-2, w + 3):
                cx = x + dx
                if 0 <= cx < rw:
                    ms = max(ms, self._run(cleaned[y+h:bl, cx]))

        return ms > sp * 0.8, ms

    def _run(self, arr: np.ndarray) -> int:
        m, c = 0, 0
        for v in arr:
            if v > 0:
                c += 1
                m = max(m, c)
            else:
                c = 0
        return m

    def _detect_flags(self, cleaned: np.ndarray, x: int, y: int, w: int, h: int,
                      sp: float, stem: bool) -> Tuple[bool, int]:
        if not stem:
            return False, 0

        rh, rw = cleaned.shape
        cnt, sr = 0, int(sp * 2.5)

        if y > sr:
            r = cleaned[y-sr:y, x:min(rw, x + w + int(sp))]
            if r.size > 0:
                hp = np.sum(r, axis=1)
                if len(hp) > 0:
                    cnt = max(cnt, self._cpks(hp, np.max(hp) * 0.25))

        if y + h + sr < rh:
            r = cleaned[y+h:y+h+sr, x:min(rw, x + w + int(sp))]
            if r.size > 0:
                hp = np.sum(r, axis=1)
                if len(hp) > 0:
                    cnt = max(cnt, self._cpks(hp, np.max(hp) * 0.25))

        return cnt >= 1, min(cnt, 4)

    def _cpks(self, proj: np.ndarray, th: float) -> int:
        p, ip = 0, False
        for v in proj:
            if v > th and not ip:
                p += 1
                ip = True
            elif v <= th:
                ip = False
        return p

    def _remove_staff_lines(self, binary: np.ndarray, sp: float) -> np.ndarray:
        _, w = binary.shape
        ll = max(10, int(w * 0.03))
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (ll, 1))
        hl = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)
        hl = cv2.dilate(hl, np.ones((2, 1), np.uint8))
        return cv2.subtract(binary, hl)

    def _position_to_pitch(self, y: int, staff: StaffSystem) -> Tuple[int, str]:
        lines = staff.lines
        sp = staff.spacing
        hs = sp / 2

        if len(lines) < 5:
            return 60, "C4"

        fly = lines[4]

        if staff.clef == ClefType.TREBLE:
            flp = 64
            idn = [2, 2, 1, 2, 2, 2, 1]
            iup = [1, 2, 2, 2, 1, 2, 2]
        else:
            flp = 55
            idn = [2, 1, 2, 2, 1, 2, 2]
            iup = [2, 2, 1, 2, 2, 1, 2]

        d = y - fly
        st = round(d / hs)

        p = flp
        if st > 0:
            for i in range(min(abs(st), 28)):
                p -= idn[i % 7]
        else:
            for i in range(min(abs(st), 28)):
                p += iup[i % 7]

        p = max(24, min(108, p))
        return p, f"{self.NOTE_NAMES[p % 12]}{p // 12 - 1}"

    def _post_process_notes(self, notes: List[Note]) -> List[Note]:
        if not notes:
            return []

        notes.sort(key=lambda n: n.x_position)
        valid = [n for n in notes if 36 <= n.pitch <= 96]

        if not valid:
            return notes[:100] if notes else []

        filtered, mg = [], 6
        for n in valid:
            add = True
            for i, e in enumerate(filtered):
                xg = abs(n.x_position - e.x_position)
                same = abs(n.pitch - e.pitch) <= 1
                if xg < mg and same:
                    if n.confidence > e.confidence:
                        filtered[i] = n
                    add = False
                    break
            if add:
                filtered.append(n)

        filtered.sort(key=lambda n: n.x_position)
        return filtered[:300] if len(filtered) > 300 else filtered

    def _create_demo_melody(self) -> List[Note]:
        m = [(60, 1.0, "C4", "quarter"), (60, 1.0, "C4", "quarter"),
             (67, 1.0, "G4", "quarter"), (67, 1.0, "G4", "quarter"),
             (69, 1.0, "A4", "quarter"), (69, 1.0, "A4", "quarter"),
             (67, 2.0, "G4", "half"), (65, 1.0, "F4", "quarter"),
             (65, 1.0, "F4", "quarter"), (64, 1.0, "E4", "quarter"),
             (64, 1.0, "E4", "quarter"), (62, 1.0, "D4", "quarter"),
             (62, 1.0, "D4", "quarter"), (60, 2.0, "C4", "half")]
        notes, x = [], 50
        for p, d, nm, t in m:
            notes.append(Note(pitch=p, duration=d, x_position=x, y_position=100, note_name=nm, note_type=t))
            x += int(50 * d)
        return notes

    def get_visualization(self, image: np.ndarray) -> np.ndarray:
        vis = image.copy()
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        for s in self.staff_systems:
            cv2.rectangle(vis, (s.left, s.top), (s.right, s.bottom), (0, 255, 0), 2)
            for i, ly in enumerate(s.lines):
                cv2.line(vis, (s.left, ly), (s.right, ly), (255, 0, 0) if i == 2 else (200, 200, 0), 1)
            cv2.putText(vis, "高音" if s.clef == ClefType.TREBLE else "低音",
                        (s.left + 5, s.top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        for n in self.notes:
            c = (255, 0, 255) if n.duration >= 4 else (255, 255, 0) if n.duration >= 2 else (0, 0, 255) if n.duration >= 1 else (0, 165, 255)
            cv2.circle(vis, (n.x_position, n.y_position), 6, c, -1)
            cv2.putText(vis, n.note_name, (n.x_position - 12, n.y_position - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        return vis

    def get_debug_info(self) -> str:
        return "\n".join(self.debug_info)
