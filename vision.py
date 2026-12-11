"""
vision.py — Capture d'écran rapide (mss), prétraitement OpenCV, template matching et détecteurs OCR.

Regroupe :
  • ScreenCapture          — Capture rapide thread-safe via mss (avec fallback PIL.ImageGrab)
  • Prétraitement OpenCV   — Détection HSV des cartes blanches, CLAHE, netteté unifiée
  • SuitTemplateMatcher    — Reconnaissance robuste des enseignes (♠ ♥ ♦ ♣) par corrélation
  • BlackjackVisionDetector
  • PokerVisionDetector    — Cartes, enseignes, adversaires, pot, boutons d'action et tapis
  • DrawPokerVisionDetector — Main de 5 cartes de gauche à droite (rangs + enseignes)
"""

import os
import re
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageGrab

from blackjack_engine import RANK_VALUES as BJ_RANK_VALUES
from poker_engine import RANK_ORDER as POKER_RANK_ORDER

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

_OCR_LOCK = threading.Lock()
_SHARED_OCR = None
_WARMUP_STARTED = False

_BJ_NON_ALNUM_RE = re.compile(r'[^A-Za-z0-9]+')
_PK_SUIT_RE = re.compile(r'[\u2660\u2665\u2666\u2663\u2664\u2661\u2662\u2667\s.,:;|`\'"]+')
_ACCENT_TRANS = str.maketrans("àâäéèêëîïôöùûüç", "aaaeeeeiioouuuc")


def get_shared_ocr():
    """Retourne une instance partagée et initialisée de manière thread-safe de RapidOCR."""
    global _SHARED_OCR
    if _SHARED_OCR is None:
        with _OCR_LOCK:
            if _SHARED_OCR is None:
                from rapidocr_onnxruntime import RapidOCR
                _SHARED_OCR = RapidOCR(
                    use_cls=False,
                    det_limit_type='max',
                    det_limit_side_len=640,
                )
    return _SHARED_OCR


def warmup_ocr_async() -> None:
    """Préchauffe RapidOCR dans un thread daemon pour éviter la latence au premier scan."""
    global _WARMUP_STARTED
    if _WARMUP_STARTED:
        return
    _WARMUP_STARTED = True

    def _bg():
        try:
            ocr = get_shared_ocr()
            warm = np.full((160, 260, 3), 245, dtype=np.uint8)
            cv2.putText(warm, "A", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
            cv2.putText(warm, "K", (120, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
            ocr(warm)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


# ==============================================================================
# 1. Capture d'écran rapide (mss thread-local)
# ==============================================================================

class ScreenCapture:
    """Abstraction de capture d'écran : mss (rapide, thread-local) ou PIL.ImageGrab."""

    def __init__(self, use_mss: bool = True):
        self._use_mss = bool(use_mss and self._has_mss())
        self._tls = threading.local()
        self.last_backend = "none"

    @staticmethod
    def _has_mss() -> bool:
        try:
            import mss  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_mss(self):
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            import mss
            factory = getattr(mss, "MSS", mss.mss)
            sct = factory()
            self._tls.sct = sct
        return sct

    def grab(self) -> Image.Image:
        """Capture l'écran principal et retourne une PIL Image RGB."""
        if self._use_mss:
            try:
                sct = self._get_mss()
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                raw = sct.grab(monitor)
                img = Image.frombytes('RGB', raw.size, raw.bgra, 'raw', 'BGRX')
                self.last_backend = "mss"
                return img
            except Exception:
                self._tls.sct = None
        self.last_backend = "pil"
        return ImageGrab.grab().convert('RGB')


# ==============================================================================
# 2. Prétraitement OpenCV unifié (cartes blanches HSV + CLAHE)
# ==============================================================================

def crop_box(full_img: Image.Image, box, default_fracs: tuple[float, float, float, float]) -> Image.Image:
    """Découpe une zone (x0, y0, x1, y1) ou des fractions (0..1) dans full_img."""
    w, h = full_img.size
    if box is not None:
        x0, y0, x1, y1 = box
    else:
        x0, y0, x1, y1 = (
            w * default_fracs[0],
            h * default_fracs[1],
            w * default_fracs[2],
            h * default_fracs[3],
        )
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    return full_img.crop((x0, y0, x1, y1))


def _split_overlapping_card_blocks(blocks: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Découpe les blocs blancs fusionnés (cartes chevauchées) en emplacements individuels."""
    slots: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in blocks:
        bw = x1 - x0
        bh = y1 - y0
        if bh > 0 and bw > 1.05 * bh:
            n_est = max(2, min(5, int(round(bw / (0.72 * bh)))))
            step = bw / n_est
            for idx in range(n_est):
                sx0 = int(round(x0 + idx * step))
                sx1 = int(round(x0 + (idx + 1) * step))
                if sx1 - sx0 >= 16:
                    slots.append((sx0, y0, sx1, y1))
        else:
            slots.append((x0, y0, x1, y1))
    return slots


def _trim_white_with_offset(sub_rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Recadre sur le fond blanc réel de la carte en conservant le décalage (ox, oy)."""
    if sub_rgb.size == 0 or sub_rgb.shape[0] < 5 or sub_rgb.shape[1] < 5:
        return sub_rgb, 0, 0
    for thr in (155, 125):
        is_card = (sub_rgb[:, :, 0] > thr) & (sub_rgb[:, :, 1] > thr) & (sub_rgb[:, :, 2] > thr)
        r_in = np.where(np.sum(is_card, axis=1) >= max(3, int(sub_rgb.shape[1] * 0.20)))[0]
        c_in = np.where(np.sum(is_card, axis=0) >= max(3, int(sub_rgb.shape[0] * 0.20)))[0]
        if len(r_in) >= 5 and len(c_in) >= 5:
            ry0, ry1 = int(r_in.min()), int(r_in.max()) + 1
            cx0, cx1 = int(c_in.min()), int(c_in.max()) + 1
            return sub_rgb[ry0:ry1, cx0:cx1], cx0, ry0
    return sub_rgb, 0, 0


def _recognize_missed_slot_rank(
    raw_arr: np.ndarray,
    sx0: float,
    sy0: float,
    sx1: float,
    sy1: float,
    parse_fn,
    conf_threshold: float,
) -> tuple[dict, float] | None:
    """
    Reconnait le rang d'une carte manquée en passe 1 en isolant le glyphe dans le coin
    haut-gauche et en appelant RapidOCR en mode reconnaissance directe (use_det=False).
    """
    h_img, w_img = raw_arr.shape[:2]
    sw = max(1.0, sx1 - sx0)
    sh = max(1.0, sy1 - sy0)
    cx0 = max(0, int(sx0) - 4)
    cy0 = max(0, int(sy0) - 2)
    cx1 = min(w_img, int(sx0 + sw * 0.72))
    cy1 = min(h_img, int(sy0 + sh * 0.56))
    if cx1 - cx0 < 12 or cy1 - cy0 < 12:
        return None

    corner_rgb = raw_arr[cy0:cy1, cx0:cx1]
    sub, ox, oy = _trim_white_with_offset(corner_rgb)
    sh_c, sw_c = sub.shape[:2]
    if sh_c >= 12 and sw_c >= 10:
        min_ch = np.min(sub, axis=2).astype(np.uint8)
        bg = float(np.percentile(min_ch, 90))
        if bg >= 130.0:
            ot, _ = cv2.threshold(min_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ink = (min_ch < min(210, ot + 5)).astype(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(ink)
            boxes: list[tuple[int, int, int, int]] = []
            for idx in range(1, n_lbl):
                x, y, cw, ch, area = (int(v) for v in stats[idx])
                if (
                    area >= 15
                    and ch >= max(10, int(sh_c * 0.20))
                    and ch < int(sh_c * 0.75)
                    and cw < int(sw_c * 0.85)
                    and y < sh_c * 0.52
                ):
                    boxes.append((x, y, x + cw, y + ch))

            if boxes:
                boxes.sort(key=lambda b: (b[1], b[0]))
                rx0, ry0, rx1, ry1 = boxes[0]
                for bx0, by0, bx1, by1 in boxes[1:]:
                    if (
                        abs(by0 - ry0) <= max(6, (ry1 - ry0) * 0.35)
                        and (bx0 - rx1) <= (ry1 - ry0) * 0.55
                        and bx0 >= rx0
                    ):
                        rx0, ry0, rx1, ry1 = min(rx0, bx0), min(ry0, by0), max(rx1, bx1), max(ry1, by1)

                glyph = sub[max(0, ry0 - 3):min(sh_c, ry1 + 3), max(0, rx0 - 3):min(sw_c, rx1 + 3)]
                if glyph.size > 0:
                    glyph_pad = cv2.copyMakeBorder(
                        glyph, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(245, 245, 245)
                    )
                    rec_res, _ = get_shared_ocr()(glyph_pad, use_det=False, use_cls=False, use_rec=True)
                    for item in (rec_res or []):
                        if not item or len(item) < 2:
                            continue
                        rank = parse_fn(str(item[0]).strip())
                        try:
                            conf = float(item[1])
                        except (TypeError, ValueError):
                            continue
                        if rank is not None and conf >= conf_threshold:
                            raw_bh = max(8.0, float(ry1 - ry0))
                            pad_y = 0.12 * raw_bh
                            gx0 = float(cx0 + ox + rx0)
                            gy0 = max(0.0, float(cy0 + oy + ry0) - pad_y)
                            gx1 = float(cx0 + ox + rx1)
                            gy1 = min(float(h_img), float(cy0 + oy + ry1) + pad_y)
                            return ({
                                'rank': rank,
                                'tx0': gx0,
                                'tx1': gx1,
                                'y0': gy0,
                                'y1': gy1,
                                'cx': 0.5 * (gx0 + gx1),
                                'cy': 0.5 * (gy0 + gy1),
                                'bh': max(8.0, gy1 - gy0),
                                'conf': conf,
                                'on_card': True,
                            }, conf)

    # Secours secondaire : OCR classique sur le coin agrandi 1.5x
    c_scale = 1.5
    c_up = cv2.resize(
        corner_rgb,
        (max(1, int(round(corner_rgb.shape[1] * c_scale))), max(1, int(round(corner_rgb.shape[0] * c_scale)))),
        interpolation=cv2.INTER_CUBIC,
    )
    c_res, _ = get_shared_ocr()(preprocess_card_crop(c_up))
    for item in (c_res or []):
        if not item or len(item) < 3:
            continue
        box, text, score = item[0], item[1], item[2]
        try:
            conf = float(score)
        except (TypeError, ValueError):
            continue
        if conf < conf_threshold:
            continue
        tokens = str(text).strip().split()
        if not tokens:
            continue
        rank = parse_fn(tokens[0])
        if rank is None:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x0, x1 = float(min(xs)), float(max(xs))
        y0, y1 = float(min(ys)), float(max(ys))
        if not is_on_white_card(c_up, x0, y0, x1, y1):
            continue
        gx0 = cx0 + x0 / c_scale
        gx1 = cx0 + x1 / c_scale
        gy0 = cy0 + y0 / c_scale
        gy1 = cy0 + y1 / c_scale
        return ({
            'rank': rank,
            'tx0': gx0,
            'tx1': gx1,
            'y0': gy0,
            'y1': gy1,
            'cx': 0.5 * (gx0 + gx1),
            'cy': 0.5 * (gy0 + gy1),
            'bh': max(8.0, gy1 - gy0),
            'conf': conf,
            'on_card': True,
        }, conf)
    return None


def find_white_card_blocks(pil_img: Image.Image) -> list[tuple[int, int, int, int]]:
    """
    Détecte les blocs rectangulaires de cartes blanches actives via conversion HSV
    et contours OpenCV (ignore les badges sombres/colorés et le tapis).
    """
    arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 28 or w < 20:
        return []

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 175)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= 20 and bh >= 28 and (bw * bh) >= 550:
            blocks.append((x, y, x + bw, y + bh))

    blocks.sort(key=lambda b: (b[0], b[1]))
    return blocks


def is_on_white_card(rgb_arr: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Vérifie via HSV si une détection OCR repose sur le fond blanc lumineux d'une carte."""
    h, w = rgb_arr.shape[:2]
    px0, py0 = max(0, int(x0) - 4), max(0, int(y0) - 4)
    px1, py1 = min(w, int(x1) + 4), min(h, int(y1) + 4)
    if px1 <= px0 or py1 <= py0:
        return False
    patch = np.clip(rgb_arr[py0:py1, px0:px1], 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    p75_v = float(np.percentile(v_ch, 75))
    white_frac = float(np.mean((s_ch <= 75) & (v_ch >= 175)))
    return p75_v >= 175.0 and white_frac >= 0.28


def preprocess_card_crop(rgb_arr: np.ndarray) -> np.ndarray:
    """Amélioration uniforme OpenCV pour les cartes (CLAHE léger sur L + unsharp mask)."""
    img_u8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    blur = cv2.GaussianBlur(merged, (0, 0), 1.0)
    return cv2.addWeighted(merged, 1.35, blur, -0.35, 0)


def preprocess_ui_crop(rgb_arr: np.ndarray) -> np.ndarray:
    """Prétraitement OpenCV uniforme et rapide pour les zones texte (pot, boutons, tapis)."""
    img_u8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)
    h, w = img_u8.shape[:2]
    if h < 100 and w < 220:
        img_u8 = cv2.resize(img_u8, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        h, w = img_u8.shape[:2]
    max_side = max(h, w)
    if max_side > 640:
        scale = 640.0 / max_side
        img_u8 = cv2.resize(
            img_u8,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2RGB)


# ==============================================================================
# 3. Template Matching OpenCV pour les enseignes (♠ ♥ ♦ ♣)
# ==============================================================================

class SuitTemplateMatcher:
    """
    Identifie l'enseigne (♠ ♥ ♦ ♣) d'une carte via les templates de templates/ :
      1. Recadrage sur la zone blanche réelle de la carte (ignore le tapis adjacent)
      2. Classification couleur (p95 encre sur rang + petit pip + grand pip, support 4 couleurs)
      3. Extraction par composantes connexes avec seuillage Otsu serré (sans halo d'anti-aliasing)
      4. Score combiné : corrélation TM_CCOEFF_NORMED + IoU Otsu + profil de largeur supérieur
    """

    SUIT_FILES = {
        '♦': 'carreau.png',
        '♠': 'pique.png',
        '♥': 'coeur.png',
        '♣': 'trefle.png',
    }

    def __init__(self, templates_dir: str = DEFAULT_TEMPLATES_DIR, threshold: float = 0.38):
        self.threshold = float(threshold)
        self.templates: dict[str, dict] = {}
        self._load_templates(templates_dir)

    @staticmethod
    def _place_centered(gray_crop: np.ndarray, canvas_size: int, max_side: int) -> np.ndarray:
        h, w = gray_crop.shape[:2]
        scale = max_side / max(1, h, w)
        nh = max(2, int(round(h * scale)))
        nw = max(2, int(round(w * scale)))
        interp = cv2.INTER_AREA if max(nh, nw) < max(h, w) else cv2.INTER_CUBIC
        resized = cv2.resize(gray_crop, (nw, nh), interpolation=interp)
        canvas = np.full((canvas_size, canvas_size), 255, dtype=np.uint8)
        y0 = (canvas_size - nh) // 2
        x0 = (canvas_size - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        return canvas

    @staticmethod
    def _compute_width_profile(gray_crop: np.ndarray, n_bins: int = 16) -> tuple[np.ndarray, float]:
        """Calcule le profil vertical de largeur d'enveloppe normalisé et le ratio Otsu serré."""
        otsu_thr, _ = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = (gray_crop < otsu_thr).astype(np.uint8)
        ys, xs = np.where(mask > 0)
        if len(xs) < 4:
            return np.zeros(n_bins, dtype=np.float32), 1.0
        sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        sh, sw = sub.shape
        rs = cv2.resize(sub.astype(np.float32), (32, n_bins), interpolation=cv2.INTER_LINEAR)
        prof = np.zeros(n_bins, dtype=np.float32)
        for r in range(n_bins):
            cols = np.where(rs[r] >= 0.45)[0]
            if len(cols):
                prof[r] = float(cols.max() - cols.min() + 1) / 32.0
        max_w = max(0.05, float(prof.max()))
        return prof / max_w, sw / max(1.0, float(sh))

    def _load_templates(self, templates_dir: str) -> None:
        for suit, filename in self.SUIT_FILES.items():
            path = os.path.join(templates_dir, filename)
            if not os.path.exists(path):
                continue
            raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            if raw.ndim == 2:
                gray = raw
            elif raw.shape[2] == 4:
                alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
                bgr = raw[:, :, :3].astype(np.float32)
                comp = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
                gray = np.min(comp, axis=2)
            else:
                gray = np.min(raw[:, :, :3], axis=2)

            # Recadrage serré sur le noyau Otsu du symbole + 1 px de marge
            otsu_raw, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ys, xs = np.where(gray < otsu_raw)
            if len(xs) >= 4 and len(ys) >= 4:
                y0, y1 = max(0, int(ys.min()) - 1), min(gray.shape[0], int(ys.max()) + 2)
                x0, x1 = max(0, int(xs.min()) - 1), min(gray.shape[1], int(xs.max()) + 2)
                gray = gray[y0:y1, x0:x1]

            norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            wp, aspect = self._compute_width_profile(norm)
            jump = float(np.mean(wp[6:9]) - np.mean(wp[2:5]))
            sq_gray = self._place_centered(norm, canvas_size=28, max_side=24)
            otsu_thr, _ = cv2.threshold(sq_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            sq_bin = sq_gray < otsu_thr
            self.templates[suit] = {
                'raw': norm,
                'aspect': aspect,
                'wp': wp,
                'jump': jump,
                'sq_gray': sq_gray,
                'sq_bin': sq_bin,
            }

    @staticmethod
    def _trim_to_white_card(sub_rgb: np.ndarray, keep_run: str = 'center') -> np.ndarray:
        """
        Élimine les bordures de tapis sombre et isole la bande blanche contiguë
        de la carte courante ('center' pour le petit pip, 'first' pour le grand pip).
        """
        if sub_rgb.size == 0 or sub_rgb.shape[0] < 5 or sub_rgb.shape[1] < 5:
            return sub_rgb
        w = sub_rgb.shape[1]
        for thr in (155, 125):
            is_card = (sub_rgb[:, :, 0] > thr) & (sub_rgb[:, :, 1] > thr) & (sub_rgb[:, :, 2] > thr)
            r_in = np.where(np.sum(is_card, axis=1) >= max(3, int(sub_rgb.shape[1] * 0.15)))[0]
            c_in = np.where(np.sum(is_card, axis=0) >= max(3, int(sub_rgb.shape[0] * 0.15)))[0]
            if len(r_in) >= 5 and len(c_in) >= 5:
                runs: list[tuple[int, int]] = []
                start = int(c_in[0])
                prev = start
                for col in c_in[1:]:
                    c_val = int(col)
                    if c_val - prev > 2:
                        if prev - start + 1 >= 5:
                            runs.append((start, prev))
                        start = c_val
                    prev = c_val
                if prev - start + 1 >= 5:
                    runs.append((start, prev))
                if not runs:
                    continue
                if keep_run == 'first':
                    cx0, cx1 = runs[0]
                else:
                    mid = w // 2
                    cx0, cx1 = min(
                        runs,
                        key=lambda r: 0 if r[0] <= mid <= r[1] else min(abs(r[0] - mid), abs(r[1] - mid)),
                    )
                return sub_rgb[int(r_in.min()):int(r_in.max()) + 1, cx0:cx1 + 1]
        return sub_rgb

    @staticmethod
    def _measure_ink_color(sub_rgb: np.ndarray) -> tuple[float, float, float]:
        """Retourne (p95_rouge, p95_vert, p95_bleu) sur les pixels d'encre d'une zone carte."""
        if sub_rgb.size == 0:
            return 0.0, 0.0, 0.0
        arr = sub_rgb.astype(np.float32)
        min_ch = np.min(arr, axis=2)
        bg = float(np.percentile(min_ch, 90))
        if bg < 120.0:
            return 0.0, 0.0, 0.0
        ink = min_ch < min(215.0, bg - 18.0)
        if int(np.sum(ink)) < 3:
            return 0.0, 0.0, 0.0
        px = arr[ink]
        r, g, b = px[:, 0], px[:, 1], px[:, 2]
        return (
            float(np.percentile(r - np.maximum(g, b), 95)),
            float(np.percentile(g - np.maximum(r, b), 95)),
            float(np.percentile(b - np.maximum(r, g), 95)),
        )

    @staticmethod
    def _extract_pip_crop(
        card_rgb: np.ndarray,
        min_h: int,
        max_h: int,
        avoid_top_bleed: bool = True,
    ) -> tuple[np.ndarray, float] | None:
        """Extrait le symbole d'enseigne le mieux centré sur la zone carte."""
        if card_rgb.size == 0:
            return None
        h, w = card_rgb.shape[:2]
        if h < max(6, min_h) or w < 5:
            return None

        min_ch = np.min(card_rgb, axis=2).astype(np.uint8)
        bg = float(np.percentile(min_ch, 90))
        if bg < 120.0:
            return None

        otsu_thr, _ = cv2.threshold(min_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = min(215.0, bg - 18.0, float(otsu_thr) + 4.0)
        ink_mask = (min_ch.astype(np.float32) < thr).astype(np.uint8)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink_mask)
        if num_labels <= 1:
            return None

        candidates: list[tuple[bool, float, int, int, int, int]] = []
        center_x, center_y = w * 0.5, h * 0.45
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area < 10 or ch < min_h or ch > max_h or cw < 4 or cw > int(max_h * 1.45):
                continue
            if cw >= w - 1 and ch >= h - 1:
                continue
            aspect = cw / max(1.0, float(ch))
            if not (0.45 <= aspect <= 1.55):
                continue
            cx, cy = centroids[idx]
            dist = float((cx - center_x) ** 2 + (cy - center_y) ** 2)
            candidates.append((y == 0, dist, x, y, cw, ch))

        if not candidates:
            return None

        if avoid_top_bleed:
            non_top = [c for c in candidates if not c[0]]
            if non_top:
                candidates = non_top

        _, _, x, y, cw, ch = min(candidates, key=lambda c: c[1])
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(w, x + cw + 1), min(h, y + ch + 1)
        crop = min_ch[y0:y1, x0:x1]
        norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return norm, cw / max(1.0, float(ch))

    def _score_pip_crop(
        self,
        pip_norm: np.ndarray,
        pip_aspect: float,
        candidates: tuple[str, ...],
    ) -> dict[str, float]:
        canvas_32 = self._place_centered(pip_norm, canvas_size=32, max_side=24)
        otsu_thr, _ = cv2.threshold(canvas_32, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bin_32 = canvas_32 < otsu_thr
        wp, otsu_aspect = self._compute_width_profile(pip_norm)
        pip_jump = float(np.mean(wp[6:9]) - np.mean(wp[2:5]))

        scores: dict[str, float] = {}
        for suit in candidates:
            tinfo = self.templates.get(suit)
            if tinfo is None:
                continue
            res = cv2.matchTemplate(canvas_32, tinfo['sq_gray'], cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            mx, my = max_loc
            sub_bin = bin_32[my:my + 28, mx:mx + 28]
            sq_bin = tinfo['sq_bin']
            inter = int(np.sum(sub_bin & sq_bin))
            union = int(np.sum(sub_bin | sq_bin))
            bin_iou = inter / max(1, union)

            wp_diff_all = float(np.mean(np.abs(wp - tinfo['wp'])))
            wp_diff_upper = float(np.mean(np.abs(wp[2:8] - tinfo['wp'][2:8])))
            wp_sim = 1.0 - (0.45 * wp_diff_all + 0.55 * wp_diff_upper)
            jump_sim = max(0.0, 1.0 - abs(pip_jump - tinfo['jump']) * 2.0)
            aspect_pen = 0.20 * abs(otsu_aspect - tinfo['aspect'])

            scores[suit] = (
                0.25 * float(max_val)
                + 0.20 * float(bin_iou)
                + 0.40 * wp_sim
                + 0.15 * jump_sim
                - aspect_pen
            )
        return scores

    def _fallback_multiscale_scores(
        self,
        card_rgb: np.ndarray,
        bh: float,
        candidates: tuple[str, ...],
    ) -> dict[str, float]:
        if card_rgb.size == 0:
            return {}
        patch_min = np.min(card_rgb, axis=2)
        bg_val = float(np.percentile(patch_min, 90))
        if bg_val < 120.0:
            return {}
        lo = float(np.min(patch_min))
        denom = max(1.0, bg_val - lo)
        patch_norm = np.clip((patch_min.astype(np.float32) - lo) * (255.0 / denom), 0, 255).astype(np.uint8)
        ph, pw = patch_norm.shape
        heights = sorted({int(round(bh * s)) for s in (0.55, 0.70, 0.85, 1.00, 1.18) if 7 <= int(round(bh * s)) <= ph})
        scores: dict[str, float] = {}
        for suit in candidates:
            tinfo = self.templates.get(suit)
            if tinfo is None:
                continue
            tmpl = tinfo['raw']
            th, tw = tmpl.shape
            best = -1.0
            for target_h in heights:
                target_w = max(5, int(round(tw * (target_h / max(1, th)))))
                if target_w > pw:
                    continue
                interp = cv2.INTER_AREA if target_h < th else cv2.INTER_CUBIC
                resized = cv2.resize(tmpl, (target_w, target_h), interpolation=interp)
                res = cv2.matchTemplate(patch_norm, resized, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best:
                    best = float(max_val)
            if best > -1.0:
                scores[suit] = best
        return scores

    def _classify_candidates(
        self,
        rank_rgb: np.ndarray,
        small_card: np.ndarray,
        large_card: np.ndarray,
    ) -> tuple[tuple[str, ...], bool]:
        colors = [self._measure_ink_color(p) for p in (rank_rgb, small_card, large_card) if p.size > 0]
        if not colors:
            return ('♠', '♥', '♦', '♣'), False
        max_red = max(c[0] for c in colors)
        max_green = max(c[1] for c in colors)
        max_blue = max(c[2] for c in colors)

        if max_red >= 35.0:
            return ('♥', '♦'), True
        if max_green >= 38.0:
            return ('♣',), True
        if max_blue >= 50.0:
            return ('♦',), True
        return ('♠', '♣'), (max_red < 18.0)

    def detect_suit(
        self,
        rgb_arr: np.ndarray,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        ref_bh: float | None = None,
        threshold: float | None = None,
    ) -> str:
        """Détecte l'enseigne via les templates (petit pip + grand pip + couleur d'encre)."""
        if not self.templates:
            return '?'

        thr = self.threshold if threshold is None else float(threshold)
        bh = max(8.0, float(ref_bh) if ref_bh is not None else (y1 - y0))
        h_img, w_img = rgb_arr.shape[:2]
        cx = 0.5 * (x0 + x1)

        rank_rgb = np.clip(
            rgb_arr[max(0, int(y0)):min(h_img, int(y1)), max(0, int(x0)):min(w_img, int(x1))],
            0, 255,
        ).astype(np.uint8)

        # 1. Petit pip sous le rang, recadré sur le fond blanc de la carte
        px0 = max(0, int(cx - 0.65 * bh))
        px1 = min(w_img, int(cx + 0.65 * bh))
        if (y1 - y0) > 1.75 * bh:
            py0 = max(0, int(y0 + 1.02 * bh))
        else:
            py0 = max(0, int(max(y1 + 1, y0 + 0.96 * bh)))
        py1 = min(h_img, int(y0 + 2.85 * bh))
        small_raw = (
            np.clip(rgb_arr[py0:py1, px0:px1], 0, 255).astype(np.uint8)
            if (px1 - px0 >= 6 and py1 - py0 >= 6) else np.empty((0, 0, 3), dtype=np.uint8)
        )
        small_card = self._trim_to_white_card(small_raw, keep_run='center')

        # 2. Grand pip central/bas-droite sur la carte active
        lx0 = max(0, int(cx + 0.35 * bh))
        lx1 = min(w_img, int(cx + 2.75 * bh))
        ly0 = max(0, int(y0 + 1.75 * bh))
        ly1 = min(h_img, int(y0 + 5.45 * bh))
        large_raw = (
            np.clip(rgb_arr[ly0:ly1, lx0:lx1], 0, 255).astype(np.uint8)
            if (lx1 - lx0 >= 10 and ly1 - ly0 >= 10) else np.empty((0, 0, 3), dtype=np.uint8)
        )
        large_card = self._trim_to_white_card(large_raw, keep_run='first')

        candidates, color_certain = self._classify_candidates(rank_rgb, small_card, large_card)

        small_pip = self._extract_pip_crop(
            small_card,
            min_h=max(6, int(0.30 * bh)),
            max_h=max(12, int(1.35 * bh)),
            avoid_top_bleed=True,
        )
        large_pip = self._extract_pip_crop(
            large_card,
            min_h=max(14, int(0.75 * bh)),
            max_h=max(24, int(2.60 * bh)),
            avoid_top_bleed=False,
        )

        def _evaluate_group(group: tuple[str, ...]) -> tuple[str, float]:
            s_scores = self._score_pip_crop(small_pip[0], small_pip[1], group) if small_pip else None
            l_scores = self._score_pip_crop(large_pip[0], large_pip[1], group) if large_pip else None
            if s_scores and l_scores:
                merged = {s: 0.40 * s_scores[s] + 0.60 * l_scores[s] for s in group if s in s_scores and s in l_scores}
            elif l_scores:
                merged = l_scores
            elif s_scores:
                merged = s_scores
            else:
                merged = self._fallback_multiscale_scores(small_card, bh, group)
            if not merged:
                return '?', -1.0
            best_s = max(merged, key=merged.__getitem__)
            return best_s, merged[best_s]

        best_suit, best_score = _evaluate_group(candidates)
        if best_score >= thr:
            return best_suit

        if not color_certain and len(candidates) < 4:
            best_suit, best_score = _evaluate_group(('♠', '♥', '♦', '♣'))
            if best_score >= thr:
                return best_suit

        return '?'


# ==============================================================================
# 4. Parsing commun & Détecteur Blackjack
# ==============================================================================

def parse_blackjack_rank(text: str) -> str | None:
    """Normalise un token OCR en rang de Blackjack valide, ou None si parasite."""
    if not text:
        return None
    raw = str(text).strip()
    if any(sym in raw for sym in ('$', '\u20ac', '\u00a3')):
        return None
    cleaned = _BJ_NON_ALNUM_RE.sub('', raw)
    if not cleaned:
        return None
    if cleaned in ('10', 'IO', 'l0', '1O', 'I0', 'T', 't'):
        return '10'
    upper = cleaned.upper()
    if upper == 'B':
        return '8'
    return upper if upper in BJ_RANK_VALUES else None


def deduplicate_bj_corners(detections: list[dict], img_h: int) -> list[str]:
    """Supprime le coin bas-droite d'une carte Blackjack selon la taille de police (bh)."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (d['cx'], d['cy']))
    kept: list[dict] = []
    paired: set[int] = set()

    for det in ordered:
        is_dup = False
        for idx, prev in enumerate(kept):
            if idx in paired or prev['rank'] != det['rank']:
                continue
            ratio_h = det['bh'] / prev['bh']
            if not (0.5 <= ratio_h <= 2.0):
                continue
            ref_h = max(prev['bh'], det['bh'])
            dy = det['cy'] - prev['cy']
            dx = det['cx'] - prev['cx']
            if 1.1 * ref_h <= dy <= max(8.5 * ref_h, img_h * 0.85) and -0.4 * ref_h <= dx <= 6.5 * ref_h:
                paired.add(idx)
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return [d['rank'] for d in kept]


class BlackjackVisionDetector:
    """Détecteur local de rangs de cartes Blackjack via OpenCV + RapidOCR."""

    DEFAULT_FRACS = {
        'dealer': (0.15, 0.10, 0.85, 0.48),
        'player': (0.15, 0.50, 0.85, 0.90),
    }

    def __init__(self, ocr_conf_threshold: float = 0.45):
        self.ocr_conf_threshold = float(ocr_conf_threshold)
        self._prev_thumbs: dict[str, np.ndarray] = {}
        self._last_results: dict[str, list] = {'dealer': [], 'player': [], 'player_hands': []}
        self._last_active_hand: int | None = None
        self._last_conf: float = 0.0
        self._recheck_next: dict[str, bool] = {'dealer': False, 'player': False}

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_results = {'dealer': [], 'player': [], 'player_hands': []}
        self._last_active_hand = None
        self._last_conf = 0.0
        self._recheck_next = {'dealer': False, 'player': False}

    def has_changed(self, pil_img: Image.Image, key: str) -> bool:
        thumb = np.asarray(pil_img.convert('L').resize((64, 32), Image.BILINEAR), dtype=np.float32)
        prev = self._prev_thumbs.get(key)
        if prev is None:
            self._prev_thumbs[key] = thumb
            return True
        abs_diff = np.abs(thumb - prev)
        if float(np.percentile(abs_diff, 95)) >= 7.5 or float(np.mean(abs_diff)) >= 2.2:
            self._prev_thumbs[key] = thumb
            return True
        return False

    def _extract_ocr_dets(self, work_arr: np.ndarray) -> list[dict]:
        ocr_res, _ = get_shared_ocr()(work_arr)
        if not ocr_res:
            return []

        detections: list[dict] = []
        for item in ocr_res:
            if not item or len(item) < 3:
                continue
            box, text, score = item[0], item[1], item[2]
            try:
                conf = float(score)
            except (TypeError, ValueError):
                continue
            if conf < self.ocr_conf_threshold:
                continue

            tokens = str(text).strip().split()
            if len(tokens) >= 2 and any(len(_BJ_NON_ALNUM_RE.sub('', t)) >= 3 for t in tokens):
                continue

            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x0, x1 = float(min(xs)), float(max(xs))
            y0, y1 = float(min(ys)), float(max(ys))
            cy = (y0 + y1) / 2.0
            bh = max(8.0, y1 - y0)

            span_w = max(1.0, x1 - x0)
            for idx, tok in enumerate(tokens):
                rank = parse_blackjack_rank(tok)
                if rank is not None:
                    tx0 = x0 + span_w * idx / len(tokens)
                    tx1 = x0 + span_w * (idx + 1) / len(tokens)
                    cx = (tx0 + tx1) / 2.0
                    on_card = is_on_white_card(work_arr, tx0, y0, tx1, y1)
                    detections.append({
                        'rank': rank, 'cx': cx, 'cy': cy, 'bh': bh,
                        'conf': conf, 'on_card': on_card,
                    })

        if any(d['on_card'] for d in detections):
            detections = [d for d in detections if d['on_card']]
        return detections

    def _run_ocr_pass(self, work_arr: np.ndarray) -> tuple[list[str], float]:
        detections = self._extract_ocr_dets(work_arr)
        avg_conf = (sum(d['conf'] for d in detections) / len(detections)) if detections else 0.0
        return deduplicate_bj_corners(detections, work_arr.shape[0]), avg_conf

    def detect_ranks(self, pil_img: Image.Image, min_cards: int = 1) -> tuple[list[str], float]:
        if pil_img.width < 10 or pil_img.height < 10:
            return [], 0.0

        rgb_src = pil_img.convert('RGB')
        blocks = find_white_card_blocks(rgb_src)
        if not blocks:
            return [], 0.0

        bx0 = max(0, min(b[0] for b in blocks) - 18)
        by0 = max(0, min(b[1] for b in blocks) - 18)
        bx1 = min(rgb_src.width, max(b[2] for b in blocks) + 18)
        by1 = min(rgb_src.height, max(b[3] for b in blocks) + 18)
        work_img = rgb_src.crop((bx0, by0, bx1, by1))
        local_blocks = [(b[0] - bx0, b[1] - by0, b[2] - bx0, b[3] - by0) for b in blocks]

        scale = 1.0
        if work_img.height < 210 or work_img.width < 280:
            scale = min(2.0, max(210.0 / work_img.height, 280.0 / work_img.width))
            work_img = work_img.resize(
                (max(1, int(work_img.width * scale)), max(1, int(work_img.height * scale))),
                Image.LANCZOS,
            )

        raw_arr = np.asarray(work_img, dtype=np.uint8)
        work_arr = preprocess_card_crop(raw_arr)
        detections = self._extract_ocr_dets(work_arr)

        slots = _split_overlapping_card_blocks(local_blocks)
        if len(slots) >= 2:
            fallbacks = 0
            for lx0, ly0, lx1, ly1 in slots:
                if fallbacks >= 3:
                    break
                sx0, sx1 = lx0 * scale - 6.0, lx1 * scale + 6.0
                if any(sx0 <= d['cx'] <= sx1 for d in detections):
                    continue
                fallbacks += 1
                rec = _recognize_missed_slot_rank(
                    raw_arr,
                    lx0 * scale,
                    ly0 * scale,
                    lx1 * scale,
                    ly1 * scale,
                    parse_blackjack_rank,
                    self.ocr_conf_threshold,
                )
                if rec is not None:
                    det_item, _ = rec
                    detections.append(det_item)

        ranks = deduplicate_bj_corners(detections, raw_arr.shape[0])
        avg_conf = (sum(d['conf'] for d in detections) / len(detections)) if detections else 0.0

        if len(ranks) < min_cards:
            gray_up = cv2.resize(
                cv2.cvtColor(raw_arr, cv2.COLOR_RGB2GRAY),
                (work_img.width * 2, work_img.height * 2),
                interpolation=cv2.INTER_CUBIC,
            )
            gray_rgb = cv2.cvtColor(gray_up, cv2.COLOR_GRAY2RGB)
            ranks2, conf2 = self._run_ocr_pass(gray_rgb)
            if len(ranks2) > len(ranks):
                return ranks2, conf2
        return ranks, avg_conf

    @staticmethod
    def _group_card_blocks_into_hands(rgb_src: Image.Image) -> list[tuple[int, int, int, int]]:
        """Regroupe les blocs blancs face visible en mains distinctes de gauche à droite."""
        raw_blocks = find_white_card_blocks(rgb_src)
        blocks = _filter_face_up_card_blocks(rgb_src, raw_blocks, min_white_frac=0.25)
        if not blocks:
            return []

        ordered = sorted(blocks, key=lambda b: (b[0], b[1]))
        median_h = float(np.median([b[3] - b[1] for b in ordered]))
        gap_thr = max(14.0, 0.22 * median_h)

        groups: list[tuple[int, int, int, int]] = [ordered[0]]
        for bx0, by0, bx1, by1 in ordered[1:]:
            gx0, gy0, gx1, gy1 = groups[-1]
            if (bx0 - gx1) < gap_thr:
                groups[-1] = (min(gx0, bx0), min(gy0, by0), max(gx1, bx1), max(gy1, by1))
            else:
                groups.append((bx0, by0, bx1, by1))
        return groups

    @staticmethod
    def _detect_active_hand_index(
        rgb_src: Image.Image,
        hand_boxes: list[tuple[int, int, int, int]],
    ) -> int | None:
        """Détecte l'index de la main encadrée en vert lumineux lors d'un split."""
        if len(hand_boxes) < 2:
            return None
        arr = np.asarray(rgb_src, dtype=np.uint8)
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        green = (hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 110)
        ph, pw = arr.shape[:2]

        scores: list[int] = []
        margin = 18
        for gx0, gy0, gx1, gy1 in hand_boxes:
            ox0, oy0 = max(0, gx0 - margin), max(0, gy0 - margin)
            ox1, oy1 = min(pw, gx1 + margin), min(ph, gy1 + margin)
            ring = green[oy0:oy1, ox0:ox1].copy()
            ring[max(0, gy0 - oy0):max(0, gy1 - oy0), max(0, gx0 - ox0):max(0, gx1 - ox0)] = False
            scores.append(int(np.sum(ring)))

        ranked = sorted(enumerate(scores), key=lambda kv: kv[1], reverse=True)
        best_idx, best_score = ranked[0]
        second_score = ranked[1][1]
        if best_score >= 60 and best_score > 2 * second_score:
            return best_idx
        return None

    def detect_hands(
        self,
        pil_img: Image.Image,
        min_cards: int = 1,
    ) -> tuple[list[list[str]], int | None, float]:
        """Détecte une ou plusieurs mains distinctes (ex. après Split) et la main active."""
        if pil_img.width < 10 or pil_img.height < 10:
            return [], None, 0.0

        rgb_src = pil_img.convert('RGB')
        hand_boxes = self._group_card_blocks_into_hands(rgb_src)
        if not hand_boxes:
            return [], None, 0.0

        if len(hand_boxes) == 1:
            ranks, conf = self.detect_ranks(pil_img, min_cards=min_cards)
            return ([ranks] if ranks else []), None, conf

        w, h = rgb_src.size
        hands: list[list[str]] = []
        valid_boxes: list[tuple[int, int, int, int]] = []
        confs: list[float] = []

        for idx, (gx0, gy0, gx1, gy1) in enumerate(hand_boxes):
            sx0 = max(0, gx0 - 16) if idx == 0 else max(gx0 - 16, (hand_boxes[idx - 1][2] + gx0) // 2)
            sx1 = (
                min(w, gx1 + 16)
                if idx == len(hand_boxes) - 1
                else min(gx1 + 16, (gx1 + hand_boxes[idx + 1][0]) // 2)
            )
            sy0 = max(0, gy0 - 16)
            sy1 = min(h, gy1 + 16)
            sub_crop = rgb_src.crop((sx0, sy0, sx1, sy1))
            ranks, conf = self.detect_ranks(sub_crop, min_cards=min_cards)
            if ranks:
                hands.append(ranks)
                valid_boxes.append((gx0, gy0, gx1, gy1))
                if conf > 0:
                    confs.append(conf)

        if not hands:
            return [], None, 0.0

        active_idx = self._detect_active_hand_index(rgb_src, valid_boxes) if len(hands) >= 2 else None
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return hands, active_idx, avg_conf

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        crops = {
            key: crop_box(full_img, zones.get(key), self.DEFAULT_FRACS[key])
            for key in ('dealer', 'player')
        }
        changed = {key: self.has_changed(crops[key], key) for key in ('dealer', 'player')}

        # Évite la boucle infinie de double-OCR quand la table est vide et immobile
        need_ocr = {
            key: bool(force or changed[key] or self._recheck_next[key])
            for key in ('dealer', 'player')
        }
        self._recheck_next = dict(changed)

        if not need_ocr['dealer'] and not need_ocr['player']:
            return {
                'changed': False,
                'dealer': list(self._last_results['dealer']),
                'player': list(self._last_results['player']),
                'player_hands': [list(h) for h in self._last_results['player_hands']],
                'active_hand_idx': self._last_active_hand,
                'conf': self._last_conf,
            }

        confs: list[float] = []
        if need_ocr['dealer']:
            d_ranks, d_conf = self.detect_ranks(crops['dealer'], min_cards=1)
            self._last_results['dealer'] = d_ranks
            if d_conf > 0:
                confs.append(d_conf)

        if need_ocr['player']:
            p_hands, active_idx, p_conf = self.detect_hands(crops['player'], min_cards=2)
            self._last_results['player_hands'] = p_hands
            self._last_active_hand = active_idx
            if p_hands:
                sel = active_idx if (active_idx is not None and 0 <= active_idx < len(p_hands)) else 0
                self._last_results['player'] = list(p_hands[sel])
            else:
                self._last_results['player'] = []
            if p_conf > 0:
                confs.append(p_conf)

        if confs:
            self._last_conf = sum(confs) / len(confs)

        return {
            'changed': True,
            'dealer': list(self._last_results['dealer']),
            'player': list(self._last_results['player']),
            'player_hands': [list(h) for h in self._last_results['player_hands']],
            'active_hand_idx': self._last_active_hand,
            'conf': self._last_conf,
        }


# ==============================================================================
# 5. Parsing & Détecteur Poker (Cartes, Enseignes, Adversaires, Pot, Tapis)
# ==============================================================================

POKER_DEFAULT_FRACS = {
    'player': (0.24, 0.62, 0.70, 0.98),
    'board': (0.24, 0.32, 0.80, 0.60),
    'opponents': (0.24, 0.02, 0.96, 0.45),
    'pot': (0.38, 0.22, 0.72, 0.36),
    'actions': (0.00, 0.02, 0.25, 0.16),
    'player_stack': (0.30, 0.84, 0.65, 0.99),
    'opponent_stacks': (0.24, 0.04, 0.96, 0.38),
}


def resolve_poker_zone_box(key: str, zones: dict, img_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Résout la zone (x0, y0, x1, y1), ou la dérive depuis 'opponents'/'board'/'player' si non calibrée."""
    w, h = img_size
    box = zones.get(key)
    if box is not None:
        x0, y0, x1, y1 = box
    elif key == 'pot' and zones.get('board') is not None:
        bx0, by0, bx1, by1 = zones['board']
        bw = max(1.0, float(bx1 - bx0))
        bh = max(1.0, float(by1 - by0))
        x0, y0, x1, y1 = (bx0 + 0.18 * bw, by0 - 0.45 * bh, bx1 - 0.18 * bw, by0 + 0.18 * bh)
        if zones.get('opponents') is not None:
            ox0, oy0, ox1, oy1 = zones['opponents']
            y0 = max(y0, oy0 + 0.20 * max(1.0, float(oy1 - oy0)))
    elif key == 'pot' and zones.get('opponents') is not None:
        ox0, oy0, ox1, oy1 = zones['opponents']
        tw = max(1.0, float(ox1 - ox0))
        th = max(tw * 0.70, float(oy1 - oy0) * 2.5)
        x0, y0, x1, y1 = (ox0 + 0.30 * tw, oy0 + 0.16 * th, ox0 + 0.68 * tw, oy0 + 0.34 * th)
    elif key == 'actions' and zones.get('opponents') is not None:
        ox0, oy0, ox1, oy1 = zones['opponents']
        x0, y0, x1, y1 = (0, max(0, oy0 - 60), max(120, ox0 - 20), oy0 + 170)
    elif key == 'player_stack' and zones.get('player') is not None:
        px0, py0, px1, py1 = zones['player']
        ph = max(1.0, float(py1 - py0))
        x0, y0, x1, y1 = (px0, py0 + 0.35 * ph, px1, min(h, py1 + 0.20 * ph))
    elif key == 'opponent_stacks' and zones.get('opponents') is not None:
        x0, y0, x1, y1 = zones['opponents']
    elif key in ('board', 'player') and zones.get('opponents') is not None:
        ox0, oy0, ox1, oy1 = zones['opponents']
        tw = max(1.0, float(ox1 - ox0))
        th = max(tw * 0.70, float(oy1 - oy0) * 2.5)
        if key == 'board':
            x0, y0, x1, y1 = (ox0 + 0.16 * tw, oy0 + 0.30 * th, ox0 + 0.78 * tw, oy0 + 0.62 * th)
        else:
            x0, y0, x1, y1 = (ox0 + 0.16 * tw, oy0 + 0.65 * th, ox0 + 0.62 * tw, oy0 + 1.06 * th)
    else:
        fracs = POKER_DEFAULT_FRACS[key]
        x0, y0, x1, y1 = (w * fracs[0], h * fracs[1], w * fracs[2], h * fracs[3])
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    return (x0, y0, x1, y1)


_ALLOWED_CHIP_WORDS = {
    'pot', 'total', 'stack', 'tapis', 'chips', 'jetons', 'bb', 'sb',
    'mise', 'bet', 'call', 'suivre', 'raise', 'relance', 'all', 'in',
}
_KM_AMOUNT_RE = re.compile(r'^[$€£]?\s*(\d+(?:[.,]\d+)?)\s*([kKmM])\s*[$€£]?$')
_WORD_ALPHA_RE = re.compile(r'[A-Za-zÀ-ÿ]+')


def parse_chip_amount(text: str) -> int | None:
    """
    Extrait un montant entier de jetons depuis un texte OCR :
      - Gère $, €, £, espaces et séparateurs milliers (12 500, 1,250, 10.000)
      - Gère les suffixes K/M (2.5K -> 2500, 1.2M -> 1200000)
      - Rejette %, /, x, heures (12:30), ou pseudos contenant des chiffres (Player99).
    """
    if not text:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    if any(c in raw for c in ('%', '/', ':', 'x', 'X')):
        return None

    # Vérifie si des mots alphabétiques non autorisés sont collés aux chiffres (ex: Player99)
    norm_words = [w.lower().translate(_ACCENT_TRANS) for w in _WORD_ALPHA_RE.findall(raw)]
    if any(w not in _ALLOWED_CHIP_WORDS and w not in ('k', 'm') for w in norm_words):
        return None

    # Suffixe K / M (ex: "2.5K", "$1.2M")
    cleaned_km = re.sub(r'\b(?:' + '|'.join(_ALLOWED_CHIP_WORDS) + r')\b', '', raw, flags=re.IGNORECASE).strip()
    m_km = _KM_AMOUNT_RE.match(cleaned_km)
    if m_km:
        num = float(m_km.group(1).replace(',', '.'))
        mult = 1000 if m_km.group(2).lower() == 'k' else 1_000_000
        val = int(round(num * mult))
        return val if val >= 1 else None

    # Retirer les mots autorisés et symboles monétaires
    num_part = re.sub(r'[A-Za-zÀ-ÿ$€£]+', ' ', raw).strip()
    if not num_part:
        return None
    m_num = re.search(r'\d[\d\s.,]*', num_part)
    if not m_num:
        return None
    token = re.sub(r'\s+', '', m_num.group(0))
    if not token:
        return None

    # Séparateurs de milliers vs décimales
    if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+', token):
        digits = re.sub(r'[.,]', '', token)
        val = int(digits)
    elif re.fullmatch(r'\d+[.,]\d{1,2}', token):
        val = int(round(float(token.replace(',', '.'))))
    else:
        digits = re.sub(r'\D', '', token)
        val = int(digits) if digits else 0

    return val if val >= 1 else None


def parse_pot_text(ocr_items, conf_threshold: float = 0.45) -> int | None:
    """Extrait le montant entier du pot depuis les détections OCR."""
    if not ocr_items:
        return None
    candidates: list[str] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        txt, score = str(item[1]).strip(), item[2]
        try:
            if float(score) < conf_threshold:
                continue
        except (TypeError, ValueError):
            continue
        m = re.search(r'pot\s*[:.]?\s*([$€£]?\s*\d[\d\s.,kKmM]*)', txt, re.IGNORECASE)
        if m:
            amt = parse_chip_amount(m.group(1))
            if amt is not None:
                return amt
        candidates.append(txt)

    for txt in candidates:
        amt = parse_chip_amount(txt)
        if amt is not None:
            return amt
    return None


def parse_player_stack(ocr_items, conf_threshold: float = 0.45) -> int | None:
    """Extrait le tapis du joueur depuis les détections OCR (hors rangs de cartes)."""
    if not ocr_items:
        return None
    amounts: list[int] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        txt, score = str(item[1]).strip(), item[2]
        try:
            if float(score) < conf_threshold:
                continue
        except (TypeError, ValueError):
            continue
        norm = txt.lower().translate(_ACCENT_TRANS)
        if any(k in norm for k in ('tapis', 'stack')):
            amt = parse_chip_amount(txt)
            if amt is not None:
                return amt
        amt = parse_chip_amount(txt)
        if amt is not None and amt >= 10:
            amounts.append(amt)
    return max(amounts) if amounts else None


def parse_opponent_stacks(ocr_items, conf_threshold: float = 0.45) -> list[int]:
    """Extrait la liste des tapis adverses détectés par OCR."""
    if not ocr_items:
        return []
    stacks: list[int] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        txt, score = str(item[1]).strip(), item[2]
        try:
            if float(score) < conf_threshold:
                continue
        except (TypeError, ValueError):
            continue
        norm = txt.lower().translate(_ACCENT_TRANS)
        if 'pot' in norm:
            continue
        amt = parse_chip_amount(txt)
        if amt is not None and amt >= 10:
            stacks.append(amt)
    return stacks


def parse_action_state(ocr_items, conf_threshold: float = 0.45) -> tuple[bool | None, int | None]:
    """
    Détecte depuis les boutons OCR si on peut Parole/Check gratuitement
    ou s'il faut Suivre/Call un montant. Retourne (can_check, to_call).
    """
    if not ocr_items:
        return None, None

    parsed_boxes: list[dict] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        box, raw_txt, score = item[0], str(item[1]).strip(), item[2]
        try:
            if float(score) < conf_threshold:
                continue
        except (TypeError, ValueError):
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x0, x1 = float(min(xs)), float(max(xs))
        y0, y1 = float(min(ys)), float(max(ys))
        norm = raw_txt.lower().translate(_ACCENT_TRANS)
        parsed_boxes.append({
            'raw': raw_txt,
            'norm': norm,
            'cx': 0.5 * (x0 + x1),
            'cy': 0.5 * (y0 + y1),
            'bw': max(1.0, x1 - x0),
            'bh': max(1.0, y1 - y0),
        })

    def _find_nearby_amount(b: dict) -> int | None:
        amt = parse_chip_amount(b['raw'])
        if amt is not None:
            return amt
        for nb in parsed_boxes:
            if nb is b:
                continue
            amt_nb = parse_chip_amount(nb['raw'])
            if amt_nb is None:
                continue
            if (
                abs(nb['cx'] - b['cx']) <= max(60.0, 1.2 * b['bw'])
                and -10.0 <= (nb['cy'] - b['cy']) <= max(45.0, 2.0 * b['bh'])
            ):
                return amt_nb
        return None

    # Passe 1 : priorité au bouton Suivre/Call avec montant explicite
    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('parole', 'parol', 'check', 'chek')):
            continue
        if any(k in b['norm'] for k in ('suivre', 'suivr', 'call')):
            amt = _find_nearby_amount(b)
            if amt is not None:
                return False, amt

    # Passe 2 : bouton Parole / Check
    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('parole', 'parol', 'check', 'chek')):
            return True, 0

    # Passe 3 : secours sur Suivre/Call sans montant ou Tapis/All-in
    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('suivre', 'suivr', 'call', 'tapis', 'all-in', 'allin')):
            return False, _find_nearby_amount(b)

    return None, None


def parse_poker_rank(text: str) -> str | None:
    """Normalise un token OCR en rang de Poker valide, ou None si parasite."""
    if not text:
        return None
    cleaned = _PK_SUIT_RE.sub('', str(text).strip())
    if not cleaned:
        return None
    if cleaned in ('10', 'IO', 'l0', '1O', 'I0', 'T', 't'):
        return '10'
    upper = cleaned.upper()
    if upper == 'B':
        return '8'
    return upper if upper in POKER_RANK_ORDER else None


def _deduplicate_card_detections(detections: list[dict], img_h: int) -> list[dict]:
    """Supprime le coin bas-droite d'une carte selon la taille réelle de police (bh)."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (d['cx'], d['cy']))
    kept: list[dict] = []
    paired: set[int] = set()

    for det in ordered:
        is_dup = False
        for idx, prev in enumerate(kept):
            if idx in paired or prev['rank'] != det['rank']:
                continue
            prev_bh = prev.get('bh', 16.0)
            det_bh = det.get('bh', 16.0)
            ratio_h = det_bh / prev_bh
            if not (0.5 <= ratio_h <= 2.0):
                continue
            ref_h = max(prev_bh, det_bh)
            dy = det['cy'] - prev['cy']
            dx = det['cx'] - prev['cx']
            if 1.2 * ref_h <= dy <= 6.5 * ref_h and -0.35 * ref_h <= dx <= 2.2 * ref_h:
                paired.add(idx)
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return kept


def detect_active_opponents(crop_img: Image.Image) -> int:
    """
    Compte les adversaires actifs (cartes face cachée bleues + losange vert)
    dans la zone des adversaires. Les joueurs couchés n'ont pas de cartes.
    """
    if crop_img.width < 20 or crop_img.height < 20:
        return 0

    work = crop_img.convert('RGB')
    if work.width != 720:
        new_h = max(20, int(round(work.height * (720.0 / work.width))))
        work = work.resize((720, new_h), Image.BILINEAR)

    arr = np.asarray(work, dtype=np.int16)
    h, w, _ = arr.shape

    green_diam = (arr[:, :, 1] - np.maximum(arr[:, :, 0], arr[:, :, 2]) > 55) & (arr[:, :, 1] > 135)
    blue_cb = (
        (arr[:, :, 0] < 70)
        & (arr[:, :, 1] >= 50)
        & (arr[:, :, 1] < 135)
        & (arr[:, :, 2] >= 80)
        & (arr[:, :, 2] - arr[:, :, 0] >= 38)
    )

    gys, gxs = np.where(green_diam)
    if len(gxs) == 0:
        return 0

    valid_pts: list[tuple[int, int]] = []
    for x, y in zip(gxs, gys):
        patch = blue_cb[max(0, y - 14):min(h, y + 15), max(0, x - 14):min(w, x + 15)]
        if int(np.sum(patch)) >= 70:
            valid_pts.append((int(x), int(y)))

    if not valid_pts:
        return 0

    max_dist_sq = max(45.0, w * 0.08) ** 2
    visited = [False] * len(valid_pts)
    opponents = 0

    for i in range(len(valid_pts)):
        if visited[i]:
            continue
        visited[i] = True
        stack = [valid_pts[i]]
        cluster_size = 0
        while stack:
            cx, cy = stack.pop()
            cluster_size += 1
            for j, (nx, ny) in enumerate(valid_pts):
                if not visited[j] and (nx - cx) ** 2 + (ny - cy) ** 2 <= max_dist_sq:
                    visited[j] = True
                    stack.append((nx, ny))
        if cluster_size >= 15:
            opponents += 1

    return opponents


def _has_zone_changed(
    prev_thumbs: dict[str, np.ndarray],
    pil_img: Image.Image,
    key: str,
    sensitive: bool = False,
) -> bool:
    """Compare une miniature à la capture précédente pour éviter l'OCR inutile."""
    size = (96, 48) if sensitive else (64, 32)
    thumb = np.asarray(pil_img.convert('L').resize(size, Image.BILINEAR), dtype=np.float32)
    prev = prev_thumbs.get(key)
    if prev is None or prev.shape != thumb.shape:
        prev_thumbs[key] = thumb
        return True
    abs_diff = np.abs(thumb - prev)
    if sensitive:
        if (
            float(np.percentile(abs_diff, 99.2)) >= 12.0
            or float(np.mean(abs_diff >= 10.0)) >= 0.004
            or float(np.mean(abs_diff)) >= 1.2
        ):
            prev_thumbs[key] = thumb
            return True
        return False
    if float(np.percentile(abs_diff, 95)) >= 7.5 or float(np.mean(abs_diff)) >= 2.2:
        prev_thumbs[key] = thumb
        return True
    return False


def _extract_card_ocr_detections(
    ocr_res,
    raw_arr: np.ndarray,
    conf_threshold: float,
) -> tuple[list[dict], list[float]]:
    """Extrait les rangs Poker validés sur fond blanc depuis une sortie RapidOCR."""
    detections: list[dict] = []
    confs: list[float] = []
    for item in (ocr_res or []):
        if not item or len(item) < 3:
            continue
        box, text, score = item[0], item[1], item[2]
        try:
            conf = float(score)
        except (TypeError, ValueError):
            continue
        if conf < conf_threshold:
            continue

        tokens = str(text).strip().split()
        parsed_ranks = [parse_poker_rank(tok) for tok in tokens]
        if not parsed_ranks or any(r is None for r in parsed_ranks):
            continue

        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x0, x1 = float(min(xs)), float(max(xs))
        y0, y1 = float(min(ys)), float(max(ys))
        cy = (y0 + y1) / 2.0
        bh = max(8.0, y1 - y0)

        if not is_on_white_card(raw_arr, x0, y0, x1, y1):
            continue

        span_w = max(1.0, x1 - x0)
        for idx, rank in enumerate(parsed_ranks):
            tx0 = x0 + span_w * idx / len(parsed_ranks)
            tx1 = x0 + span_w * (idx + 1) / len(parsed_ranks)
            cx = (tx0 + tx1) / 2.0
            detections.append({
                'rank': rank,
                'tx0': tx0,
                'tx1': tx1,
                'y0': y0,
                'y1': y1,
                'cx': cx,
                'cy': cy,
                'bh': bh,
            })
            confs.append(conf)
    return detections, confs


class PokerVisionDetector:
    """Détecteur local Poker : cartes (rangs + enseignes via templates), adversaires, pot, boutons et tapis."""

    def __init__(
        self,
        ocr_conf_threshold: float = 0.45,
        suit_match_threshold: float = 0.38,
        templates_dir: str = DEFAULT_TEMPLATES_DIR,
    ):
        self.ocr_conf_threshold = float(ocr_conf_threshold)
        self.suit_matcher = SuitTemplateMatcher(templates_dir=templates_dir, threshold=suit_match_threshold)
        self._prev_thumbs: dict[str, np.ndarray] = {}
        self._last_cards: dict[str, list[tuple[str, str]]] = {'player': [], 'board': []}
        self._last_opponents: int = 0
        self._last_pot: int | None = None
        self._last_can_check: bool | None = None
        self._last_to_call: int | None = None
        self._last_player_stack: int | None = None
        self._last_opponent_stacks: list[int] = []
        self._last_opp_stacks_ts: float = 0.0
        self._last_ui_refresh_ts: float = 0.0
        self._hand_sig: tuple | None = None
        self._hand_board_len: int = 0
        self._pending_pot_drop: tuple[int, int] | None = None
        self._last_conf: float = 0.0

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_cards = {'player': [], 'board': []}
        self._last_opponents = 0
        self._last_pot = None
        self._last_can_check = None
        self._last_to_call = None
        self._last_player_stack = None
        self._last_opponent_stacks = []
        self._last_opp_stacks_ts = 0.0
        self._last_ui_refresh_ts = 0.0
        self._hand_sig = None
        self._hand_board_len = 0
        self._pending_pot_drop = None
        self._last_conf = 0.0

    def has_changed(self, pil_img: Image.Image, key: str, sensitive: bool = False) -> bool:
        return _has_zone_changed(self._prev_thumbs, pil_img, key, sensitive=sensitive)

    def _sanitize_pot(
        self,
        raw_pot: int | None,
        player_cards: list[tuple[str, str]],
        board_cards: list[tuple[str, str]],
        player_stack: int | None,
        opp_stacks: list[int],
    ) -> int | None:
        """Filtre les pics OCR aberrants et les baisses transitoires au sein d'une même main."""
        hand_sig = tuple(player_cards[:2])
        is_new_hand = bool(
            hand_sig != self._hand_sig
            or (len(board_cards) == 0 and self._hand_board_len >= 3)
        )
        if is_new_hand:
            self._hand_sig = hand_sig
            self._hand_board_len = len(board_cards)
            self._pending_pot_drop = None
        else:
            self._hand_board_len = max(self._hand_board_len, len(board_cards))

        visible_stacks = (player_stack or 0) + sum(opp_stacks)
        if raw_pot is not None and visible_stacks >= 100 and raw_pot > max(5000, 6 * visible_stacks):
            return None if is_new_hand else self._last_pot

        if is_new_hand:
            return raw_pot

        if raw_pot is None:
            return self._last_pot

        if self._last_pot is not None and raw_pot < self._last_pot:
            if self._pending_pot_drop is not None and self._pending_pot_drop[0] == raw_pot:
                count = self._pending_pot_drop[1] + 1
            else:
                count = 1
            self._pending_pot_drop = (raw_pot, count)
            if count >= 2:
                self._pending_pot_drop = None
                return raw_pot
            return self._last_pot

        self._pending_pot_drop = None
        return raw_pot

    def _extract_ocr_detections(self, ocr_res, raw_arr: np.ndarray) -> tuple[list[dict], list[float]]:
        return _extract_card_ocr_detections(ocr_res, raw_arr, self.ocr_conf_threshold)

    def detect_cards(self, pil_img: Image.Image) -> tuple[list[tuple[str, str]], float]:
        if pil_img.width < 10 or pil_img.height < 10:
            return [], 0.0

        rgb_src = pil_img.convert('RGB')
        blocks = find_white_card_blocks(rgb_src)
        if not blocks:
            return [], 0.0

        bx0 = max(0, min(b[0] for b in blocks) - 20)
        by0 = max(0, min(b[1] for b in blocks) - 20)
        bx1 = min(rgb_src.width, max(b[2] for b in blocks) + 20)
        by1 = min(rgb_src.height, max(b[3] for b in blocks) + 20)
        rgb_img = rgb_src.crop((bx0, by0, bx1, by1))
        local_blocks = [(b[0] - bx0, b[1] - by0, b[2] - bx0, b[3] - by0) for b in blocks]

        scale = 1.0
        if rgb_img.height < 210 or rgb_img.width < 280:
            scale = min(2.0, max(210.0 / rgb_img.height, 280.0 / rgb_img.width))
            rgb_img = rgb_img.resize(
                (max(1, int(rgb_img.width * scale)), max(1, int(rgb_img.height * scale))),
                Image.LANCZOS,
            )

        raw_arr = np.asarray(rgb_img, dtype=np.uint8)
        work_arr = preprocess_card_crop(raw_arr)
        ocr_res, _ = get_shared_ocr()(work_arr)
        detections, confs = self._extract_ocr_detections(ocr_res, raw_arr)

        # Filet de sécurité rapide : découpe les cartes chevauchées et récupère les coins manqués (ex. 'J')
        slots = _split_overlapping_card_blocks(local_blocks)
        if len(slots) >= 2:
            fallbacks = 0
            for lx0, ly0, lx1, ly1 in slots:
                if fallbacks >= 3:
                    break
                if (ly1 - ly0) < 28:
                    continue
                sx0, sx1 = lx0 * scale - 6.0, lx1 * scale + 6.0
                if any(sx0 <= d['cx'] <= sx1 for d in detections):
                    continue
                fallbacks += 1
                rec = _recognize_missed_slot_rank(
                    raw_arr,
                    lx0 * scale,
                    ly0 * scale,
                    lx1 * scale,
                    ly1 * scale,
                    parse_poker_rank,
                    self.ocr_conf_threshold,
                )
                if rec is not None:
                    det_item, det_conf = rec
                    detections.append(det_item)
                    confs.append(det_conf)

        if not detections:
            return [], 0.0

        ref_bh = max(14.0, float(np.median([d['bh'] for d in detections])))
        for det in detections:
            det['suit'] = self.suit_matcher.detect_suit(
                raw_arr, det['tx0'], det['y0'], det['tx1'], det['y1'], ref_bh=ref_bh
            )

        kept = _deduplicate_card_detections(detections, raw_arr.shape[0])
        cards = [(d['rank'], d['suit']) for d in kept]
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return cards, avg_conf

    def detect_ranks(self, pil_img: Image.Image) -> list[str]:
        cards, _ = self.detect_cards(pil_img)
        return [r for r, _ in cards]

    def _run_ui_ocr(self, pil_img: Image.Image):
        if pil_img.width < 10 or pil_img.height < 10:
            return []
        work_arr = preprocess_ui_crop(np.asarray(pil_img.convert('RGB'), dtype=np.uint8))
        ocr_res, _ = get_shared_ocr()(work_arr)
        return ocr_res or []

    def detect_pot(self, pil_img: Image.Image) -> int | None:
        return parse_pot_text(self._run_ui_ocr(pil_img), conf_threshold=self.ocr_conf_threshold)

    def detect_action_state(self, pil_img: Image.Image) -> tuple[bool | None, int | None]:
        return parse_action_state(self._run_ui_ocr(pil_img), conf_threshold=self.ocr_conf_threshold)

    def detect_player_stack_from_crop(self, pil_img: Image.Image, mask_white_cards: bool = False) -> int | None:
        if pil_img.width < 10 or pil_img.height < 10:
            return None
        work = pil_img.convert('RGB')
        if mask_white_cards:
            blocks = find_white_card_blocks(work)
            if blocks:
                arr = np.asarray(work, dtype=np.uint8).copy()
                for x0, y0, x1, y1 in blocks:
                    arr[max(0, y0 - 4):min(arr.shape[0], y1 + 4), max(0, x0 - 4):min(arr.shape[1], x1 + 4)] = 0
                # Recadrer sur la zone utile hors cartes blanches
                nz_y, nz_x = np.where(np.any(arr > 0, axis=2))
                if len(nz_y) >= 10 and len(nz_x) >= 10:
                    arr = arr[nz_y.min():nz_y.max() + 1, nz_x.min():nz_x.max() + 1]
                work = Image.fromarray(arr)
        return parse_player_stack(self._run_ui_ocr(work), conf_threshold=self.ocr_conf_threshold)

    def detect_opponent_stacks_from_crop(
        self,
        pil_img: Image.Image,
        opp_box: tuple[int, int, int, int],
        exclude_boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> list[int]:
        if pil_img.width < 10 or pil_img.height < 10:
            return []
        arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8).copy()
        ox0, oy0, _, _ = opp_box
        h, w = arr.shape[:2]
        for ex0, ey0, ex1, ey1 in (exclude_boxes or []):
            lx0 = max(0, ex0 - ox0)
            ly0 = max(0, ey0 - oy0)
            lx1 = min(w, ex1 - ox0)
            ly1 = min(h, ey1 - oy0)
            if lx1 > lx0 and ly1 > ly0:
                arr[ly0:ly1, lx0:lx1] = 0
        return parse_opponent_stacks(
            self._run_ui_ocr(Image.fromarray(arr)),
            conf_threshold=self.ocr_conf_threshold,
        )

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        boxes = {
            key: resolve_poker_zone_box(key, zones, full_img.size)
            for key in POKER_DEFAULT_FRACS
        }
        crops = {key: full_img.crop(boxes[key]) for key in POKER_DEFAULT_FRACS}
        changed = {
            key: self.has_changed(crops[key], key, sensitive=(key in ('pot', 'actions', 'player_stack')))
            for key in POKER_DEFAULT_FRACS
        }
        now = time.monotonic()
        ui_periodic = bool(self._last_cards['player'] and (now - self._last_ui_refresh_ts) >= 0.50)

        if not force and not any(changed.values()) and not ui_periodic:
            return {
                'changed': False,
                'player': [r for r, _ in self._last_cards['player']],
                'board': [r for r, _ in self._last_cards['board']],
                'player_cards': list(self._last_cards['player']),
                'board_cards': list(self._last_cards['board']),
                'detected_opponents': self._last_opponents,
                'pot': self._last_pot,
                'can_check': self._last_can_check,
                'to_call': self._last_to_call,
                'player_stack': self._last_player_stack,
                'opponent_stacks': list(self._last_opponent_stacks),
                'conf': self._last_conf,
                'zones': {
                    'player': [r for r, _ in self._last_cards['player']],
                    'board': [r for r, _ in self._last_cards['board']],
                },
            }

        confs: list[float] = []
        for key in ('player', 'board'):
            if force or changed[key]:
                cards, conf = self.detect_cards(crops[key])
                self._last_cards[key] = cards
                if conf > 0:
                    confs.append(conf)

        if force or changed['opponents']:
            self._last_opponents = detect_active_opponents(crops['opponents'])
        if force or changed['actions']:
            self._last_can_check, self._last_to_call = self.detect_action_state(crops['actions'])

        # Tapis joueur (zone dédiée si calibrée, sinon bas de la zone joueur hors cartes blanches)
        if zones.get('player_stack') is not None:
            if force or changed['player_stack'] or changed['actions'] or ui_periodic:
                self._last_player_stack = self.detect_player_stack_from_crop(crops['player_stack'])
        elif force or changed['player']:
            self._last_player_stack = self.detect_player_stack_from_crop(crops['player'], mask_white_cards=True)

        # Tapis adverses (zone dédiée si calibrée, sinon zone adversaires en masquant pot et board)
        # Throttling à 0.6s hors changement de cartes pour éviter l'OCR répété sur animations
        cards_changed = force or changed['player'] or changed['board']
        if zones.get('opponent_stacks') is not None:
            if force or (changed['opponent_stacks'] and (cards_changed or (now - self._last_opp_stacks_ts) >= 0.60)):
                self._last_opponent_stacks = self.detect_opponent_stacks_from_crop(
                    crops['opponent_stacks'],
                    boxes['opponent_stacks'],
                    exclude_boxes=[boxes['pot'], boxes['board']],
                )
                self._last_opp_stacks_ts = now
        elif force or (changed['opponents'] and (cards_changed or (now - self._last_opp_stacks_ts) >= 0.60)):
            self._last_opponent_stacks = self.detect_opponent_stacks_from_crop(
                crops['opponents'],
                boxes['opponents'],
                exclude_boxes=[boxes['pot'], boxes['board']],
            )
            self._last_opp_stacks_ts = now

        if force or changed['pot'] or changed['actions'] or changed['player'] or changed['board'] or changed['player_stack'] or ui_periodic:
            raw_pot = self.detect_pot(crops['pot'])
            self._last_pot = self._sanitize_pot(
                raw_pot,
                self._last_cards['player'],
                self._last_cards['board'],
                self._last_player_stack,
                self._last_opponent_stacks,
            )

        if force or ui_periodic or changed['pot'] or changed['actions'] or changed['player_stack']:
            self._last_ui_refresh_ts = now

        if confs:
            self._last_conf = sum(confs) / len(confs)

        return {
            'changed': True,
            'player': [r for r, _ in self._last_cards['player']],
            'board': [r for r, _ in self._last_cards['board']],
            'player_cards': list(self._last_cards['player']),
            'board_cards': list(self._last_cards['board']),
            'detected_opponents': self._last_opponents,
            'pot': self._last_pot,
            'can_check': self._last_can_check,
            'to_call': self._last_to_call,
            'player_stack': self._last_player_stack,
            'opponent_stacks': list(self._last_opponent_stacks),
            'conf': self._last_conf,
            'zones': {
                'player': [r for r, _ in self._last_cards['player']],
                'board': [r for r, _ in self._last_cards['board']],
            },
        }


# ==============================================================================
# 6. Détecteur Draw Poker (5 cartes de gauche à droite)
# ==============================================================================

DRAW_POKER_DEFAULT_FRACS = {
    'hand': (0.18, 0.48, 0.88, 0.94),
}


def _filter_face_up_card_blocks(
    rgb_img: Image.Image,
    blocks: list[tuple[int, int, int, int]],
    min_white_frac: float = 0.30,
) -> list[tuple[int, int, int, int]]:
    """
    Filtre les blocs blancs qui contiennent une vraie surface blanche de carte
    (élimine les dos de cartes colorés entourés d'un fin liseré blanc).
    """
    if not blocks:
        return []
    arr = np.asarray(rgb_img, dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    white_mask = (hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 170)
    kept: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in blocks:
        patch = white_mask[y0:y1, x0:x1]
        if patch.size > 0 and float(np.mean(patch)) >= min_white_frac:
            kept.append((x0, y0, x1, y1))
    return kept


def _assign_slot_index(
    cx: float,
    cy: float,
    scaled_slots: list[tuple[float, float, float, float]],
) -> int | None:
    """Associe une détection à son emplacement de carte (index dans scaled_slots)."""
    for idx, (sx0, sy0, sx1, sy1) in enumerate(scaled_slots):
        if (sx0 - 6.0) <= cx <= (sx1 + 6.0) and (sy0 - 6.0) <= cy <= (sy1 + 6.0):
            return idx
    return None


def _deduplicate_draw_poker_detections(
    detections: list[dict],
    img_h: int,
    scaled_slots: list[tuple[float, float, float, float]],
) -> list[dict]:
    """
    Supprime le coin bas-droite d'une même carte Draw Poker sans jamais fusionner
    deux cartes adjacentes de même rang (même si une carte sélectionnée est décalée).
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (d['cy'], d['cx']))
    for det in ordered:
        det['_slot'] = _assign_slot_index(det['cx'], det['cy'], scaled_slots)

    kept: list[dict] = []
    paired: set[int] = set()

    for det in ordered:
        is_dup = False
        for idx, prev in enumerate(kept):
            if idx in paired or prev['rank'] != det['rank']:
                continue
            prev_slot = prev.get('_slot')
            det_slot = det.get('_slot')
            if prev_slot is not None and det_slot is not None and prev_slot != det_slot:
                continue

            prev_bh = prev.get('bh', 16.0)
            det_bh = det.get('bh', 16.0)
            ratio_h = det_bh / prev_bh
            if not (0.5 <= ratio_h <= 2.0):
                continue

            ref_h = max(prev_bh, det_bh)
            dy = det['cy'] - prev['cy']
            dx = det['cx'] - prev['cx']
            if prev_slot is not None and det_slot == prev_slot:
                if dy >= 0.8 * ref_h:
                    paired.add(idx)
                    is_dup = True
                    break
            elif 1.1 * ref_h <= dy <= max(8.5 * ref_h, img_h * 0.85) and -0.4 * ref_h <= dx <= 6.5 * ref_h:
                paired.add(idx)
                is_dup = True
                break
        if not is_dup:
            kept.append(det)

    kept.sort(key=lambda d: (d['cx'], d['cy']))
    return kept


class _OrderedCardRowVisionDetector:
    """Détecteur générique d'une rangée de N cartes ordonnées de gauche à droite."""

    ZONE_KEY: str = 'hand'
    DEFAULT_FRAC: tuple[float, float, float, float] = (0.18, 0.48, 0.88, 0.94)
    MAX_CARDS: int = 5

    def __init__(
        self,
        ocr_conf_threshold: float = 0.45,
        suit_match_threshold: float = 0.38,
        templates_dir: str = DEFAULT_TEMPLATES_DIR,
    ):
        self.ocr_conf_threshold = float(ocr_conf_threshold)
        self.suit_matcher = SuitTemplateMatcher(templates_dir=templates_dir, threshold=suit_match_threshold)
        self._prev_thumbs: dict[str, np.ndarray] = {}
        self._last_cards: list[tuple[str, str]] = []
        self._last_conf: float = 0.0
        self._recheck_next: bool = False

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_cards = []
        self._last_conf = 0.0
        self._recheck_next = False

    def has_changed(self, pil_img: Image.Image, key: str | None = None) -> bool:
        return _has_zone_changed(self._prev_thumbs, pil_img, key or self.ZONE_KEY)

    def detect_cards(self, pil_img: Image.Image) -> tuple[list[tuple[str, str]], float]:
        if pil_img.width < 10 or pil_img.height < 10:
            return [], 0.0

        rgb_src = pil_img.convert('RGB')
        raw_blocks = find_white_card_blocks(rgb_src)
        blocks = _filter_face_up_card_blocks(rgb_src, raw_blocks)
        if not blocks:
            return [], 0.0

        bx0 = max(0, min(b[0] for b in blocks) - 20)
        by0 = max(0, min(b[1] for b in blocks) - 20)
        bx1 = min(rgb_src.width, max(b[2] for b in blocks) + 20)
        by1 = min(rgb_src.height, max(b[3] for b in blocks) + 20)
        rgb_img = rgb_src.crop((bx0, by0, bx1, by1))
        local_blocks = [(b[0] - bx0, b[1] - by0, b[2] - bx0, b[3] - by0) for b in blocks]

        scale = 1.0
        if rgb_img.height < 210 or rgb_img.width < 280:
            scale = min(2.0, max(210.0 / rgb_img.height, 280.0 / rgb_img.width))
            rgb_img = rgb_img.resize(
                (max(1, int(rgb_img.width * scale)), max(1, int(rgb_img.height * scale))),
                Image.LANCZOS,
            )

        raw_arr = np.asarray(rgb_img, dtype=np.uint8)
        work_arr = preprocess_card_crop(raw_arr)
        ocr_res, _ = get_shared_ocr()(work_arr)
        detections, confs = _extract_card_ocr_detections(ocr_res, raw_arr, self.ocr_conf_threshold)

        slots = _split_overlapping_card_blocks(local_blocks)
        scaled_slots = [(lx0 * scale, ly0 * scale, lx1 * scale, ly1 * scale) for lx0, ly0, lx1, ly1 in slots]

        if len(slots) >= 2:
            fallbacks = 0
            for lx0, ly0, lx1, ly1 in slots:
                if fallbacks >= self.MAX_CARDS:
                    break
                if (ly1 - ly0) < 28:
                    continue
                sx0, sy0, sx1, sy1 = lx0 * scale, ly0 * scale, lx1 * scale, ly1 * scale
                if any(
                    (sx0 - 6.0) <= d['cx'] <= (sx1 + 6.0)
                    and (sy0 - 6.0) <= d['cy'] <= (sy0 + 0.55 * (sy1 - sy0))
                    for d in detections
                ):
                    continue
                fallbacks += 1
                rec = _recognize_missed_slot_rank(
                    raw_arr,
                    sx0,
                    sy0,
                    sx1,
                    sy1,
                    parse_poker_rank,
                    self.ocr_conf_threshold,
                )
                if rec is not None:
                    det_item, det_conf = rec
                    detections.append(det_item)
                    confs.append(det_conf)

        if not detections:
            return [], 0.0

        ref_bh = max(14.0, float(np.median([d['bh'] for d in detections])))
        for det in detections:
            det['suit'] = self.suit_matcher.detect_suit(
                raw_arr, det['tx0'], det['y0'], det['tx1'], det['y1'], ref_bh=ref_bh
            )

        kept = _deduplicate_draw_poker_detections(detections, raw_arr.shape[0], scaled_slots)
        cards = [(d['rank'], d['suit']) for d in kept[:self.MAX_CARDS]]
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return cards, avg_conf

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        crop = crop_box(full_img, zones.get(self.ZONE_KEY), self.DEFAULT_FRAC)
        changed = self.has_changed(crop, self.ZONE_KEY)
        need_ocr = bool(force or changed or self._recheck_next)
        self._recheck_next = changed

        if not need_ocr:
            return {
                'changed': False,
                'cards': list(self._last_cards),
                'ranks': [r for r, _ in self._last_cards],
                'conf': self._last_conf,
            }

        cards, conf = self.detect_cards(crop)
        self._last_cards = cards
        if conf > 0:
            self._last_conf = conf
        elif not cards:
            self._last_conf = 0.0

        return {
            'changed': True,
            'cards': list(self._last_cards),
            'ranks': [r for r, _ in self._last_cards],
            'conf': self._last_conf,
        }


class DrawPokerVisionDetector(_OrderedCardRowVisionDetector):
    """Détecteur local Draw Poker : lit jusqu'à 5 cartes de gauche à droite (rangs + enseignes)."""

    ZONE_KEY = 'hand'
    DEFAULT_FRAC = DRAW_POKER_DEFAULT_FRACS['hand']
    MAX_CARDS = 5
