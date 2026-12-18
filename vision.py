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

def resolve_zone_box(
    img_size: tuple[int, int] | Image.Image,
    box,
    default_fracs: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Résout et borne une zone (x0, y0, x1, y1) sur l'image ou les dimensions données."""
    w, h = img_size.size if isinstance(img_size, Image.Image) else (int(img_size[0]), int(img_size[1]))
    if box is not None and len(box) == 4:
        x0, y0, x1, y1 = box
    else:
        x0, y0, x1, y1 = (
            w * default_fracs[0],
            h * default_fracs[1],
            w * default_fracs[2],
            h * default_fracs[3],
        )
    rx0 = max(0, min(w - 1, int(x0)))
    ry0 = max(0, min(h - 1, int(y0)))
    rx1 = max(rx0 + 1, min(w, int(x1)))
    ry1 = max(ry0 + 1, min(h, int(y1)))
    return (rx0, ry0, rx1, ry1)


def crop_box(full_img: Image.Image, box, default_fracs: tuple[float, float, float, float]) -> Image.Image:
    """Découpe une zone (x0, y0, x1, y1) ou des fractions (0..1) dans full_img."""
    return full_img.crop(resolve_zone_box(full_img, box, default_fracs))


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


def _split_blackjack_card_blocks(blocks: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Découpe les blocs blancs Blackjack en emplacements de cartes (bandes chevauchées + carte finale)."""
    slots: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in blocks:
        bw = x1 - x0
        bh = y1 - y0
        if bh > 0 and bw > 0.90 * bh:
            card_w = min(float(bw), 0.68 * bh)
            exposed = max(0.0, float(bw) - card_w)
            n_left = max(1, min(4, int(round(exposed / (0.36 * bh)))))
            step_left = exposed / n_left if exposed > 0.0 else 0.0
            for idx in range(n_left):
                sx0 = int(round(x0 + idx * step_left))
                sx1 = int(round(x0 + (idx + 1) * step_left))
                if sx1 - sx0 >= 16:
                    slots.append((sx0, y0, sx1, y1))
            rx0 = int(round(x0 + exposed))
            if x1 - rx0 >= 16:
                slots.append((rx0, y0, x1, y1))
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
    if sw < 0.55 * sh:
        cx1 = min(w_img, int(sx1) + 2)
    else:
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


BLACKJACK_CHIP_DENOMINATIONS: tuple[int, ...] = (1, 5, 10, 25, 50, 100, 250, 500, 1000)

BLACKJACK_DEFAULT_FRACS: dict[str, tuple[float, float, float, float]] = {
    'dealer': (0.15, 0.10, 0.85, 0.48),
    'player': (0.15, 0.50, 0.85, 0.90),
    'balance': (0.72, 0.08, 0.96, 0.20),
    'actions': (0.06, 0.30, 0.31, 0.62),
    'betting': (0.38, 0.72, 0.82, 1.00),
}

_BJ_ALLOWED_MONEY_WORDS = {
    'altecoin', 'altecoins', 'coin', 'coins', 'solde', 'balance',
    'mise', 'en', 'jeu', 'gain', 'jeton', 'jetons', 'k', 'm', 'eur', 'usd',
}
_BJ_CHIP_TOKEN_MAP = {
    '1': 1,
    '5': 5,
    '10': 10,
    '25': 25,
    '50': 50,
    '100': 100,
    '250': 250,
    '500': 500,
    '1k': 1000,
    '1000': 1000,
}


def resolve_blackjack_zone_box(
    key: str,
    zones: dict,
    img_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Résout la boîte (x0, y0, x1, y1) d'une zone Blackjack (calibrée ou par défaut)."""
    w, h = img_size
    box = zones.get(key) if zones else None
    if box is not None and len(box) == 4:
        x0, y0, x1, y1 = box
    else:
        fracs = BLACKJACK_DEFAULT_FRACS[key]
        x0, y0, x1, y1 = (w * fracs[0], h * fracs[1], w * fracs[2], h * fracs[3])
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    return (x0, y0, x1, y1)


def parse_bj_money_amount(text: str, allow_zero: bool = True) -> int | None:
    """
    Extrait un montant entier depuis un texte UI Blackjack (Altemarket ou générique).
    Gère '1200altecoins', '1 200 altecoins', '0', '1', '2.5k', '$50', '€100'.
    Rejette les tirets ('—', '一', '-'), symboles '%', '/', ':', '+', et pseudos.
    """
    if not text:
        return None
    raw = str(text).strip()
    if not raw or raw in ('-', '--', '—', '–', '一', '_'):
        return None
    if any(c in raw for c in ('%', '/', ':', '+', '—', '一')):
        return None

    norm_words = [w.lower().translate(_ACCENT_TRANS) for w in _WORD_ALPHA_RE.findall(raw)]
    if any(w not in _BJ_ALLOWED_MONEY_WORDS for w in norm_words):
        return None

    # Suffixe K / M (ex: "2.5k", "1.2M")
    cleaned = re.sub(
        r'\b(?:' + '|'.join(_BJ_ALLOWED_MONEY_WORDS - {'k', 'm'}) + r')\b',
        '',
        raw,
        flags=re.IGNORECASE,
    ).strip()
    m_km = _KM_AMOUNT_RE.match(cleaned)
    if m_km:
        num = float(m_km.group(1).replace(',', '.'))
        mult = 1000 if m_km.group(2).lower() == 'k' else 1_000_000
        val = int(round(num * mult))
        if val == 0 and allow_zero:
            return 0
        return val if val >= 1 else None

    num_part = re.sub(r'[A-Za-zÀ-ÿ$€£]+', ' ', raw).strip()
    if not num_part:
        return None
    m_num = re.search(r'\d[\d\s.,]*', num_part)
    if not m_num:
        return None
    token = re.sub(r'\s+', '', m_num.group(0))
    if not token:
        return None

    if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+', token):
        val = int(re.sub(r'[.,]', '', token))
    elif re.fullmatch(r'\d+[.,]\d{1,2}', token):
        val = int(round(float(token.replace(',', '.'))))
    else:
        digits = re.sub(r'\D', '', token)
        if not digits:
            return None
        val = int(digits)

    if val == 0:
        return 0 if allow_zero else None
    return val if val >= 1 else None


def _is_button_enabled(
    rgb_arr: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> bool:
    """Vérifie le contraste texte/fond d'un bouton dans l'image non-upscalée."""
    h, w = rgb_arr.shape[:2]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    pad_x = max(20.0, 0.6 * bw)
    pad_y = max(8.0, 0.7 * bh)
    px0 = max(0, int(cx - pad_x))
    px1 = min(w, int(cx + pad_x))
    py0 = max(0, int(cy - pad_y))
    py1 = min(h, int(cy + pad_y))
    if px1 <= px0 or py1 <= py0:
        return False
    patch = rgb_arr[py0:py1, px0:px1]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    p50 = float(np.percentile(gray, 50))
    p95 = float(np.percentile(gray, 95))
    max_val = int(gray.max())
    return bool(max_val >= 155 and p95 >= 130.0 and (p95 - p50) >= 50.0)


def _normalize_bj_ui_token(text: str) -> str:
    """Normalise un libellé de bouton Blackjack (minuscules, sans accents ni ponctuation)."""
    lower = str(text).strip().lower().translate(_ACCENT_TRANS)
    return re.sub(r'[^a-z0-9]+', '', lower)


def _match_action_button_key(norm: str, has_insurance_ctx: bool = False) -> str | None:
    """Associe un texte normalisé à un identifiant canonique de bouton d'action."""
    if not norm:
        return None
    if 'miseenjeu' in norm:
        return None
    if any(k in norm for k in ('distribuer', 'distrib', 'deal')):
        return 'deal'
    if any(k in norm for k in ('tirer', 'tire', 'hit')):
        return 'hit'
    if any(k in norm for k in ('rester', 'rest', 'stand')):
        return 'stand'
    if any(k in norm for k in ('doubler', 'doubl')):
        return 'double'
    if any(k in norm for k in ('separer', 'separ', 'split')):
        return 'split'
    if any(k in norm for k in ('rejouer', 'nouvelle', 'rebet', 'mememise')):
        return 'new_round'
    if any(k in norm for k in ('refuser', 'passer', 'noinsurance')) or norm == 'non':
        return 'insurance_no'
    if any(k in norm for k in ('assurer', 'assurance')) or (has_insurance_ctx and norm == 'oui'):
        return 'insurance_yes'
    return None


class BlackjackVisionDetector:
    """Détecteur local Blackjack : cartes (rangs), solde, boutons, mise, gains et jetons."""

    DEFAULT_FRACS = BLACKJACK_DEFAULT_FRACS

    def __init__(self, ocr_conf_threshold: float = 0.45):
        self.ocr_conf_threshold = float(ocr_conf_threshold)
        self._prev_thumbs: dict[str, np.ndarray] = {}
        self._last_results: dict[str, list] = {'dealer': [], 'player': [], 'player_hands': []}
        self._last_active_hand: int | None = None
        self._last_conf: float = 0.0
        self._recheck_next: dict[str, bool] = {'dealer': False, 'player': False}
        self._last_buttons: dict[str, dict] = {}
        self._last_chips: dict[int, dict] = {}
        self._last_money: dict[str, dict] = {
            'balance': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
            'current_bet': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
            'gain': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
        }
        self._last_phase: str = 'unknown'
        self._last_ui_refresh_ts: float = 0.0

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_results = {'dealer': [], 'player': [], 'player_hands': []}
        self._last_active_hand = None
        self._last_conf = 0.0
        self._recheck_next = {'dealer': False, 'player': False}
        self._last_buttons = {}
        self._last_chips = {}
        self._last_money = {
            'balance': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
            'current_bet': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
            'gain': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
        }
        self._last_phase = 'unknown'
        self._last_ui_refresh_ts = 0.0

    def has_changed(self, pil_img: Image.Image, key: str, sensitive: bool = False) -> bool:
        return _has_zone_changed(self._prev_thumbs, pil_img, key, sensitive=sensitive)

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

        slots = _split_blackjack_card_blocks(local_blocks)
        if slots:
            fallbacks = 0
            for lx0, ly0, lx1, ly1 in slots:
                if fallbacks >= 5:
                    break
                sx0, sx1 = lx0 * scale - 4.0, lx1 * scale + 4.0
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

    @staticmethod
    def _run_scaled_ocr(rgb_arr: np.ndarray, scale: float, conf_threshold: float) -> list[dict]:
        """Exécute RapidOCR sur `rgb_arr` (éventuellement agrandi) et ramène les boîtes à l'échelle 1:1."""
        if rgb_arr.size == 0 or rgb_arr.shape[0] < 8 or rgb_arr.shape[1] < 8:
            return []
        if scale != 1.0:
            work = cv2.resize(
                rgb_arr,
                (max(1, int(round(rgb_arr.shape[1] * scale))), max(1, int(round(rgb_arr.shape[0] * scale)))),
                interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
            )
        else:
            work = rgb_arr
        ocr_res, _ = get_shared_ocr()(work)
        items: list[dict] = []
        for item in (ocr_res or []):
            if not item or len(item) < 3:
                continue
            box, raw_txt, score = item[0], str(item[1]).strip(), item[2]
            try:
                conf = float(score)
            except (TypeError, ValueError):
                continue
            if conf < conf_threshold:
                continue
            xs = [pt[0] / scale for pt in box]
            ys = [pt[1] / scale for pt in box]
            x0, x1 = float(min(xs)), float(max(xs))
            y0, y1 = float(min(ys)), float(max(ys))
            items.append({
                'raw': raw_txt,
                'norm': _normalize_bj_ui_token(raw_txt),
                'conf': conf,
                'x0': x0,
                'y0': y0,
                'x1': x1,
                'y1': y1,
                'cx': 0.5 * (x0 + x1),
                'cy': 0.5 * (y0 + y1),
                'bw': max(1.0, x1 - x0),
                'bh': max(1.0, y1 - y0),
            })
        return items

    def detect_balance(self, pil_img: Image.Image, offset: tuple[int, int] = (0, 0)) -> dict:
        """Détecte le solde (altecoins / devise) dans la zone supérieure droite."""
        empty = {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0}
        if pil_img.width < 10 or pil_img.height < 10:
            return empty
        arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
        h, w = arr.shape[:2]
        scale = 2.0 if (w < 520 or h < 140) else 1.0
        items = self._run_scaled_ocr(arr, scale, self.ocr_conf_threshold)
        if not items:
            return empty

        ox, oy = int(offset[0]), int(offset[1])
        currency_kws = ('altecoin', 'coin', 'solde', 'balance')

        # Passe 1 : boîte contenant directement la devise + montant
        for it in items:
            if any(k in it['norm'] for k in currency_kws) or any(s in it['raw'] for s in ('$', '€', '£')):
                amt = parse_bj_money_amount(it['raw'], allow_zero=True)
                if amt is not None:
                    bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                            ox + int(round(it['x1'])), oy + int(round(it['y1'])))
                    return {
                        'amount': amt,
                        'raw': it['raw'],
                        'bbox': bbox,
                        'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                        'conf': it['conf'],
                    }

        # Passe 2 : nombre aligné horizontalement à gauche d'un mot devise séparé
        for it_kw in items:
            if any(k in it_kw['norm'] for k in currency_kws):
                for it_num in items:
                    if it_num is it_kw:
                        continue
                    if (
                        abs(it_num['cy'] - it_kw['cy']) <= max(14.0, it_kw['bh'])
                        and -4.0 <= (it_kw['x0'] - it_num['x1']) <= 45.0
                    ):
                        amt = parse_bj_money_amount(it_num['raw'], allow_zero=True)
                        if amt is not None:
                            bbox = (ox + int(round(it_num['x0'])), oy + int(round(it_num['y0'])),
                                    ox + int(round(it_num['x1'])), oy + int(round(it_num['y1'])))
                            return {
                                'amount': amt,
                                'raw': f"{it_num['raw']} {it_kw['raw']}",
                                'bbox': bbox,
                                'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                                'conf': min(it_num['conf'], it_kw['conf']),
                            }

        # Passe 3 : premier montant valide dans la zone
        for it in items:
            amt = parse_bj_money_amount(it['raw'], allow_zero=True)
            if amt is not None:
                bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                        ox + int(round(it['x1'])), oy + int(round(it['y1'])))
                return {
                    'amount': amt,
                    'raw': it['raw'],
                    'bbox': bbox,
                    'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                    'conf': it['conf'],
                }
        return empty

    def _read_value_below_label(
        self,
        arr: np.ndarray,
        label_item: dict,
        items: list[dict],
        offset: tuple[int, int],
    ) -> dict:
        """Lit la valeur numérique affichée sous un libellé ('Mise en jeu', 'Gain')."""
        h, w = arr.shape[:2]
        ox, oy = int(offset[0]), int(offset[1])
        lx0, ly1, lx1, lh = label_item['x0'], label_item['y1'], label_item['x1'], label_item['bh']

        # 1. Chercher parmi les boîtes OCR déjà détectées juste sous le libellé
        for it in items:
            if it is label_item:
                continue
            if (
                it['x1'] >= lx0 - 15.0
                and it['x0'] <= max(lx1 + 45.0, lx0 + 80.0)
                and (ly1 - 2.0) <= it['y0'] <= (ly1 + max(28.0, 2.8 * lh))
            ):
                amt = parse_bj_money_amount(it['raw'], allow_zero=True)
                if amt is not None:
                    bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                            ox + int(round(it['x1'])), oy + int(round(it['y1'])))
                    return {
                        'amount': amt,
                        'raw': it['raw'],
                        'bbox': bbox,
                        'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                        'conf': it['conf'],
                    }

        # 2. Sous-crop agrandi 3x sur le fond d'origine (use_det=True lit fidèlement '0' et '1')
        cx0 = max(0, int(lx0) - 8)
        cx1 = min(w, int(max(lx1 + 30.0, lx0 + 80.0)))
        cy0 = max(0, int(ly1) - 2)
        cy1 = min(h, int(ly1 + max(24.0, 2.6 * lh)))
        if cx1 - cx0 >= 10 and cy1 - cy0 >= 8:
            sub = arr[cy0:cy1, cx0:cx1]
            sub_items = self._run_scaled_ocr(sub, 3.0, min(0.35, self.ocr_conf_threshold))
            for it in sub_items:
                amt = parse_bj_money_amount(it['raw'], allow_zero=True)
                if amt is not None:
                    bbox = (ox + cx0 + int(round(it['x0'])), oy + cy0 + int(round(it['y0'])),
                            ox + cx0 + int(round(it['x1'])), oy + cy0 + int(round(it['y1'])))
                    return {
                        'amount': amt,
                        'raw': it['raw'],
                        'bbox': bbox,
                        'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                        'conf': it['conf'],
                    }
        return {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0}

    def detect_action_panel(
        self,
        pil_img: Image.Image,
        offset: tuple[int, int] = (0, 0),
    ) -> tuple[dict[str, dict], dict[str, dict]]:
        """Détecte les boutons d'action (Distribuer, Tirer, Rester, Doubler, Séparer...) et Mise en jeu / Gain."""
        buttons: dict[str, dict] = {}
        money_info: dict[str, dict] = {
            'current_bet': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
            'gain': {'amount': None, 'raw': '', 'bbox': None, 'center': None, 'conf': 0.0},
        }
        if pil_img.width < 10 or pil_img.height < 10:
            return buttons, money_info

        arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
        w = arr.shape[1]
        scale = 2.5 if w < 320 else (2.0 if w < 500 else (1.2 if w < 750 else 1.0))
        items = self._run_scaled_ocr(arr, scale, self.ocr_conf_threshold)
        if not items:
            return buttons, money_info

        ox, oy = int(offset[0]), int(offset[1])
        has_insurance_ctx = any(
            k in it['norm'] for it in items for k in ('assur', 'refuser', 'noinsurance')
        )

        bet_label = None
        gain_label = None
        for it in items:
            norm = it['norm']
            if 'miseenjeu' in norm or (norm == 'mise' and bet_label is None):
                bet_label = it
                continue
            if any(k in norm for k in ('gain', 'gan', 'gein')) and gain_label is None:
                gain_label = it
                continue

            key = _match_action_button_key(norm, has_insurance_ctx=has_insurance_ctx)
            if key is None:
                continue
            enabled = _is_button_enabled(arr, it['x0'], it['y0'], it['x1'], it['y1'])
            bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                    ox + int(round(it['x1'])), oy + int(round(it['y1'])))
            candidate = {
                'label': it['raw'],
                'bbox': bbox,
                'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                'enabled': enabled,
                'conf': it['conf'],
            }
            if key not in buttons or candidate['conf'] > buttons[key]['conf']:
                buttons[key] = candidate

        if bet_label is not None:
            money_info['current_bet'] = self._read_value_below_label(arr, bet_label, items, offset)
        if gain_label is not None:
            money_info['gain'] = self._read_value_below_label(arr, gain_label, items, offset)
        return buttons, money_info

    def detect_betting_zone(
        self,
        pil_img: Image.Image,
        offset: tuple[int, int] = (0, 0),
    ) -> tuple[dict[str, dict], dict[int, dict]]:
        """Détecte le cercle jaune MISE, les boutons Annuler/Effacer et les 9 jetons (1..1k)."""
        betting_buttons: dict[str, dict] = {}
        chips: dict[int, dict] = {}
        if pil_img.width < 10 or pil_img.height < 10:
            return betting_buttons, chips

        arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
        h, w = arr.shape[:2]
        ox, oy = int(offset[0]), int(offset[1])
        scale = 2.0 if w < 550 else (1.4 if w < 800 else 1.0)
        items = self._run_scaled_ocr(arr, scale, self.ocr_conf_threshold)

        ocr_mise = None
        ocr_chip_candidates: list[tuple[int, dict]] = []
        for it in items:
            norm = it['norm']
            if any(k in norm for k in ('annul', 'arnul', 'arnus', 'undo')):
                bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                        ox + int(round(it['x1'])), oy + int(round(it['y1'])))
                betting_buttons['undo'] = {
                    'label': it['raw'],
                    'bbox': bbox,
                    'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                    'enabled': _is_button_enabled(arr, it['x0'], it['y0'], it['x1'], it['y1']),
                    'conf': it['conf'],
                }
            elif any(k in norm for k in ('effac', 'efac', 'elac', 'facer', 'clear')):
                bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                        ox + int(round(it['x1'])), oy + int(round(it['y1'])))
                betting_buttons['clear'] = {
                    'label': it['raw'],
                    'bbox': bbox,
                    'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                    'enabled': _is_button_enabled(arr, it['x0'], it['y0'], it['x1'], it['y1']),
                    'conf': it['conf'],
                }
            elif norm == 'mise':
                ocr_mise = it
            elif norm in _BJ_CHIP_TOKEN_MAP and it['cy'] >= h * 0.45:
                ocr_chip_candidates.append((_BJ_CHIP_TOKEN_MAP[norm], it))

        # Cercle jaune MISE par HSV (fonctionne même quand un jeton recouvre le mot 'MISE')
        btn_top_local = min(
            (b['bbox'][1] - oy for b in betting_buttons.values()),
            default=h,
        )
        y_limit = min(int(h * 0.75), max(30, btn_top_local - 18))
        hsv_top = cv2.cvtColor(arr[:y_limit, :], cv2.COLOR_RGB2HSV)
        ymask = (
            (hsv_top[:, :, 0] >= 18)
            & (hsv_top[:, :, 0] <= 38)
            & (hsv_top[:, :, 1] >= 95)
            & (hsv_top[:, :, 2] >= 110)
        ).astype(np.uint8) * 255
        ymask = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(ymask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_ring = None
        best_area = 0
        min_ring_sz = max(28, int(w * 0.08))
        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw >= min_ring_sz and ch >= min_ring_sz and 0.70 <= (cw / max(1.0, float(ch))) <= 1.35:
                area = cw * ch
                if area > best_area:
                    best_area = area
                    best_ring = (x, y, x + cw, y + ch)

        local_bet_y1 = None
        if best_ring is not None:
            rx0, ry0, rx1, ry1 = best_ring
            local_bet_y1 = ry1
            bbox = (ox + rx0, oy + ry0, ox + rx1, oy + ry1)
            betting_buttons['bet_spot'] = {
                'label': 'MISE',
                'bbox': bbox,
                'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                'enabled': True,
                'conf': 0.95,
            }
        elif ocr_mise is not None:
            local_bet_y1 = int(round(ocr_mise['y1']))
            bbox = (ox + int(round(ocr_mise['x0'])), oy + int(round(ocr_mise['y0'])),
                    ox + int(round(ocr_mise['x1'])), oy + int(round(ocr_mise['y1'])))
            betting_buttons['bet_spot'] = {
                'label': ocr_mise['raw'],
                'bbox': bbox,
                'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                'enabled': True,
                'conf': ocr_mise['conf'],
            }

        # Filtrage de la rangée horizontale des jetons lus en OCR
        confirmed: dict[int, dict] = {}
        if ocr_chip_candidates:
            med_cy = float(np.median([it['cy'] for _, it in ocr_chip_candidates]))
            y_tol = max(14.0, h * 0.14)
            for val, it in ocr_chip_candidates:
                if abs(it['cy'] - med_cy) <= y_tol and it['cy'] < btn_top_local:
                    if val not in confirmed or it['conf'] > confirmed[val]['conf']:
                        confirmed[val] = {
                            'cx': it['cx'],
                            'cy': it['cy'],
                            'conf': it['conf'],
                            'inferred': False,
                        }

        # Détection des contours circulaires de jetons + OCR direct sur ceux manqués (ex: '5', '1k')
        band_y0 = max(int(h * 0.42), (local_bet_y1 - 4) if local_bet_y1 is not None else int(h * 0.48))
        band_y1 = min(h, btn_top_local + 2) if betting_buttons.keys() & {'undo', 'clear'} else int(h * 0.94)
        if confirmed and (band_y1 - band_y0) > int(h * 0.35):
            c_med_y = float(np.median([c['cy'] for c in confirmed.values()]))
            half_band = max(26, int(h * 0.18))
            band_y0 = max(band_y0, int(c_med_y - half_band))
            band_y1 = min(band_y1, int(c_med_y + half_band))

        contours_local: list[tuple[float, float, int, int]] = []
        if band_y1 - band_y0 >= 18:
            strip = arr[band_y0:band_y1, :]
            bg_col = np.median(strip.reshape(-1, 3), axis=0)
            dist = np.linalg.norm(strip.astype(np.float32) - bg_col, axis=2)
            cmask = (dist > 32.0).astype(np.uint8) * 255
            cmask = cv2.erode(cmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
            c_cnts, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in c_cnts:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw >= 16 and ch >= 16 and 0.68 <= (cw / max(1.0, float(ch))) <= 1.40:
                    ccx = x + 0.5 * cw
                    ccy = band_y0 + y + 0.5 * ch
                    contours_local.append((ccx, ccy, cw, ch))

                    # Si aucune détection OCR à proximité, tenter reconnaissance directe sur le cœur du jeton
                    if any(abs(c['cx'] - ccx) <= max(14.0, cw * 0.6) for c in confirmed.values()):
                        continue
                    px = int(cw * 0.18)
                    py = int(ch * 0.24)
                    inner = strip[y + py:y + ch - py, x + px:x + cw - px]
                    if inner.size <= 0 or inner.shape[0] < 4 or inner.shape[1] < 4:
                        continue
                    up = cv2.resize(inner, (inner.shape[1] * 3, inner.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
                    rec_res, _ = get_shared_ocr()(up, use_det=False, use_cls=False, use_rec=True)
                    for r_item in (rec_res or []):
                        if not r_item or len(r_item) < 2:
                            continue
                        tok = _normalize_bj_ui_token(str(r_item[0]))
                        try:
                            r_conf = float(r_item[1])
                        except (TypeError, ValueError):
                            continue
                        if tok in _BJ_CHIP_TOKEN_MAP and r_conf >= 0.38:
                            val = _BJ_CHIP_TOKEN_MAP[tok]
                            if val not in confirmed or r_conf > confirmed[val]['conf']:
                                confirmed[val] = {
                                    'cx': ccx,
                                    'cy': ccy,
                                    'conf': r_conf,
                                    'inferred': False,
                                }

        # Complétion / recalage géométrique sur la grille des 9 jetons
        denom_index = {val: idx for idx, val in enumerate(BLACKJACK_CHIP_DENOMINATIONS)}
        pts = [(denom_index[val], info['cx'], info['cy']) for val, info in confirmed.items() if val in denom_index]
        est_r = 14.0
        if len(pts) >= 2:
            slopes = [
                (pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
                for i in range(len(pts))
                for j in range(i + 1, len(pts))
                if pts[j][0] != pts[i][0]
            ]
            pos_slopes = [s for s in slopes if s > 12.0]
            if pos_slopes:
                step = float(np.median(pos_slopes))
                x0_grid = float(np.median([cx - idx * step for idx, cx, _ in pts]))
                y_grid = float(np.median([cy for _, _, cy in pts]))
                est_r = max(10.0, step * 0.45)

                for idx, val in enumerate(BLACKJACK_CHIP_DENOMINATIONS):
                    if val in confirmed:
                        continue
                    px = x0_grid + idx * step
                    py = y_grid
                    if not (0.0 <= px < float(w) and 0.0 <= py < float(h)):
                        continue
                    # Recalage éventuel sur un contour circulaire proche
                    snap = None
                    best_d = 0.35 * step
                    for ccx, ccy, cw, ch in contours_local:
                        d = abs(ccx - px)
                        if d <= best_d and abs(ccy - py) <= max(14.0, 0.5 * step):
                            best_d = d
                            snap = (ccx, ccy)
                    if snap is not None:
                        px, py = snap
                    confirmed[val] = {
                        'cx': px,
                        'cy': py,
                        'conf': 0.70,
                        'inferred': True,
                    }

        if contours_local and est_r == 14.0:
            est_r = max(10.0, 0.5 * float(np.median([c[2] for c in contours_local])))

        for val in BLACKJACK_CHIP_DENOMINATIONS:
            info = confirmed.get(val)
            if info is None:
                continue
            cx_l, cy_l = info['cx'], info['cy']
            bx0 = max(0, int(round(cx_l - est_r)))
            by0 = max(0, int(round(cy_l - est_r)))
            bx1 = min(w, int(round(cx_l + est_r)))
            by1 = min(h, int(round(cy_l + est_r)))
            patch = arr[by0:by1, bx0:bx1]
            selected = False
            if patch.size > 0:
                p_hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
                white_edge = (p_hsv[:, :, 1] <= 55) & (p_hsv[:, :, 2] >= 220)
                selected = float(np.mean(white_edge)) >= 0.25
            chips[val] = {
                'value': val,
                'bbox': (ox + bx0, oy + by0, ox + bx1, oy + by1),
                'center': (ox + int(round(cx_l)), oy + int(round(cy_l))),
                'conf': info['conf'],
                'inferred': info['inferred'],
                'selected': selected,
            }

        return betting_buttons, chips

    @staticmethod
    def _infer_phase(buttons: dict[str, dict], dealer: list[str], player_hands: list[list[str]]) -> str:
        """Déduit la phase actuelle de la manche Blackjack."""
        ins_no = buttons.get('insurance_no')
        if ins_no and ins_no.get('enabled'):
            return 'insurance'
        hit_btn = buttons.get('hit')
        stand_btn = buttons.get('stand')
        if (hit_btn and hit_btn.get('enabled')) or (stand_btn and stand_btn.get('enabled')):
            return 'playing'
        if 'deal' in buttons:
            return 'betting'
        if 'new_round' in buttons:
            return 'round_over'
        if len(dealer) >= 1 and any(len(h) >= 2 for h in player_hands):
            return 'playing'
        return 'unknown'

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        boxes = {
            key: resolve_blackjack_zone_box(key, zones, full_img.size)
            for key in BLACKJACK_DEFAULT_FRACS
        }
        crops = {key: full_img.crop(boxes[key]) for key in BLACKJACK_DEFAULT_FRACS}
        changed = {
            key: self.has_changed(crops[key], key, sensitive=(key in ('balance', 'actions', 'betting')))
            for key in BLACKJACK_DEFAULT_FRACS
        }

        now = time.monotonic()
        ui_periodic = (now - self._last_ui_refresh_ts) >= 0.40

        need_cards = {
            key: bool(force or changed[key] or self._recheck_next[key])
            for key in ('dealer', 'player')
        }
        self._recheck_next = {key: changed[key] for key in ('dealer', 'player')}

        need_balance = bool(force or changed['balance'] or ui_periodic or self._last_money['balance']['amount'] is None)
        need_actions = bool(force or changed['actions'] or ui_periodic or not self._last_buttons)
        need_betting = bool(force or changed['betting'] or ui_periodic or not self._last_chips)

        if not any(need_cards.values()) and not need_balance and not need_actions and not need_betting:
            return {
                'changed': False,
                'dealer': list(self._last_results['dealer']),
                'player': list(self._last_results['player']),
                'player_hands': [list(h) for h in self._last_results['player_hands']],
                'active_hand_idx': self._last_active_hand,
                'conf': self._last_conf,
                'buttons': dict(self._last_buttons),
                'chips': dict(self._last_chips),
                'money': {k: dict(v) for k, v in self._last_money.items()},
                'phase': self._last_phase,
                'zone_boxes': boxes,
            }

        confs: list[float] = []
        if need_cards['dealer']:
            d_ranks, d_conf = self.detect_ranks(crops['dealer'], min_cards=1)
            self._last_results['dealer'] = d_ranks
            if d_conf > 0:
                confs.append(d_conf)

        if need_cards['player']:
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

        if need_balance:
            bal = self.detect_balance(crops['balance'], offset=(boxes['balance'][0], boxes['balance'][1]))
            self._last_money['balance'] = bal

        merged_buttons = dict(self._last_buttons)
        if need_actions:
            act_btns, act_money = self.detect_action_panel(
                crops['actions'],
                offset=(boxes['actions'][0], boxes['actions'][1]),
            )
            for k in ('deal', 'hit', 'stand', 'double', 'split', 'new_round', 'insurance_no', 'insurance_yes'):
                merged_buttons.pop(k, None)
            merged_buttons.update(act_btns)
            self._last_money['current_bet'] = act_money['current_bet']
            self._last_money['gain'] = act_money['gain']

        if need_betting:
            bet_btns, chips = self.detect_betting_zone(
                crops['betting'],
                offset=(boxes['betting'][0], boxes['betting'][1]),
            )
            for k in ('bet_spot', 'undo', 'clear'):
                merged_buttons.pop(k, None)
            merged_buttons.update(bet_btns)
            if chips or not self._last_chips:
                self._last_chips = chips

        self._last_buttons = merged_buttons
        self._last_phase = self._infer_phase(
            self._last_buttons,
            self._last_results['dealer'],
            self._last_results['player_hands'],
        )
        if need_balance or need_actions or need_betting:
            self._last_ui_refresh_ts = now

        return {
            'changed': True,
            'dealer': list(self._last_results['dealer']),
            'player': list(self._last_results['player']),
            'player_hands': [list(h) for h in self._last_results['player_hands']],
            'active_hand_idx': self._last_active_hand,
            'conf': self._last_conf,
            'buttons': dict(self._last_buttons),
            'chips': dict(self._last_chips),
            'money': {k: dict(v) for k, v in self._last_money.items()},
            'phase': self._last_phase,
            'zone_boxes': boxes,
        }


# ==============================================================================
# 5. Parsing & Détecteur Poker (Cartes, Enseignes, Adversaires, Pot, Tapis)
# ==============================================================================

POKER_DEFAULT_FRACS = {
    'player': (0.24, 0.62, 0.70, 0.98),
    'board': (0.24, 0.32, 0.80, 0.60),
    'opponents': (0.24, 0.02, 0.96, 0.45),
    'pot': (0.44, 0.30, 0.72, 0.44),
    'actions': (0.06, 0.12, 0.29, 0.65),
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
    elif key == 'actions':
        fracs = POKER_DEFAULT_FRACS['actions']
        x0, y0, x1, y1 = (w * fracs[0], h * fracs[1], w * fracs[2], h * fracs[3])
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


def _has_green_coin_left(
    hsv_arr: np.ndarray,
    box,
    scale_x: float = 1.0,
    scale_y: float | None = None,
) -> bool:
    """Détecte la pastille verte à gauche d'une mise posée sur le tapis."""
    if hsv_arr is None or not box or len(box) < 4:
        return False
    sx = max(0.1, float(scale_x))
    sy = sx if scale_y is None else max(0.1, float(scale_y))
    h, w = hsv_arr.shape[:2]
    xs = [float(pt[0]) / sx for pt in box]
    ys = [float(pt[1]) / sy for pt in box]
    x0, y0, y1 = int(round(min(xs))), int(round(min(ys))), int(round(max(ys)))
    bh = max(1, y1 - y0)
    lx0 = max(0, x0 - int(2.2 * bh) - 6)
    lx1 = max(0, min(w, x0))
    ly0 = max(0, y0 - 4)
    ly1 = min(h, y1 + 4)
    if lx1 - lx0 < 4 or ly1 - ly0 < 4:
        return False
    patch = hsv_arr[ly0:ly1, lx0:lx1]
    green_mask = (
        (patch[:, :, 0] >= 42)
        & (patch[:, :, 0] <= 92)
        & (patch[:, :, 1] >= 80)
        & (patch[:, :, 2] >= 90)
    )
    return float(np.mean(green_mask)) >= 0.06


def parse_opponent_stacks(
    ocr_items,
    conf_threshold: float = 0.45,
    hsv_arr: np.ndarray | None = None,
    scale: float = 1.0,
    scale_y: float | None = None,
) -> list[int]:
    """Extrait la liste des tapis adverses détectés par OCR (en ignorant les mises vertes sur le tapis)."""
    if not ocr_items:
        return []
    stacks: list[int] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        box, txt, score = item[0], str(item[1]).strip(), item[2]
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
            if hsv_arr is not None and _has_green_coin_left(hsv_arr, box, scale_x=scale, scale_y=scale_y):
                continue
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
        norm_ns = re.sub(r'[^a-z0-9]', '', b['norm'])
        if 'autourde' in norm_ns or 'tourde' in norm_ns:
            continue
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


def _is_poker_button_enabled(
    rgb_arr: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kind: str,
) -> bool:
    """Vérifie si un bouton Poker Altemarket est actif ou grisé via la luminosité locale."""
    h, w = rgb_arr.shape[:2]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    pad_x = max(16.0, 0.55 * bw)
    pad_y = max(8.0, 0.70 * bh)
    px0 = max(0, int(cx - pad_x))
    px1 = min(w, int(cx + pad_x))
    py0 = max(0, int(cy - pad_y))
    py1 = min(h, int(cy + pad_y))
    if px1 <= px0 or py1 <= py0:
        return False
    patch = rgb_arr[py0:py1, px0:px1]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    p95 = float(np.percentile(gray, 95))
    max_val = int(gray.max())
    if kind == 'fold':
        return bool(max_val >= 140 and p95 >= 115.0)
    return bool(max_val >= 180 and p95 >= 150.0)


def _parse_signed_int(text: str) -> int | None:
    """Parse un entier signé (ex: '-25', '+50', '1 200') depuis le panneau de profit."""
    if not text:
        return None
    raw = str(text).strip()
    m = re.search(r'([+\-\u2212]?)\s*(\d[\d\s.,]*)', raw)
    if not m:
        return None
    sign = -1 if m.group(1) in ('-', '\u2212') else 1
    digits = re.sub(r'\D', '', m.group(2))
    if not digits:
        return None
    return sign * int(digits)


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
        self._pending_pot_spike: tuple[int, int] | None = None
        self._last_conf: float = 0.0
        self._last_buttons: dict[str, dict] = {}
        self._last_is_my_turn: bool = False
        self._last_game_over: bool = False
        self._last_status_text: str = ''
        self._last_money: dict = {
            'pot': None,
            'to_call': None,
            'player_stack': None,
            'opponent_stacks': [],
            'blinds': None,
            'session_profit': None,
            'raise_amount': None,
        }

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
        self._pending_pot_spike = None
        self._last_conf = 0.0
        self._last_buttons = {}
        self._last_is_my_turn = False
        self._last_game_over = False
        self._last_status_text = ''
        self._last_money = {
            'pot': None,
            'to_call': None,
            'player_stack': None,
            'opponent_stacks': [],
            'blinds': None,
            'session_profit': None,
            'raise_amount': None,
        }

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
            self._pending_pot_spike = None
        else:
            self._hand_board_len = max(self._hand_board_len, len(board_cards))

        visible_stacks = (player_stack or 0) + sum(opp_stacks)
        if raw_pot is not None and visible_stacks >= 100 and raw_pot > max(5000, 6 * visible_stacks):
            return None if is_new_hand else self._last_pot

        if is_new_hand:
            return raw_pot

        if raw_pot is None:
            return self._last_pot

        if self._last_pot is not None and visible_stacks >= 100:
            max_credible = self._last_pot + max(visible_stacks, 500)
            if raw_pot > max_credible:
                if self._pending_pot_spike is not None and self._pending_pot_spike[0] == raw_pot:
                    count = self._pending_pot_spike[1] + 1
                else:
                    count = 1
                self._pending_pot_spike = (raw_pot, count)
                if count >= 2:
                    self._pending_pot_spike = None
                    self._pending_pot_drop = None
                    return raw_pot
                return self._last_pot
        self._pending_pot_spike = None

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

    def detect_action_panel_full(self, pil_img: Image.Image, offset: tuple[int, int] = (0, 0)) -> dict:
        """Localise tous les boutons, préréglages de mise, statut de tour, blindes et profit."""
        empty = {
            'buttons': {},
            'is_my_turn': False,
            'is_game_over': False,
            'can_check': None,
            'to_call': None,
            'status_text': '',
            'status_pot': None,
            'blinds': None,
            'session_profit': None,
            'raise_amount': None,
        }
        if pil_img.width < 10 or pil_img.height < 10:
            return empty

        arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
        h, w = arr.shape[:2]
        ox, oy = int(offset[0]), int(offset[1])
        scale = 2.5 if w < 320 else (2.0 if w < 500 else (1.2 if w < 750 else 1.0))
        items = BlackjackVisionDetector._run_scaled_ocr(arr, scale, self.ocr_conf_threshold)
        if not items:
            return empty

        def _find_below_amount(b: dict) -> int | None:
            amt = parse_chip_amount(b['raw'])
            if amt is not None:
                return amt
            for nb in items:
                if nb is b:
                    continue
                if abs(nb['cx'] - b['cx']) <= max(25.0, 0.9 * b['bw']) and 0.0 < (nb['cy'] - b['cy']) <= max(26.0, 2.2 * b['bh']):
                    amt_nb = parse_chip_amount(nb['raw'])
                    if amt_nb is not None:
                        return amt_nb
            return None

        status_item = None
        status_is_my_turn = False
        status_folded_or_waiting = False
        status_game_over = False
        status_pot = None
        status_can_check = False
        blinds_label = None
        profit_label = None

        for it in items:
            norm = it['norm']
            raw = it['raw']
            if (
                'avous' in norm
                or 'autourde' in norm
                or 'tourde' in norm
                or 'vousetescouche' in norm
                or 'attendez' in norm
                or 'coucheattendez' in norm
                or 'partietermine' in norm
                or 'termine' in norm
            ):
                status_item = it
                if 'partietermine' in norm or (
                    'termine' in norm and 'main' not in norm and 'manche' not in norm and 'tour' not in norm
                ):
                    status_game_over = True
                    status_folded_or_waiting = True
                elif (
                    'autourde' in norm
                    or 'tourde' in norm
                    or 'vousetescouche' in norm
                    or 'attendez' in norm
                    or 'coucheattendez' in norm
                    or 'termine' in norm
                ):
                    status_folded_or_waiting = True
                elif 'avous' in norm:
                    status_is_my_turn = True
                if 'parolepossible' in norm:
                    status_can_check = True
                m_pot = re.search(r'pot\s*[:.]?\s*(\d+)', raw, re.IGNORECASE)
                if m_pot:
                    status_pot = int(m_pot.group(1))
            elif any(k in norm for k in ('blind', 'bind', 'biod')) and blinds_label is None:
                blinds_label = it
            elif any(k in norm for k in ('profit', 'proft')) and profit_label is None:
                profit_label = it

        status_y = status_item['y0'] if status_item is not None else (h * 0.55)
        buttons: dict[str, dict] = {}
        preset_y1s: list[float] = []

        for it in items:
            norm = it['norm']
            raw = it['raw']
            if it is status_item or 'quitter' in norm or 'autourde' in norm or 'tourde' in norm:
                continue

            kind = None
            amt = None
            if it['y0'] < status_y:
                if any(k in norm for k in ('coucher', 'couch', 'fold')) and len(norm) <= 14 and 'vous' not in norm:
                    kind = 'fold'
                elif any(k in norm for k in ('parole', 'parol', 'check', 'chek')) and len(norm) <= 10:
                    kind = 'check'
                elif any(k in norm for k in ('suivre', 'suivr', 'call')) and len(norm) <= 18:
                    kind = 'call'
                    amt = _find_below_amount(it)
                elif any(k in norm for k in ('tapis', 'allin', 'all-in')) and len(norm) <= 18 and it['y0'] < h * 0.45:
                    kind = 'all_in_call'
                    amt = _find_below_amount(it)
                elif any(k in norm for k in ('relancer', 'relanc', 'miser', 'raise', 'bet')) and 'main' not in norm and len(norm) <= 18:
                    kind = 'raise'
                    amt = _find_below_amount(it)
                elif norm in ('min', 'miin', 'mln'):
                    kind = 'size_min'
                    preset_y1s.append(it['y1'])
                elif '12pot' in norm or '1/2' in raw:
                    kind = 'size_half'
                    preset_y1s.append(it['y1'])
                elif norm == 'pot' and it['cy'] < h * 0.50:
                    kind = 'size_pot'
                    preset_y1s.append(it['y1'])
                elif norm == 'max':
                    kind = 'size_max'
                    preset_y1s.append(it['y1'])

            if kind is None and any(k in norm for k in ('rejouer', 'nouvellepartie')):
                kind = 'replay'

            if kind is None:
                continue

            enabled = _is_poker_button_enabled(arr, it['x0'], it['y0'], it['x1'], it['y1'], kind)
            bbox = (ox + int(round(it['x0'])), oy + int(round(it['y0'])),
                    ox + int(round(it['x1'])), oy + int(round(it['y1'])))
            cand = {
                'label': raw,
                'bbox': bbox,
                'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                'enabled': enabled,
                'conf': it['conf'],
                'amount': amt,
            }
            if kind not in buttons or cand['conf'] > buttons[kind]['conf']:
                buttons[kind] = cand

        # Champ montant de relance à droite du slider
        raise_input = None
        min_input_y = max(preset_y1s) if preset_y1s else (h * 0.22)
        for it in items:
            if min_input_y - 2.0 <= it['y0'] < status_y and it['cx'] >= w * 0.50:
                val = parse_chip_amount(it['raw'])
                if val is not None:
                    raise_input = val
                    break
        if raise_input is None and 'raise' in buttons:
            raise_input = buttons['raise'].get('amount')

        # Blindes (ex: '15/30')
        blinds = None
        if blinds_label is not None:
            for it in items:
                if it is blinds_label:
                    continue
                if (
                    abs(it['cx'] - blinds_label['cx']) <= max(40.0, 1.5 * blinds_label['bw'])
                    and 0.0 < (it['cy'] - blinds_label['cy']) <= max(35.0, 3.0 * blinds_label['bh'])
                ):
                    m_bl = re.search(r'(\d+)\s*/\s*(\d+)', it['raw'])
                    if m_bl:
                        blinds = f"{m_bl.group(1)}/{m_bl.group(2)}"
                        break

        # Profit de la session (ex: -25)
        session_profit = None
        if profit_label is not None:
            for it in items:
                if it is profit_label:
                    continue
                if (
                    it['x1'] >= profit_label['x0'] - 15.0
                    and it['x0'] <= profit_label['x1'] + 35.0
                    and 0.0 < (it['cy'] - profit_label['cy']) <= max(35.0, 3.0 * profit_label['bh'])
                ):
                    val = _parse_signed_int(it['raw'])
                    if val is not None:
                        session_profit = val
                        break

        if status_folded_or_waiting:
            is_my_turn = False
        else:
            is_my_turn = bool(
                status_is_my_turn
                or any(buttons.get(k, {}).get('enabled') for k in ('check', 'call', 'all_in_call', 'raise'))
            )

        if 'call' in buttons:
            can_check, to_call = False, buttons['call'].get('amount')
        elif 'all_in_call' in buttons:
            can_check, to_call = False, buttons['all_in_call'].get('amount')
        elif 'check' in buttons or status_can_check:
            can_check, to_call = True, 0
        else:
            can_check, to_call = None, None

        return {
            'buttons': buttons,
            'is_my_turn': is_my_turn,
            'is_game_over': status_game_over,
            'can_check': can_check,
            'to_call': to_call,
            'status_text': status_item['raw'] if status_item else '',
            'status_pot': status_pot,
            'blinds': blinds,
            'session_profit': session_profit,
            'raise_amount': raise_input,
        }

    def detect_replay_modal(self, full_img: Image.Image, boxes: dict) -> dict | None:
        """Détecte le bouton vert 'Rejouer' dans la modale centrale de fin de partie."""
        w, h = full_img.size
        if w < 100 or h < 100:
            return None
        mx0, my0, mx1, my1 = (int(w * 0.40), int(h * 0.34), int(w * 0.78), int(h * 0.74))
        board_box = boxes.get('board') if boxes else None
        if board_box is not None:
            bx0, by0, bx1, by1 = board_box
            bw = max(1.0, float(bx1 - bx0))
            bh = max(1.0, float(by1 - by0))
            cx0 = max(0, int(bx0 - 0.12 * bw))
            cy0 = max(0, int(by0 - 0.25 * bh))
            cx1 = min(w, int(bx1 + 0.12 * bw))
            cy1 = min(h, int(by1 + 1.25 * bh))
            if (cx1 - cx0) >= 120 and (cy1 - cy0) >= 100:
                mx0, my0, mx1, my1 = cx0, cy0, cx1, cy1

        actions_box = boxes.get('actions') if boxes else None
        if actions_box is not None and actions_box[2] < int(w * 0.45):
            mx0 = max(mx0, int(actions_box[2]) + 5)

        if mx1 - mx0 < 60 or my1 - my0 < 60:
            return None

        arr = np.asarray(full_img.crop((mx0, my0, mx1, my1)).convert('RGB'), dtype=np.uint8)
        mw = arr.shape[1]
        scale = 2.0 if mw < 550 else (1.2 if mw < 800 else 1.0)
        items = BlackjackVisionDetector._run_scaled_ocr(arr, scale, self.ocr_conf_threshold)
        best = None
        for it in items:
            norm = it['norm']
            if 'retour' in norm or 'quitter' in norm:
                continue
            if any(k in norm for k in ('rejouer', 'rejou', 'nouvellepartie')):
                enabled = _is_poker_button_enabled(arr, it['x0'], it['y0'], it['x1'], it['y1'], 'raise')
                bbox = (mx0 + int(round(it['x0'])), my0 + int(round(it['y0'])),
                        mx0 + int(round(it['x1'])), my0 + int(round(it['y1'])))
                cand = {
                    'label': it['raw'],
                    'bbox': bbox,
                    'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                    'enabled': enabled,
                    'conf': it['conf'],
                    'amount': None,
                }
                if best is None or cand['conf'] > best['conf']:
                    best = cand
        return best

    def detect_action_state(self, pil_img: Image.Image) -> tuple[bool | None, int | None]:
        panel = self.detect_action_panel_full(pil_img)
        if panel['can_check'] is not None:
            return panel['can_check'], panel['to_call']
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

        if w > 400:
            # Découpe gauche/droite pour préserver la lisibilité des petits tapis sans downscale RapidOCR
            mid = w // 2
            stacks: list[int] = []
            for sub_arr in (arr[:, :mid], arr[:, mid:]):
                sh, sw = sub_arr.shape[:2]
                if sw < 10 or sh < 10:
                    continue
                scale = min(2.0, 620.0 / max(sh, sw))
                hsv_sub = cv2.cvtColor(sub_arr, cv2.COLOR_RGB2HSV)
                ocr_res = []
                used_scale = 1.0
                if scale > 1.05:
                    up = cv2.resize(
                        sub_arr,
                        (max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    ocr_res, _ = get_shared_ocr()(up)
                    used_scale = scale
                else:
                    ocr_res, _ = get_shared_ocr()(sub_arr)
                stacks.extend(
                    parse_opponent_stacks(
                        ocr_res or [],
                        conf_threshold=self.ocr_conf_threshold,
                        hsv_arr=hsv_sub,
                        scale=used_scale,
                    )
                )
            return stacks

        hsv_arr = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        work_arr = preprocess_ui_crop(arr)
        ocr_res, _ = get_shared_ocr()(work_arr)
        return parse_opponent_stacks(
            ocr_res or [],
            conf_threshold=self.ocr_conf_threshold,
            hsv_arr=hsv_arr,
            scale=work_arr.shape[1] / float(w),
            scale_y=work_arr.shape[0] / float(h),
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
        ui_periodic = bool(
            (now - self._last_ui_refresh_ts) >= (0.50 if self._last_cards['player'] else 0.70)
        )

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
                'buttons': dict(self._last_buttons),
                'is_my_turn': self._last_is_my_turn,
                'game_over': bool(self._last_game_over or ('replay' in self._last_buttons)),
                'status_text': self._last_status_text,
                'money': dict(self._last_money),
                'zone_boxes': boxes,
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

        status_pot = None
        if force or changed['actions'] or ui_periodic or not self._last_buttons:
            panel = self.detect_action_panel_full(
                crops['actions'],
                offset=(boxes['actions'][0], boxes['actions'][1]),
            )
            prev_replay = self._last_buttons.get('replay')
            self._last_buttons = panel['buttons']
            if prev_replay is not None and 'replay' not in self._last_buttons:
                self._last_buttons['replay'] = prev_replay
            self._last_is_my_turn = panel['is_my_turn']
            self._last_game_over = bool(panel.get('is_game_over', False))
            self._last_status_text = panel['status_text']
            self._last_can_check = panel['can_check']
            self._last_to_call = panel['to_call']
            status_pot = panel['status_pot']
            self._last_money['to_call'] = panel['to_call']
            self._last_money['blinds'] = panel['blinds']
            self._last_money['session_profit'] = panel['session_profit']
            self._last_money['raise_amount'] = panel['raise_amount']

        if self._last_game_over or (not self._last_is_my_turn and self._last_opponents == 0):
            if force or changed['actions'] or changed['board'] or changed['opponents'] or ui_periodic:
                replay_btn = self.detect_replay_modal(full_img, boxes)
                if replay_btn is not None:
                    self._last_buttons['replay'] = replay_btn
                else:
                    self._last_buttons.pop('replay', None)
        else:
            self._last_buttons.pop('replay', None)

        # Tapis joueur (zone dédiée si calibrée, sinon bas de la zone joueur hors cartes blanches)
        if zones.get('player_stack') is not None:
            if force or changed['player_stack'] or changed['actions'] or ui_periodic:
                self._last_player_stack = self.detect_player_stack_from_crop(crops['player_stack'])
        elif force or changed['player']:
            self._last_player_stack = self.detect_player_stack_from_crop(crops['player'], mask_white_cards=True)

        # Tapis adverses (zone dédiée si calibrée, sinon zone adversaires en masquant pot et board)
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
            if (raw_pot is None or raw_pot < 10) and status_pot is not None and status_pot >= 10:
                raw_pot = status_pot
            self._last_pot = self._sanitize_pot(
                raw_pot,
                self._last_cards['player'],
                self._last_cards['board'],
                self._last_player_stack,
                self._last_opponent_stacks,
            )

        self._last_money['pot'] = self._last_pot
        self._last_money['player_stack'] = self._last_player_stack
        self._last_money['opponent_stacks'] = list(self._last_opponent_stacks)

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
            'buttons': dict(self._last_buttons),
            'is_my_turn': self._last_is_my_turn,
            'game_over': bool(self._last_game_over or ('replay' in self._last_buttons)),
            'status_text': self._last_status_text,
            'money': dict(self._last_money),
            'zone_boxes': boxes,
        }


# ==============================================================================
# 6. Détecteur Draw Poker (5 cartes de gauche à droite)
# ==============================================================================

DRAW_POKER_DEFAULT_FRACS = {
    'hand': (0.32, 0.48, 0.88, 0.90),
    'actions': (0.06, 0.28, 0.28, 0.75),
}


def _is_draw_poker_card_held(
    hsv_img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> bool:
    """Détecte la pilule verte HOLD au-dessus d'une carte et/ou sa bordure verte lumineuse."""
    h, w = hsv_img.shape[:2]
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)

    def _green_frac(patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        mask = (
            (patch[:, :, 0] >= 40)
            & (patch[:, :, 0] <= 88)
            & (patch[:, :, 1] >= 85)
            & (patch[:, :, 2] >= 100)
        )
        return float(np.mean(mask))

    # 1. Pilule verte HOLD directement au-dessus du bord supérieur
    ax0 = max(0, x0 + int(bw * 0.15))
    ax1 = min(w, x1 - int(bw * 0.15))
    ay0 = max(0, y0 - max(10, int(bh * 0.24)))
    ay1 = max(0, y0 - 1)
    g_above = _green_frac(hsv_img[ay0:ay1, ax0:ax1]) if (ax1 > ax0 and ay1 > ay0) else 0.0

    # 2. Bordure verte périmétrique (haut, bas, gauche, droite)
    top_f = _green_frac(hsv_img[max(0, y0 - 4):min(h, y0 + 4), max(0, x0):min(w, x1)])
    bot_f = _green_frac(hsv_img[max(0, y1 - 4):min(h, y1 + 4), max(0, x0):min(w, x1)])
    left_f = _green_frac(hsv_img[max(0, y0):min(h, y1), max(0, x0 - 4):min(w, x0 + 4)])
    right_f = _green_frac(hsv_img[max(0, y0):min(h, y1), max(0, x1 - 4):min(w, x1 + 4)])
    g_border = max(top_f, 0.5 * (top_f + bot_f), 0.25 * (top_f + bot_f + left_f + right_f))
    return bool(g_above >= 0.10 or g_border >= 0.12)


def _parse_dp_signed_int(text: str) -> int | None:
    """Extrait un entier signé (ex. 0, -5, +25, 1 200) depuis un texte OCR Draw Poker."""
    if not text:
        return None
    s = str(text).strip()
    if not any(ch.isdigit() for ch in s):
        return None
    m = re.search(r'([+-]?\s*\d[\d\s\u00a0]*)', s)
    if not m:
        return None
    cleaned = re.sub(r'[\s\u00a0]+', '', m.group(1))
    try:
        return int(cleaned)
    except ValueError:
        return None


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
        cards, _, avg_conf = self.detect_cards_with_boxes(pil_img, offset=(0, 0))
        return cards, avg_conf

    def detect_cards_with_boxes(
        self,
        pil_img: Image.Image,
        offset: tuple[int, int] = (0, 0),
    ) -> tuple[list[tuple[str, str]], list[dict], float]:
        """Détecte jusqu'à MAX_CARDS cartes avec boîtes écran, centres cliquables et état HOLD."""
        if pil_img.width < 10 or pil_img.height < 10:
            return [], [], 0.0

        rgb_src = pil_img.convert('RGB')
        raw_blocks = find_white_card_blocks(rgb_src)
        blocks = _filter_face_up_card_blocks(rgb_src, raw_blocks)
        if not blocks:
            return [], [], 0.0

        src_arr = np.asarray(rgb_src, dtype=np.uint8)
        hsv_src = cv2.cvtColor(src_arr, cv2.COLOR_RGB2HSV)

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
            return [], [], 0.0

        ref_bh = max(14.0, float(np.median([d['bh'] for d in detections])))
        for det in detections:
            det['suit'] = self.suit_matcher.detect_suit(
                raw_arr, det['tx0'], det['y0'], det['tx1'], det['y1'], ref_bh=ref_bh
            )

        kept = _deduplicate_draw_poker_detections(detections, raw_arr.shape[0], scaled_slots)
        ox, oy = int(offset[0]), int(offset[1])
        cards: list[tuple[str, str]] = []
        card_boxes: list[dict] = []
        for idx, det in enumerate(kept[:self.MAX_CARDS]):
            cards.append((det['rank'], det['suit']))
            slot_idx = det.get('_slot')
            if slot_idx is None and scaled_slots:
                slot_idx = min(
                    range(len(scaled_slots)),
                    key=lambda k: abs(0.5 * (scaled_slots[k][0] + scaled_slots[k][2]) - det['cx']),
                )
            if slot_idx is not None and 0 <= slot_idx < len(slots):
                lx0, ly0, lx1, ly1 = slots[slot_idx]
                cx0 = max(0, bx0 + int(round(lx0)))
                cy0 = max(0, by0 + int(round(ly0)))
                cx1 = min(rgb_src.width, bx0 + int(round(lx1)))
                cy1 = min(rgb_src.height, by0 + int(round(ly1)))
            else:
                est_w = max(40.0, 2.8 * ref_bh) / scale
                est_h = max(60.0, 4.2 * ref_bh) / scale
                dx = det['tx0'] / scale
                dy = det['y0'] / scale
                cx0 = max(0, bx0 + int(round(dx - 4)))
                cy0 = max(0, by0 + int(round(dy - 4)))
                cx1 = min(rgb_src.width, int(round(cx0 + est_w)))
                cy1 = min(rgb_src.height, int(round(cy0 + est_h)))

            held = _is_draw_poker_card_held(hsv_src, cx0, cy0, cx1, cy1)
            bbox = (ox + cx0, oy + cy0, ox + cx1, oy + cy1)
            center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
            card_boxes.append({
                'index': idx,
                'rank': det['rank'],
                'suit': det['suit'],
                'bbox': bbox,
                'center': center,
                'held': held,
            })

        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return cards, card_boxes, avg_conf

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
    """Détecteur local Draw Poker : 5 cartes (+ HOLD), bouton Deal/Draw et Profit de session."""

    ZONE_KEY = 'hand'
    DEFAULT_FRAC = DRAW_POKER_DEFAULT_FRACS['hand']
    MAX_CARDS = 5

    def __init__(
        self,
        ocr_conf_threshold: float = 0.45,
        suit_match_threshold: float = 0.38,
        templates_dir: str = DEFAULT_TEMPLATES_DIR,
    ):
        super().__init__(
            ocr_conf_threshold=ocr_conf_threshold,
            suit_match_threshold=suit_match_threshold,
            templates_dir=templates_dir,
        )
        self._last_card_boxes: list[dict] = []
        self._last_buttons: dict[str, dict] = {}
        self._last_money: dict[str, int | None] = {'session_profit': None, 'gain': None}
        self._last_meta: dict[str, str] = {'hand_label': ''}
        self._last_phase: str = 'unknown'
        self._last_ui_refresh_ts: float = 0.0

    def reset_cache(self):
        super().reset_cache()
        self._last_card_boxes = []
        self._last_buttons = {}
        self._last_money = {'session_profit': None, 'gain': None}
        self._last_meta = {'hand_label': ''}
        self._last_phase = 'unknown'
        self._last_ui_refresh_ts = 0.0

    @staticmethod
    def _infer_phase(buttons: dict, cards: list) -> str:
        """Détermine la phase Draw Poker en priorité depuis le bouton d'action."""
        draw_btn = buttons.get('draw')
        deal_btn = buttons.get('deal')
        if draw_btn and draw_btn.get('enabled'):
            return 'draw'
        if deal_btn and deal_btn.get('enabled'):
            return 'deal'
        if draw_btn is not None:
            return 'draw'
        if deal_btn is not None:
            return 'deal'
        if len(cards) == 5:
            return 'draw'
        return 'unknown'

    @staticmethod
    def _find_below_anchor(anchor: dict | None, items: list[dict]) -> dict | None:
        """Trouve l'élément OCR le plus proche directement sous un libellé."""
        if anchor is None:
            return None
        ax0, ax1, ay1, ah = anchor['x0'], anchor['x1'], anchor['y1'], anchor['bh']
        best = None
        best_dy = float('inf')
        for it in items:
            if it is anchor:
                continue
            dy = it['y0'] - ay1
            if -2.0 <= dy <= max(48.0, 4.2 * ah) and it['x1'] >= (ax0 - 20.0) and it['x0'] <= (ax1 + 35.0):
                if dy < best_dy:
                    best_dy = dy
                    best = it
        return best

    def detect_action_panel(
        self,
        pil_img: Image.Image,
        offset: tuple[int, int] = (0, 0),
    ) -> tuple[dict, dict, dict]:
        """Localise le bouton Deal/Draw, Profit de la session, Gain et Main (ignore la mise)."""
        empty_money = {'session_profit': None, 'gain': None}
        empty_meta = {'hand_label': ''}
        if pil_img.width < 10 or pil_img.height < 10:
            return {}, empty_money, empty_meta

        arr = np.asarray(pil_img.convert('RGB'), dtype=np.uint8)
        h, w = arr.shape[:2]
        scale = 2.0 if (w < 480 or h < 420) else 1.0
        if scale > 1.0:
            work = cv2.resize(
                arr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            work = arr

        ocr_res, _ = get_shared_ocr()(work)
        items: list[dict] = []
        min_conf = min(0.35, self.ocr_conf_threshold)
        for item in (ocr_res or []):
            if not item or len(item) < 3:
                continue
            box, raw_txt, score = item[0], str(item[1]).strip(), item[2]
            try:
                conf = float(score)
            except (TypeError, ValueError):
                continue
            if conf < min_conf or not raw_txt:
                continue
            xs = [pt[0] / scale for pt in box]
            ys = [pt[1] / scale for pt in box]
            x0, x1 = float(min(xs)), float(max(xs))
            y0, y1 = float(min(ys)), float(max(ys))
            norm = _normalize_bj_ui_token(raw_txt)
            items.append({
                'raw': raw_txt,
                'norm': norm,
                'conf': conf,
                'x0': x0,
                'y0': y0,
                'x1': x1,
                'y1': y1,
                'bh': max(1.0, y1 - y0),
            })

        ox, oy = int(offset[0]), int(offset[1])
        buttons: dict[str, dict] = {}
        profit_anchor = None
        gain_anchor = None
        main_anchor = None

        ignored_tokens = {'manuel', 'auto', 'mise', 'altecoin', 'altecoins', '2x', '12', 'max'}
        for it in items:
            norm = it['norm']
            if not norm:
                continue
            # Ignorer explicitement la section de mise et le sélecteur Manuel/Auto du site
            if norm in ignored_tokens or 'mise' in norm or 'altecoin' in norm:
                continue

            btn_key = None
            if 'distribuer' in norm or ('deal' in norm and 'tirer' not in norm and 'draw' not in norm):
                btn_key = 'deal'
            elif 'tirer' in norm or ('draw' in norm and 'distribuer' not in norm and 'deal' not in norm):
                btn_key = 'draw'

            if btn_key is not None:
                enabled = _is_button_enabled(arr, it['x0'], it['y0'], it['x1'], it['y1'])
                bbox = (
                    ox + int(round(it['x0'])),
                    oy + int(round(it['y0'])),
                    ox + int(round(it['x1'])),
                    oy + int(round(it['y1'])),
                )
                prev = buttons.get(btn_key)
                if prev is None or it['conf'] > prev['conf']:
                    buttons[btn_key] = {
                        'label': it['raw'],
                        'bbox': bbox,
                        'center': ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2),
                        'enabled': enabled,
                        'conf': it['conf'],
                    }
                continue

            if 'profit' in norm:
                if profit_anchor is None or it['conf'] > profit_anchor['conf']:
                    profit_anchor = it
            elif norm == 'gain' or norm.startswith('gain'):
                if gain_anchor is None or it['conf'] > gain_anchor['conf']:
                    gain_anchor = it
            elif norm == 'main':
                if main_anchor is None or it['conf'] > main_anchor['conf']:
                    main_anchor = it

        # Extraire Profit de la session (entier signé)
        session_profit: int | None = None
        profit_item = self._find_below_anchor(profit_anchor, items)
        if profit_item is not None:
            session_profit = _parse_dp_signed_int(profit_item['raw'])
        if session_profit is None and profit_anchor is not None:
            # Secours sous-crop 3x sous l'ancre Profit de la session
            px0 = max(0, int(profit_anchor['x0']) - 8)
            px1 = min(w, int(max(profit_anchor['x1'] + 35, profit_anchor['x0'] + 110)))
            py0 = max(0, int(profit_anchor['y1']))
            py1 = min(h, int(profit_anchor['y1'] + max(28.0, 2.8 * profit_anchor['bh'])))
            if px1 - px0 >= 12 and py1 - py0 >= 10:
                sub = arr[py0:py1, px0:px1]
                sub_up = cv2.resize(sub, (sub.shape[1] * 3, sub.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
                sub_res, _ = get_shared_ocr()(sub_up)
                for s_item in (sub_res or []):
                    if not s_item or len(s_item) < 3:
                        continue
                    val = _parse_dp_signed_int(str(s_item[1]))
                    if val is not None:
                        session_profit = val
                        break

        # Extraire Gain (entier signé)
        gain_val: int | None = None
        gain_item = self._find_below_anchor(gain_anchor, items)
        if gain_item is not None:
            gain_val = _parse_dp_signed_int(gain_item['raw'])

        # Extraire libellé Main
        hand_label = ""
        main_item = self._find_below_anchor(main_anchor, items)
        if main_item is not None and main_item['raw'].strip() not in ('-', '—', '--'):
            hand_label = main_item['raw'].strip()

        return buttons, {'session_profit': session_profit, 'gain': gain_val}, {'hand_label': hand_label}

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        hand_box = resolve_zone_box(full_img, zones.get('hand') if zones else None, DRAW_POKER_DEFAULT_FRACS['hand'])
        actions_box = resolve_zone_box(
            full_img, zones.get('actions') if zones else None, DRAW_POKER_DEFAULT_FRACS['actions']
        )

        hand_crop = full_img.crop(hand_box)
        actions_crop = full_img.crop(actions_box)

        hand_changed = self.has_changed(hand_crop, 'hand')
        actions_changed = _has_zone_changed(self._prev_thumbs, actions_crop, 'actions', sensitive=True)

        now = time.monotonic()
        periodic_ui = (now - self._last_ui_refresh_ts) >= 1.5

        if force or actions_changed or periodic_ui:
            buttons, money, meta = self.detect_action_panel(actions_crop, offset=(actions_box[0], actions_box[1]))
            self._last_buttons = buttons
            if money.get('session_profit') is not None or buttons:
                if money.get('session_profit') is not None:
                    self._last_money['session_profit'] = money['session_profit']
                self._last_money['gain'] = money.get('gain')
            self._last_meta = meta
            self._last_ui_refresh_ts = now

        need_cards_ocr = bool(
            force
            or hand_changed
            or self._recheck_next
            or (actions_changed and 'draw' in self._last_buttons)
        )
        self._recheck_next = hand_changed

        if need_cards_ocr:
            cards, card_boxes, conf = self.detect_cards_with_boxes(hand_crop, offset=(hand_box[0], hand_box[1]))
            self._last_cards = cards
            self._last_card_boxes = card_boxes
            if conf > 0:
                self._last_conf = conf
            elif not cards:
                self._last_conf = 0.0

        self._last_phase = self._infer_phase(self._last_buttons, self._last_cards)

        return {
            'changed': bool(force or hand_changed or actions_changed),
            'hand_changed': bool(hand_changed),
            'actions_changed': bool(actions_changed),
            'cards': list(self._last_cards),
            'ranks': [r for r, _ in self._last_cards],
            'card_boxes': list(self._last_card_boxes),
            'conf': self._last_conf,
            'buttons': dict(self._last_buttons),
            'money': dict(self._last_money),
            'meta': dict(self._last_meta),
            'phase': self._last_phase,
            'zone_boxes': {'hand': hand_box, 'actions': actions_box},
        }
