"""
vision.py — Capture d'écran rapide (mss), prétraitement OpenCV, template matching et détecteurs OCR.

Regroupe :
  • ScreenCapture          — Capture rapide thread-safe via mss (avec fallback PIL.ImageGrab)
  • Prétraitement OpenCV   — Détection HSV des cartes blanches, CLAHE, netteté unifiée
  • SuitTemplateMatcher    — Reconnaissance robuste des enseignes (♠ ♥ ♦ ♣) par corrélation
  • BlackjackVisionDetector
  • PokerVisionDetector    — Cartes, enseignes, adversaires, pot, boutons d'action et tapis
"""

import os
import re
import threading

import cv2
import numpy as np
from PIL import Image, ImageGrab

from blackjack_engine import RANK_VALUES as BJ_RANK_VALUES
from poker_engine import RANK_ORDER as POKER_RANK_ORDER

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

_OCR_LOCK = threading.Lock()
_SHARED_OCR = None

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
                _SHARED_OCR = RapidOCR()
    return _SHARED_OCR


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
    """Prétraitement OpenCV uniforme pour les zones texte (pot, boutons, tapis)."""
    img_u8 = np.clip(rgb_arr, 0, 255).astype(np.uint8)
    h, w = img_u8.shape[:2]
    if h < 160 or w < 240:
        img_u8 = cv2.resize(img_u8, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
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
    Identifie l'enseigne (♠ ♥ ♦ ♣) d'une carte via cv2.matchTemplate multi-échelles
    sur le canal de contraste minimal (min(R, G, B)) et filtrage par couleur d'encre.
    """

    SUIT_FILES = {
        '♦': 'carreau.png',
        '♠': 'pique.png',
        '♥': 'coeur.png',
        '♣': 'trefle.png',
    }

    def __init__(self, templates_dir: str = DEFAULT_TEMPLATES_DIR, threshold: float = 0.45):
        self.threshold = float(threshold)
        self.templates: dict[str, np.ndarray] = {}
        self._load_templates(templates_dir)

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

            # Recadrage serré sur le symbole (suppression des marges blanches) + 1 px de marge
            ys, xs = np.where(gray < 225)
            if len(xs) >= 4 and len(ys) >= 4:
                y0, y1 = max(0, int(ys.min()) - 1), min(gray.shape[0], int(ys.max()) + 2)
                x0, x1 = max(0, int(xs.min()) - 1), min(gray.shape[1], int(xs.max()) + 2)
                gray = gray[y0:y1, x0:x1]

            norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            self.templates[suit] = norm

    def _classify_ink_candidates(
        self, patch: np.ndarray, ink_mask: np.ndarray
    ) -> tuple[tuple[str, ...], bool]:
        if int(np.sum(ink_mask)) < 4:
            return ('♠', '♥', '♦', '♣'), False
        ink_px = patch[ink_mask].astype(np.float32)
        r = ink_px[:, 0]
        g = ink_px[:, 1]
        b = ink_px[:, 2]
        red_diff = float(np.mean(r - np.maximum(g, b)))
        green_diff = float(np.mean(g - np.maximum(r, b)))
        blue_diff = float(np.mean(b - np.maximum(r, g)))

        if red_diff >= 30.0:
            return ('♥', '♦'), True
        if green_diff >= 35.0:
            return ('♣',), True
        if blue_diff >= 55.0:
            return ('♦',), True
        return ('♠', '♣'), (red_diff < 12.0)

    def _estimate_ink_height(self, ink_mask: np.ndarray, bh: float) -> int | None:
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8))
        if num_labels <= 1:
            return None
        ph, pw = ink_mask.shape
        center_x, center_y = pw * 0.5, ph * 0.45
        best_h = None
        best_dist = float('inf')
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area < 10 or ch < max(5, int(0.30 * bh)) or ch > int(1.80 * bh) or cw > int(1.80 * bh):
                continue
            cx, cy = centroids[idx]
            dist = (cx - center_x) ** 2 + (cy - center_y) ** 2
            if dist < best_dist:
                best_dist = dist
                best_h = ch
        return best_h

    def _match_candidates(
        self,
        patch_norm: np.ndarray,
        candidates: tuple[str, ...],
        target_heights: list[int],
    ) -> tuple[str, float]:
        best_suit = '?'
        best_score = -1.0
        ph, pw = patch_norm.shape

        for suit in candidates:
            tmpl = self.templates.get(suit)
            if tmpl is None:
                continue
            th, tw = tmpl.shape
            for target_h in target_heights:
                if target_h < 7 or target_h > ph:
                    continue
                target_w = max(5, int(round(tw * (target_h / th))))
                if target_w > pw:
                    continue
                interp = cv2.INTER_AREA if target_h < th else cv2.INTER_CUBIC
                resized = cv2.resize(tmpl, (target_w, target_h), interpolation=interp)
                res = cv2.matchTemplate(patch_norm, resized, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = float(max_val)
                    best_suit = suit
        return best_suit, best_score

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
        """Détecte l'enseigne située sous le rang via template matching multi-échelles."""
        if not self.templates:
            return '?'

        thr = self.threshold if threshold is None else float(threshold)
        bh = max(8.0, float(ref_bh) if ref_bh is not None else (y1 - y0))
        h_img, w_img = rgb_arr.shape[:2]
        cx = 0.5 * (x0 + x1)

        px0 = max(0, int(cx - 0.85 * bh))
        px1 = min(w_img, int(cx + 0.85 * bh))
        py0 = max(0, int(y0 + 0.72 * bh))
        py1 = min(h_img, int(y0 + 2.65 * bh))
        if px1 - px0 < 7 or py1 - py0 < 7:
            return '?'

        patch = np.clip(rgb_arr[py0:py1, px0:px1], 0, 255).astype(np.uint8)
        patch_min = np.min(patch, axis=2)
        bg_val = float(np.percentile(patch_min, 90))
        if bg_val < 130.0:
            return '?'

        ink_thr = min(210.0, bg_val - 28.0)
        ink_mask = patch_min < ink_thr
        if int(np.sum(ink_mask)) < 6:
            ink_mask = patch_min < min(225.0, bg_val - 15.0)
        if int(np.sum(ink_mask)) < 4:
            return '?'

        lo = float(np.min(patch_min))
        denom = max(1.0, bg_val - lo)
        patch_norm = np.clip((patch_min.astype(np.float32) - lo) * (255.0 / denom), 0, 255).astype(np.uint8)

        candidates, color_certain = self._classify_ink_candidates(patch, ink_mask)
        ink_h = self._estimate_ink_height(ink_mask, bh)

        raw_heights: list[int] = []
        if ink_h is not None:
            raw_heights.extend(int(round((ink_h + 2) * s)) for s in (0.88, 0.96, 1.04, 1.12))
        raw_heights.extend(int(round(bh * s)) for s in (0.55, 0.70, 0.85, 1.00, 1.18, 1.35))
        target_heights = sorted({th for th in raw_heights if 7 <= th <= patch_norm.shape[0]})
        if not target_heights:
            return '?'

        best_suit, best_score = self._match_candidates(patch_norm, candidates, target_heights)
        if best_score >= thr:
            return best_suit

        if not color_certain and len(candidates) < 4:
            best_suit, best_score = self._match_candidates(
                patch_norm, ('♠', '♥', '♦', '♣'), target_heights
            )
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
        self._last_results: dict[str, list[str]] = {'dealer': [], 'player': []}
        self._last_conf: float = 0.0
        self._recheck_next: dict[str, bool] = {'dealer': False, 'player': False}

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_results = {'dealer': [], 'player': []}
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

    def _run_ocr_pass(self, work_arr: np.ndarray) -> tuple[list[str], float]:
        ocr_res, _ = get_shared_ocr()(work_arr)
        if not ocr_res:
            return [], 0.0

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

        if work_img.height < 260 or work_img.width < 320:
            scale = min(3.0, max(260.0 / work_img.height, 320.0 / work_img.width))
            work_img = work_img.resize(
                (max(1, int(work_img.width * scale)), max(1, int(work_img.height * scale))),
                Image.LANCZOS,
            )

        work_arr = preprocess_card_crop(np.asarray(work_img, dtype=np.uint8))
        ranks, avg_conf = self._run_ocr_pass(work_arr)
        if len(ranks) < min_cards:
            gray_up = cv2.resize(
                cv2.cvtColor(np.asarray(work_img, dtype=np.uint8), cv2.COLOR_RGB2GRAY),
                (work_img.width * 2, work_img.height * 2),
                interpolation=cv2.INTER_CUBIC,
            )
            gray_rgb = cv2.cvtColor(gray_up, cv2.COLOR_GRAY2RGB)
            ranks2, conf2 = self._run_ocr_pass(gray_rgb)
            if len(ranks2) > len(ranks):
                return ranks2, conf2
        return ranks, avg_conf

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        crops = {
            key: crop_box(full_img, zones.get(key), self.DEFAULT_FRACS[key])
            for key in ('dealer', 'player')
        }
        changed = {key: self.has_changed(crops[key], key) for key in ('dealer', 'player')}
        min_cards = {'dealer': 1, 'player': 2}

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
                'conf': self._last_conf,
            }

        confs: list[float] = []
        for key in ('dealer', 'player'):
            if need_ocr[key]:
                ranks, conf = self.detect_ranks(crops[key], min_cards=min_cards[key])
                self._last_results[key] = ranks
                if conf > 0:
                    confs.append(conf)

        if confs:
            self._last_conf = sum(confs) / len(confs)

        return {
            'changed': True,
            'dealer': list(self._last_results['dealer']),
            'player': list(self._last_results['player']),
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

    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('parole', 'parol', 'check', 'chek')):
            return True, 0

    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('suivre', 'suivr', 'call', 'tapis', 'all-in', 'allin')):
            amt = parse_chip_amount(b['raw'])
            if amt is not None:
                return False, amt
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
                    return False, amt_nb
            return False, None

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


class PokerVisionDetector:
    """Détecteur local Poker : cartes (rangs + enseignes via templates), adversaires, pot, boutons et tapis."""

    def __init__(
        self,
        ocr_conf_threshold: float = 0.45,
        suit_match_threshold: float = 0.45,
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
        self._last_conf = 0.0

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

    def _extract_ocr_detections(self, ocr_res, raw_arr: np.ndarray) -> tuple[list[dict], list[float]]:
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
            if conf < self.ocr_conf_threshold:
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
        if rgb_img.height < 220 or rgb_img.width < 320:
            scale = min(3.0, max(220.0 / rgb_img.height, 320.0 / rgb_img.width))
            rgb_img = rgb_img.resize(
                (max(1, int(rgb_img.width * scale)), max(1, int(rgb_img.height * scale))),
                Image.LANCZOS,
            )

        raw_arr = np.asarray(rgb_img, dtype=np.uint8)
        work_arr = preprocess_card_crop(raw_arr)
        ocr_res, _ = get_shared_ocr()(work_arr)
        detections, confs = self._extract_ocr_detections(ocr_res, raw_arr)

        # Filet de sécurité plafonné (max 2 blocs de cartes valides sans détection)
        if len(local_blocks) >= 2:
            med_bw = float(np.median([b[2] - b[0] for b in local_blocks]))
            fallbacks = 0
            for lx0, ly0, lx1, ly1 in local_blocks:
                if fallbacks >= 2:
                    break
                bw = lx1 - lx0
                bh_blk = ly1 - ly0
                if bw > 1.6 * med_bw or bh_blk < 28:
                    continue
                sx0, sx1 = lx0 * scale - 4.0, lx1 * scale + 4.0
                if any(sx0 <= d['cx'] <= sx1 for d in detections):
                    continue
                cx_start = max(0, int(lx0 * scale) - 2)
                cy_start = max(0, int(ly0 * scale) - 2)
                cx_end = min(rgb_img.width, int((lx0 + bw * 0.65) * scale))
                cy_end = min(rgb_img.height, int((ly0 + bh_blk * 0.65) * scale))
                if cx_end - cx_start < 12 or cy_end - cy_start < 12:
                    continue
                fallbacks += 1
                corner = rgb_img.crop((cx_start, cy_start, cx_end, cy_end))
                c_scale = max(1.0, min(3.0, 160.0 / corner.height))
                corner_up = corner.resize(
                    (max(1, int(corner.width * c_scale)), max(1, int(corner.height * c_scale))),
                    Image.LANCZOS,
                )
                c_arr = np.asarray(corner_up, dtype=np.uint8)
                c_work = preprocess_card_crop(c_arr)
                c_res, _ = get_shared_ocr()(c_work)
                c_dets, c_confs = self._extract_ocr_detections(c_res, c_arr)
                for cd, cc in zip(c_dets, c_confs):
                    cd['tx0'] = cx_start + cd['tx0'] / c_scale
                    cd['tx1'] = cx_start + cd['tx1'] / c_scale
                    cd['y0'] = cy_start + cd['y0'] / c_scale
                    cd['y1'] = cy_start + cd['y1'] / c_scale
                    cd['cx'] = cx_start + cd['cx'] / c_scale
                    cd['cy'] = cy_start + cd['cy'] / c_scale
                    cd['bh'] = cd['bh'] / c_scale
                    detections.append(cd)
                    confs.append(cc)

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
        changed = {key: self.has_changed(crops[key], key) for key in POKER_DEFAULT_FRACS}

        if not force and not any(changed.values()):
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
        if force or changed['pot']:
            self._last_pot = self.detect_pot(crops['pot'])
        if force or changed['actions']:
            self._last_can_check, self._last_to_call = self.detect_action_state(crops['actions'])

        # Tapis joueur (zone dédiée si calibrée, sinon bas de la zone joueur hors cartes blanches)
        if zones.get('player_stack') is not None:
            if force or changed['player_stack']:
                self._last_player_stack = self.detect_player_stack_from_crop(crops['player_stack'])
        elif force or changed['player']:
            self._last_player_stack = self.detect_player_stack_from_crop(crops['player'], mask_white_cards=True)

        # Tapis adverses (zone dédiée si calibrée, sinon zone adversaires en masquant pot et board)
        if zones.get('opponent_stacks') is not None:
            if force or changed['opponent_stacks']:
                self._last_opponent_stacks = self.detect_opponent_stacks_from_crop(
                    crops['opponent_stacks'],
                    boxes['opponent_stacks'],
                    exclude_boxes=[boxes['pot'], boxes['board']],
                )
        elif force or changed['opponents']:
            self._last_opponent_stacks = self.detect_opponent_stacks_from_crop(
                crops['opponents'],
                boxes['opponents'],
                exclude_boxes=[boxes['pot'], boxes['board']],
            )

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
