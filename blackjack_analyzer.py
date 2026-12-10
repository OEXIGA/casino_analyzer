"""
blackjack_analyzer.py — Pop-up flottante Blackjack avec auto-analyse continue de l'écran.

Utilise :
  • blackjack_engine.py — Calcul d'espérance exacte (PD)
  • vision.py           — Capture mss + détection OpenCV / RapidOCR
  • overlay_base.py     — Fenêtre flottante, queue thread-safe, calibration et config.toml
"""

import os
import time

from blackjack_engine import recommend_action
from overlay_base import (
    OverlayApp,
    append_log,
    build_zone_specs,
    load_config,
    load_zones_from_file,
    save_zones_to_file,
)
from vision import BlackjackVisionDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_ZONE_SPECS = {
    'dealer': ('Croupier', '#f5c518', (0.15, 0.10, 0.85, 0.48)),
    'player': ('Joueur', '#0f9b0f', (0.15, 0.50, 0.85, 0.90)),
}


def log_detection(
    log_file: str,
    dealer: list[str],
    player: list[str],
    conf: float,
    action: str,
    evs: dict[str, float],
) -> None:
    """Journalise chaque main détectée et la décision dans detections.log (max 500 lignes)."""
    ev_str = " ".join(f"{k}={v:+.3f}" for k, v in evs.items())
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"P={','.join(player)} | conf={conf:.2f} | action={action.upper()} | {ev_str}\n"
    )
    append_log(log_file, line)


class BlackjackPopupApp(OverlayApp):
    """Application pop-up flottante pour l'analyse Blackjack en temps réel."""

    def __init__(self):
        cfg = load_config()
        bj_cfg = cfg.get('blackjack', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, bj_cfg.get('log_file', 'detections.log'))
        self._zones_file = os.path.join(BASE_DIR, bj_cfg.get('capture_zones_file', 'blackjack_capture_zones.json'))
        self._hit_soft_17 = bool(bj_cfg.get('hit_soft_17', False))
        self._das = bool(bj_cfg.get('das', True))

        action_colors = {
            'stand': colors.get('stand', '#15803d'),
            'hit': colors.get('hit', '#1d4ed8'),
            'double': colors.get('double', '#b45309'),
            'split': colors.get('split', '#7e22ce'),
            'bust': colors.get('bust', '#b91c1c'),
            None: colors.get('default', '#1e293b'),
            'default': colors.get('default', '#1e293b'),
        }
        zone_specs = build_zone_specs(BASE_ZONE_SPECS, cfg.get('zones', {}).get('blackjack'))

        super().__init__(
            config=cfg,
            zone_specs=zone_specs,
            action_colors=action_colors,
            title="Blackjack Analyzer",
            window_size=(1040, 700),
            app_section='blackjack',
        )

    def _init_vars(self):
        ocr_thr = float(self._config.get('ocr_confidence_threshold', 0.45))
        self.detector = BlackjackVisionDetector(ocr_conf_threshold=ocr_thr)
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _save_zones(self, zones: dict) -> None:
        save_zones_to_file(self._zones_file, zones, list(BASE_ZONE_SPECS.keys()))

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        dealer, player = res.get('dealer', []), res.get('player', [])
        if len(dealer) < 1 or len(player) < 2:
            self._incomplete_count += 1
            if self._incomplete_count >= 3:
                self._reset_detection_state()
                self._set_action_display("--", None)
            return

        self._incomplete_count = 0
        state = (tuple(dealer), tuple(player))
        if state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = state
            self._pending_count = 1

        conf = float(res.get('conf', 0.0) or 0.0)
        required_count = 1 if (conf >= 0.90 and len(dealer) >= 1 and len(player) >= 2) else 2

        if self._pending_count >= required_count and state != self._last_applied_state:
            self._last_applied_state = state
            action, evs = recommend_action(
                player,
                dealer,
                hit_soft_17=self._hit_soft_17,
                das=self._das,
            )
            if action is None:
                self._set_action_display("--", None)
            else:
                self._set_action_display(action.upper(), action)
                if evs:
                    log_detection(self._log_file, dealer, player, conf, action, evs)


if __name__ == '__main__':
    BlackjackPopupApp().run()
