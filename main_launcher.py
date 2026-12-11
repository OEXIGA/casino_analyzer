"""
main_launcher.py - Interface principale de la suite Casino Analyzer
"""
import os
import sys
import subprocess
import tkinter as tk
from tkinter import messagebox

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class CasinoLauncher:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Casino Analyzer Suite")
        self.root.geometry("450x380")
        self.root.configure(bg="#0d1117")
        self.root.resizable(False, False)

        # Centrer la fenêtre sur l'écran
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (450 // 2)
        y = (self.root.winfo_screenheight() // 2) - (380 // 2)
        self.root.geometry(f"+{x}+{y}")

        self._build_ui()

    def _build_ui(self):
        # En-tête
        header_frame = tk.Frame(self.root, bg="#16213e", pady=15)
        header_frame.pack(fill=tk.X)

        lbl_title = tk.Label(
            header_frame, text="♠ Casino Analyzer Suite ♦",
            font=("Segoe UI", 16, "bold"), bg="#16213e", fg="#f5c518"
        )
        lbl_title.pack()

        lbl_sub = tk.Label(
            header_frame, text="Sélectionnez l'outil à démarrer",
            font=("Segoe UI", 9, "italic"), bg="#16213e", fg="#94a3b8"
        )
        lbl_sub.pack()

        # Conteneur des boutons
        btn_frame = tk.Frame(self.root, bg="#0d1117")
        btn_frame.pack(expand=True, fill=tk.BOTH, padx=40, pady=20)

        # Style des boutons
        btn_style = {
            "font": ("Segoe UI", 11, "bold"),
            "fg": "white",
            "bd": 0,
            "cursor": "hand2",
            "pady": 10,
        }

        # Bouton Blackjack
        btn_bj = tk.Button(
            btn_frame, text="Lancer Blackjack Analyzer",
            bg="#0f9b0f", activebackground="#15803d", activeforeground="white",
            command=lambda: self.launch_script("blackjack_analyzer.py"), **btn_style
        )
        btn_bj.pack(fill=tk.X, pady=(0, 15))

        # Bouton Poker
        btn_pk = tk.Button(
            btn_frame, text="Lancer Poker Analyzer",
            bg="#0284c7", activebackground="#0369a1", activeforeground="white",
            command=lambda: self.launch_script("poker_analyzer.py"), **btn_style
        )
        btn_pk.pack(fill=tk.X, pady=(0, 15))

        # Bouton Draw Poker
        btn_dp = tk.Button(
            btn_frame, text="Lancer Draw Poker Analyzer",
            bg="#7c3aed", activebackground="#6d28d9", activeforeground="white",
            command=lambda: self.launch_script("draw_poker_analyzer.py"), **btn_style
        )
        btn_dp.pack(fill=tk.X, pady=(0, 15))

        # Bouton Configuration
        btn_cfg = tk.Button(
            btn_frame, text="⚙ Ouvrir Configuration (config.toml)",
            bg="#475569", activebackground="#334155", activeforeground="white",
            font=("Segoe UI", 9, "bold"), bd=0, cursor="hand2", pady=6,
            command=self.open_config
        )
        btn_cfg.pack(fill=tk.X, pady=(10, 0))

    def launch_script(self, script_name):
        """Lance un script Python dans un processus indépendant (non bloquant)."""
        script_path = os.path.join(BASE_DIR, script_name)
        if not os.path.exists(script_path):
            messagebox.showerror(
                "Fichier introuvable",
                f"Le fichier '{script_name}' n'a pas été trouvé dans le dossier."
            )
            return

        # Trouver pythonw.exe pour que l'enfant ait un vrai event loop Tkinter
        python_dir = os.path.dirname(sys.executable)
        pythonw = os.path.join(python_dir, "pythonw.exe")
        interpreter = pythonw if os.path.exists(pythonw) else sys.executable

        try:
            # CREATE_NO_WINDOW (0x08000000) : masque la console de l'enfant
            subprocess.Popen(
                [interpreter, script_path],
                cwd=BASE_DIR,
                creationflags=0x08000000,
            )
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de lancer {script_name} :\n{e}")

    def open_config(self):
        """Ouvre le fichier config.toml avec l'éditeur de texte par défaut de Windows."""
        config_path = os.path.join(BASE_DIR, "config.toml")

        if os.path.exists(config_path):
            try:
                os.startfile(config_path)
            except Exception as e:
                messagebox.showerror("Erreur", f"Impossible d'ouvrir la configuration :\n{e}")
        else:
            messagebox.showwarning("Introuvable", "Le fichier de configuration est introuvable.")

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    CasinoLauncher().run()