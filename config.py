"""
config.py — Season config, team colors, cache settings.
"""

import os

# ── Season ────────────────────────────────────────────────
YEAR = 2024

# ── Cache ─────────────────────────────────────────────────
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".ff1_cache")

# ── 2026 Team Colors ──────────────────────────────────────
TEAM_COLORS = {
    "Red Bull Racing":  "#3671C6",
    "Ferrari":          "#E8002D",
    "Mercedes":         "#27F4D2",
    "McLaren":          "#FF8000",
    "Aston Martin":     "#229971",
    "Alpine":           "#FF87BC",
    "Williams":         "#64C4FF",
    "Racing Bulls":     "#6692FF",
    "Kick Sauber":      "#52E252",
    "Haas F1 Team":     "#B6BABD",
}

# Fallback color for unknown teams
DEFAULT_COLOR = "#FFFFFF"

# ── Animation ─────────────────────────────────────────────
# Time step between animation frames (seconds of race time)
FRAME_STEP_S = 0.5

# Playback FPS
FPS = 30

# Marker size for cars on track
CAR_MARKER_SIZE = 10
