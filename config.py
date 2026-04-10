"""
config.py — Season config, team colors, cache settings.
"""

import os

# ── Season ────────────────────────────────────────────────
YEAR = 2024

# ── Cache ─────────────────────────────────────────────────
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".ff1_cache")

# ── 2024/2026 Team Colors ──────────────────────────────────────
TEAM_COLORS = {
    "Red Bull Racing":  "#3671C6",
    "Ferrari":          "#E8002D",
    "Mercedes":         "#27F4D2",
    "McLaren":          "#FF8000",
    "Aston Martin":     "#229971",
    "Alpine":           "#FF87BC",
    "Williams":         "#64C4FF",
    "Racing Bulls":     "#6692FF",
    "RB":               "#6692FF",
    "Kick Sauber":      "#52E252",
    "Sauber":           "#52E252",
    "Haas F1 Team":     "#B6BABD",
    "Haas":             "#B6BABD",
}

# Fallback color for unknown teams
DEFAULT_COLOR = "#FFFFFF"

# ── Animation ─────────────────────────────────────────────
# Time step between animation frames (seconds of race time)
FRAME_STEP_S = 0.1      # finer time resolution for smoother interpolation

# Playback FPS — smoother at 60
FPS = 60

# Marker size for cars on track
CAR_MARKER_SIZE = 10

# Tyre compound colors
TYRE_COLORS = {
    "SOFT":        "#E8002D",
    "MEDIUM":      "#FFD700",
    "HARD":        "#FFFFFF",
    "INTERMEDIATE":"#39B54A",
    "WET":         "#0067FF",
    "UNKNOWN":     "#888888",
}
