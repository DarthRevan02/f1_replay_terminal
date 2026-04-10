"""
track_map.py — Extracts the circuit layout (track outline + corners)
from FastF1 and from the raw position data as a fallback.
"""

import numpy as np
import fastf1


def get_track_from_circuit_info(session: fastf1.core.Session):
    circuit_info = session.get_circuit_info()

    corners = []
    for _, row in circuit_info.corners.iterrows():
        corners.append(
            {
                "x":      float(row["X"]),
                "y":      float(row["Y"]),
                "number": int(row["Number"]),
                "letter": str(row.get("Letter", "") or ""),
            }
        )

    track_xy = _build_track_outline(session)
    return track_xy, corners


def _build_track_outline(session: fastf1.core.Session) -> np.ndarray:
    try:
        fastest = session.laps.pick_fastest()
        pos = fastest.get_pos_data()
        on = pos[pos["Status"] == "OnTrack"]
        if len(on) > 10:
            return np.column_stack([on["X"].values, on["Y"].values])
    except Exception:
        pass

    all_x, all_y = [], []
    for _, df in session.pos_data.items():
        on_track = df[df["Status"] == "OnTrack"]
        if not on_track.empty:
            all_x.append(on_track["X"].values)
            all_y.append(on_track["Y"].values)

    if not all_x:
        return np.empty((0, 2))

    x = np.concatenate(all_x)
    y = np.concatenate(all_y)
    pts = np.unique(
        np.column_stack([np.round(x, -1), np.round(y, -1)]), axis=0
    )
    return pts


def get_track_bounds(track_xy: np.ndarray, margin: float = 500.0) -> tuple:
    x_min = float(track_xy[:, 0].min()) - margin
    x_max = float(track_xy[:, 0].max()) + margin
    y_min = float(track_xy[:, 1].min()) - margin
    y_max = float(track_xy[:, 1].max()) + margin
    return x_min, x_max, y_min, y_max


def build_cumulative_distances(track_xy: np.ndarray) -> np.ndarray:
    """Returns cumulative arc-length distances along the track polyline."""
    diffs = np.diff(track_xy, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    return cum


def point_at_distance(track_xy: np.ndarray, cum_dist: np.ndarray, d: float):
    """Return (x, y) at distance d along the track (wraps around)."""
    total = cum_dist[-1]
    d = d % total
    idx = np.searchsorted(cum_dist, d, side="right") - 1
    idx = np.clip(idx, 0, len(track_xy) - 2)
    seg_len = cum_dist[idx + 1] - cum_dist[idx]
    if seg_len < 1e-6:
        return float(track_xy[idx, 0]), float(track_xy[idx, 1])
    t = (d - cum_dist[idx]) / seg_len
    x = track_xy[idx, 0] + t * (track_xy[idx + 1, 0] - track_xy[idx, 0])
    y = track_xy[idx, 1] + t * (track_xy[idx + 1, 1] - track_xy[idx, 1])
    return float(x), float(y)


def nearest_track_distance(track_xy: np.ndarray, cum_dist: np.ndarray, px: float, py: float) -> float:
    """Nearest arc-length position on track to point (px, py)."""
    dists = np.hypot(track_xy[:, 0] - px, track_xy[:, 1] - py)
    idx = int(np.argmin(dists))
    return float(cum_dist[idx])
