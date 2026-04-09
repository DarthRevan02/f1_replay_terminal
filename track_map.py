"""
track_map.py — Extracts the circuit layout (track outline + corners)
from FastF1 and from the raw position data as a fallback.
"""

import numpy as np
import fastf1


def get_track_from_circuit_info(session: fastf1.core.Session):
    """
    Use FastF1's circuit_info to get corner labels.

    Corner X/Y are already in the same coordinate space as the telemetry
    position data — no rotation or offset transform is needed.

    Returns:
        track_xy : ndarray of shape (N, 2)
        corners  : list of dicts with keys 'x', 'y', 'number', 'letter'
    """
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
    """
    Build the track centre-line from the fastest lap's position data.
    Falls back to a down-sampled cloud of all drivers if that fails.
    """
    # Primary: fastest lap gives a clean, ordered polyline
    try:
        fastest = session.laps.pick_fastest()
        pos = fastest.get_pos_data()
        on = pos[pos["Status"] == "OnTrack"]
        if len(on) > 10:
            return np.column_stack([on["X"].values, on["Y"].values])
    except Exception:
        pass

    # Fallback: collect all on-track points from every driver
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

    # Thin the point cloud to ≈10 m resolution
    pts = np.unique(
        np.column_stack([np.round(x, -1), np.round(y, -1)]), axis=0
    )
    return pts


def get_track_bounds(track_xy: np.ndarray, margin: float = 500.0) -> tuple:
    """Return (x_min, x_max, y_min, y_max) with a margin for axis limits."""
    x_min = float(track_xy[:, 0].min()) - margin
    x_max = float(track_xy[:, 0].max()) + margin
    y_min = float(track_xy[:, 1].min()) - margin
    y_max = float(track_xy[:, 1].max()) + margin
    return x_min, x_max, y_min, y_max