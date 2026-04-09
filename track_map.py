"""
track_map.py — Extracts the circuit layout (track outline + corners)
from FastF1 and from the raw position data as a fallback.
"""

import numpy as np
import fastf1
import fastf1.plotting


def get_track_from_circuit_info(
    session: fastf1.core.Session,
) -> tuple[np.ndarray, list[dict]]:
    """
    Use FastF1's circuit_info to get the track centerline and corner labels.

    Returns:
        track_xy : ndarray of shape (N, 2)  — (X, Y) centerline points
        corners  : list of dicts with keys 'x', 'y', 'number', 'letter'
    """
    circuit_info = session.get_circuit_info()

    # Rotate corners onto the track coordinate system
    angle = circuit_info.rotation / 180 * np.pi
    offset = circuit_info.offset       # (x_offset, y_offset) array

    corners = []
    for _, row in circuit_info.corners.iterrows():
        # Rotate corner coordinates
        x_rot = (
            row["X"] * np.cos(angle) - row["Y"] * np.sin(angle) + offset[0]
        )
        y_rot = (
            row["X"] * np.sin(angle) + row["Y"] * np.cos(angle) + offset[1]
        )
        corners.append(
            {
                "x":      x_rot,
                "y":      y_rot,
                "number": row["Number"],
                "letter": row.get("Letter", ""),
            }
        )

    # Build track centerline from raw position data (all drivers combined)
    # This gives a dense, accurate outline of the racing surface
    track_xy = _build_track_outline(session)

    return track_xy, corners


def _build_track_outline(session: fastf1.core.Session) -> np.ndarray:
    """
    Reconstruct the track outline by collecting every unique (X, Y) point
    across all drivers' telemetry, then sorting them into a continuous path.
    """
    all_x, all_y = [], []

    for _, df in session.pos_data.items():
        on_track = df[df["Status"] == "OnTrack"]
        all_x.append(on_track["X"].values)
        all_y.append(on_track["Y"].values)

    if not all_x:
        return np.empty((0, 2))

    x = np.concatenate(all_x)
    y = np.concatenate(all_y)

    # Down-sample to a manageable number of track-outline points
    # using the fastest lap's line only
    try:
        fastest = session.laps.pick_fastest()
        pos = fastest.get_pos_data()
        on = pos[pos["Status"] == "OnTrack"]
        return np.column_stack([on["X"].values, on["Y"].values])
    except Exception:
        # Fallback: thin the full cloud by rounding to nearest 10 m
        pts = np.unique(
            np.column_stack([np.round(x, -1), np.round(y, -1)]), axis=0
        )
        return pts


def get_track_bounds(track_xy: np.ndarray, margin: float = 500.0) -> tuple:
    """
    Return (x_min, x_max, y_min, y_max) with a margin, for axis limits.
    """
    x_min = track_xy[:, 0].min() - margin
    x_max = track_xy[:, 0].max() + margin
    y_min = track_xy[:, 1].min() - margin
    y_max = track_xy[:, 1].max() + margin
    return x_min, x_max, y_min, y_max
