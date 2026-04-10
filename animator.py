"""
animator.py — Renders the F1 race replay using the Arcade game library.
 
Controls:
    SPACE       Pause / Resume
    R           Restart
    UP / DOWN   Speed up / slow down
    1–6         Set speed directly (0.5x, 1x, 2x, 5x, 10x, 20x)
    ESC         Quit
"""
 
import datetime
import numpy as np
import arcade
import fastf1
 
import config
import data_loader
import track_map
 
 
# ── Constants ────────────────────────────────────────────────────────────────
WINDOW_W   = 1400
WINDOW_H   = 900
BG_COLOR   = (15, 15, 15)
TRACK_DARK = (42, 42, 42)
TRACK_MID  = (68, 68, 68)
 
SPEED_STEPS = [0.5, 1, 2, 5, 10, 20]
 
CAR_RADIUS  = 8
LABEL_SIZE  = 10
CORNER_SIZE = 9
 
 
def _hex(h: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' to (R, G, B) int tuple."""
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
 
 
class RaceWindow(arcade.Window):
    """Main Arcade window for the race replay."""
 
    def __init__(self, session: fastf1.core.Session, frame_step: float, fps: int):
        super().__init__(WINDOW_W, WINDOW_H, "F1 Race Replay", resizable=True)
        arcade.set_background_color(BG_COLOR)
 
        self.session    = session
        self.frame_step = frame_step
        self.fps        = fps
 
        print("[animator] Building driver metadata …")
        self.meta = data_loader.get_driver_meta(session)
 
        print("[animator] Synchronising positions …")
        self.time_axis, self.positions = data_loader.build_synchronized_positions(
            session, frame_step
        )
 
        print("[animator] Extracting track layout …")
        self.track_xy, self.corners = track_map.get_track_from_circuit_info(session)
        self.bounds = track_map.get_track_bounds(self.track_xy, margin=300)
 
        self.frame_idx    = 0
        self.paused       = False
        self.speed_idx    = 1
        self._accumulator = 0.0
 
        self.n_frames = len(self.time_axis)
        self.drivers  = [d for d in self.positions if d in self.meta]
 
        self._compute_transform()
        # Pre-compute transformed track points for drawing
        self._track_pts = self._build_track_points()
 
        print(f"[animator] Ready — {self.n_frames} frames, {len(self.drivers)} drivers")
 
    # ── Coordinate transform ──────────────────────────────────────────────────
 
    def _compute_transform(self):
        x_min, x_max, y_min, y_max = self.bounds
        margin  = 60
        scale_x = (WINDOW_W - 2 * margin) / (x_max - x_min)
        scale_y = (WINDOW_H - 2 * margin) / (y_max - y_min)
        self._scale = min(scale_x, scale_y)
        track_w = (x_max - x_min) * self._scale
        track_h = (y_max - y_min) * self._scale
        self.ox  = (WINDOW_W - track_w) / 2 - x_min * self._scale
        self.oy  = (WINDOW_H - track_h) / 2 - y_min * self._scale
 
    def _tx(self, x): return x * self._scale + self.ox
    def _ty(self, y): return y * self._scale + self.oy
    def _txy(self, x, y): return self._tx(x), self._ty(y)
 
    # ── Track point cache ─────────────────────────────────────────────────────
 
    def _build_track_points(self):
        """Pre-compute screen-space track points."""
        if len(self.track_xy) < 2:
            return []
        return [(self._tx(p[0]), self._ty(p[1])) for p in self.track_xy]

    def _draw_track(self):
        """Draw the track as two layers of lines (dark wide + mid narrow)."""
        pts = self._track_pts
        if len(pts) < 2:
            return
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            arcade.draw_line(x0, y0, x1, y1, TRACK_DARK, 18)
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            arcade.draw_line(x0, y0, x1, y1, TRACK_MID, 8)

    # ── Update ────────────────────────────────────────────────────────────────
 
    def on_update(self, delta_time: float):
        if self.paused or self.frame_idx >= self.n_frames - 1:
            return
        speed     = SPEED_STEPS[self.speed_idx]
        step_time = self.frame_step / speed
        self._accumulator += delta_time
        while self._accumulator >= step_time:
            self._accumulator -= step_time
            self.frame_idx = min(self.frame_idx + 1, self.n_frames - 1)
 
    # ── Draw ──────────────────────────────────────────────────────────────────
 
    def on_draw(self):
        self.clear()
        self._draw_track()
 
        # Corner labels
        for c in self.corners:
            sx, sy = self._txy(c["x"], c["y"])
            arcade.draw_text(
                str(c["number"]) + c.get("letter", ""),
                sx, sy, color=(120, 120, 120),
                font_size=CORNER_SIZE, anchor_x="center", anchor_y="center",
            )
 
        # Cars
        fi = self.frame_idx
        for drv in self.drivers:
            xy = self.positions[drv][fi]
            if np.isnan(xy[0]):
                continue
            sx, sy = self._txy(xy[0], xy[1])
            color  = _hex(self.meta[drv]["color"])
            arcade.draw_circle_filled(sx, sy, CAR_RADIUS, color)
            arcade.draw_circle_outline(sx, sy, CAR_RADIUS, (255, 255, 255), 1)
            arcade.draw_text(
                self.meta[drv]["abbr"],
                sx, sy + CAR_RADIUS + 2,
                color=(255, 255, 255), font_size=LABEL_SIZE, bold=True,
                anchor_x="center", anchor_y="bottom",
            )
 
        self._draw_hud()
        self._draw_legend()
        self._draw_controls_hint()
 
    def _draw_hud(self):
        event_name = self.session.event["EventName"]
        arcade.draw_text(
            f"{config.YEAR} {event_name} — Race Replay",
            WINDOW_W / 2, WINDOW_H - 20,
            color=(255, 255, 255), font_size=16, bold=True,
            anchor_x="center", anchor_y="top",
        )
        t = self.time_axis[self.frame_idx]
        arcade.draw_text(
            str(datetime.timedelta(seconds=int(t))),
            WINDOW_W - 20, WINDOW_H - 20,
            color=(255, 255, 255), font_size=14, bold=True,
            anchor_x="right", anchor_y="top",
        )
        status = f"{'⏸  PAUSED  |  ' if self.paused else ''}Speed: {SPEED_STEPS[self.speed_idx]}×"
        arcade.draw_text(
            status, 20, WINDOW_H - 20,
            color=(255, 215, 0), font_size=12, bold=True,
            anchor_x="left", anchor_y="top",
        )
 
    def _draw_legend(self):
        col_w = 200
        row_h = 18
        cols  = 2
        pad   = 12
        n     = len(self.drivers)
        rows  = (n + cols - 1) // cols
        box_h = rows * row_h + pad * 2
        box_w = cols * col_w + pad * 2
        bx    = WINDOW_W - box_w - 10
        by    = 10
 
        arcade.draw_lrbt_rectangle_filled(bx, bx + box_w, by, by + box_h, (20, 20, 20, 180))
 
        for i, drv in enumerate(self.drivers):
            col = i % cols
            row = i // cols
            x   = bx + pad + col * col_w
            y   = by + pad + (rows - 1 - row) * row_h
            color = _hex(self.meta[drv]["color"])
            arcade.draw_rectangle_filled(x + 6, y + 6, 12, 12, color)
            arcade.draw_text(
                f"  {self.meta[drv]['abbr']} — {self.meta[drv]['team']}",
                x + 14, y, color=(220, 220, 220), font_size=9,
                anchor_x="left", anchor_y="bottom",
            )
 
    def _draw_controls_hint(self):
        arcade.draw_text(
            "SPACE: pause  |  R: restart  |  ↑↓: speed  |  1-6: set speed  |  ESC: quit",
            10, 10, color=(100, 100, 100), font_size=8,
            anchor_x="left", anchor_y="bottom",
        )
 
    # ── Input ─────────────────────────────────────────────────────────────────
 
    def on_key_press(self, key, modifiers):
        if   key == arcade.key.SPACE:  self.paused = not self.paused
        elif key == arcade.key.R:
            self.frame_idx = 0; self._accumulator = 0.0; self.paused = False
        elif key == arcade.key.UP:     self.speed_idx = min(self.speed_idx + 1, len(SPEED_STEPS) - 1)
        elif key == arcade.key.DOWN:   self.speed_idx = max(self.speed_idx - 1, 0)
        elif key == arcade.key.ESCAPE: arcade.exit()
        elif key == arcade.key.KEY_1:  self.speed_idx = 0
        elif key == arcade.key.KEY_2:  self.speed_idx = 1
        elif key == arcade.key.KEY_3:  self.speed_idx = 2
        elif key == arcade.key.KEY_4:  self.speed_idx = 3
        elif key == arcade.key.KEY_5:  self.speed_idx = 4
        elif key == arcade.key.KEY_6:  self.speed_idx = 5

    def on_resize(self, width, height):
        super().on_resize(width, height)
        self._compute_transform()
        self._track_pts = self._build_track_points()


# ── Public API — same interface as before ─────────────────────────────────────
class RaceAnimator:
    def __init__(
        self,
        session: fastf1.core.Session,
        frame_step: float = config.FRAME_STEP_S,
        fps: int = config.FPS,
    ):
        self.session    = session
        self.frame_step = frame_step
        self.fps        = fps

    def show(self):
        window = RaceWindow(self.session, self.frame_step, self.fps)
        arcade.run()

    def save(self, path: str, dpi: int = 150):
        raise NotImplementedError(
            "Arcade backend does not support video export.\n"
            "Rename animator_mpl.py to animator.py to save videos."
        )
