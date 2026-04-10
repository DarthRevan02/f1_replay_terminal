"""
animator.py — F1 Race Replay with full feature set.

Controls:
    SPACE           Pause / Resume
    ← / →           Rewind / Fast-forward 30s
    ↑ / ↓           Speed up / slow down
    1–4             Set speed directly (0.5x, 1x, 2x, 4x)
    R               Restart
    D               Toggle DRS zones
    B               Toggle progress bar
    L               Toggle driver labels on track
    ESC             Quit
    Click leaderboard row → select driver (telemetry panel)
    Shift+Click     Multi-select
"""

import math
import datetime
import time as _time
import numpy as np
import arcade
import arcade.gui
import fastf1

import config
import data_loader
import track_map


# ── Constants ─────────────────────────────────────────────────────────────────
WINDOW_W  = 1500
WINDOW_H  = 900
BG_COLOR  = (10, 10, 18)

SPEED_STEPS = [0.5, 1.0, 2.0, 4.0]

CAR_RADIUS   = 7
SC_RADIUS    = 10
LABEL_SIZE   = 9
CORNER_SIZE  = 8

# Panel widths
LB_W  = 220   # leaderboard right panel
TEL_W = 240   # telemetry left panel (shown when driver selected)

TRACK_DARK = (30, 30, 40)
TRACK_MID  = (60, 62, 72)
TRACK_LIGHT= (90, 92, 102)

SC_COLOR    = (255, 160, 0)
SC_GLOW     = (255, 200, 0, 80)
VSC_COLOR   = (255, 220, 0)


def _hex(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _lerp_color(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def _tyre_color(compound: str) -> tuple[int, int, int]:
    hex_c = config.TYRE_COLORS.get(compound.upper(), config.TYRE_COLORS["UNKNOWN"])
    return _hex(hex_c)


# ── Race Window ────────────────────────────────────────────────────────────────
class RaceWindow(arcade.Window):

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

        print("[animator] Building lap/tyre info …")
        self.lap_number, self.tyre, self.retired = data_loader.build_lap_info(
            session, self.time_axis
        )

        print("[animator] Building position rankings …")
        self.pos_ranking = data_loader.build_positions_ranking(session, self.time_axis)

        print("[animator] Building track status …")
        self.track_status = data_loader.build_track_status(session, self.time_axis)

        print("[animator] Extracting track layout …")
        self.track_xy, self.corners = track_map.get_track_from_circuit_info(session)
        self.bounds    = track_map.get_track_bounds(self.track_xy, margin=280)
        self.cum_dist  = track_map.build_cumulative_distances(self.track_xy)

        # Safety car positions
        self._sc_frames = self._compute_sc_frames()

        self.frame_idx    = 0
        self.paused       = False
        self.speed_idx    = 1
        self._accumulator = 0.0

        self.n_frames = len(self.time_axis)
        self.drivers  = [d for d in self.positions if d in self.meta]

        # UI state
        self.show_labels   = True
        self.show_progress = True
        self.show_drs      = True
        self.selected_drvs = []   # driver nums (str) currently selected
        self._tel_cache    = {}   # drv -> (speed, gear, drs)

        self._glow_phase   = 0.0  # for pulsing SC glow

        self._compute_transform()
        self._track_pts = self._build_track_points()

        # Sorted leaderboard driver list (stable order for clicks)
        self._lb_drivers = list(self.drivers)

        # Total laps
        try:
            self.total_laps = int(session.laps["LapNumber"].max())
        except Exception:
            self.total_laps = 0

        print(f"[animator] Ready — {self.n_frames} frames, {len(self.drivers)} drivers")

    # ── Safety Car ────────────────────────────────────────────────────────────

    def _compute_sc_frames(self) -> list[dict | None]:
        """For each frame, compute SC info dict or None."""
        SC_AHEAD_M  = 500.0   # metres ahead of leader on track
        DEPLOY_S    = 3.0     # seconds for deploy/return animation
        result      = [None] * len(self.time_axis)

        # Pit lane anchor (just off track start)
        pit_x = float(self.track_xy[0, 0]) - 200.0 if len(self.track_xy) else 0.0
        pit_y = float(self.track_xy[0, 1]) - 200.0 if len(self.track_xy) else 0.0

        status = self.track_status
        n = len(self.time_axis)

        # Find SC segments: continuous runs of status '4'
        sc_segs = []
        i = 0
        while i < n:
            if status[i] == '4':
                j = i
                while j < n and status[j] == '4':
                    j += 1
                sc_segs.append((i, j - 1))
                i = j
            else:
                i += 1

        for seg_start, seg_end in sc_segs:
            seg_len = seg_end - seg_start + 1
            deploy_frames  = max(1, int(DEPLOY_S / self.frame_step))
            return_frames  = max(1, int(DEPLOY_S / self.frame_step))

            for fi in range(seg_start, seg_end + 1):
                # Find race leader at this frame
                leader_xy = self._leader_pos(fi)
                if leader_xy is None:
                    continue
                lx, ly = leader_xy

                # SC position = ahead of leader on track
                leader_d = track_map.nearest_track_distance(self.track_xy, self.cum_dist, lx, ly)
                sc_d     = leader_d + SC_AHEAD_M
                sx, sy   = track_map.point_at_distance(self.track_xy, self.cum_dist, sc_d)

                rel = fi - seg_start
                remaining = seg_end - fi

                if rel < deploy_frames:
                    phase = "deploying"
                    alpha = rel / deploy_frames
                    # lerp from pit to track
                    t = alpha
                    sx = pit_x + (sx - pit_x) * t
                    sy = pit_y + (sy - pit_y) * t
                elif remaining < return_frames:
                    phase = "returning"
                    alpha = remaining / return_frames
                    t = 1.0 - alpha
                    sx2, sy2 = sx, sy
                    sx = sx2 + (pit_x - sx2) * t
                    sy = sy2 + (pit_y - sy2) * t
                else:
                    phase = "on_track"
                    alpha = 1.0

                result[fi] = {"x": sx, "y": sy, "phase": phase, "alpha": alpha}

        return result

    def _leader_pos(self, fi: int):
        """(x, y) of current race leader at frame fi."""
        best_pos = 999
        best_xy  = None
        for drv in self.drivers:
            rp = self.pos_ranking.get(drv)
            if rp is None:
                continue
            p = rp[fi]
            xy = self.positions[drv][fi]
            if p < best_pos and not np.isnan(xy[0]):
                best_pos = p
                best_xy  = (xy[0], xy[1])
        return best_xy

    # ── Coordinate transform ──────────────────────────────────────────────────

    def _compute_transform(self):
        x_min, x_max, y_min, y_max = self.bounds
        lb_pad   = LB_W + 10
        tel_pad  = TEL_W + 10 if self.selected_drvs else 10
        margin_l = tel_pad + 40
        margin_r = lb_pad  + 40
        margin_v = 70

        avail_w = WINDOW_W - margin_l - margin_r
        avail_h = WINDOW_H - 2 * margin_v

        scale_x = avail_w / max(x_max - x_min, 1)
        scale_y = avail_h / max(y_max - y_min, 1)
        self._scale = min(scale_x, scale_y)

        track_w = (x_max - x_min) * self._scale
        track_h = (y_max - y_min) * self._scale
        cx      = margin_l + avail_w / 2
        cy      = WINDOW_H / 2

        self.ox = cx - track_w / 2 - x_min * self._scale
        self.oy = cy - track_h / 2 - y_min * self._scale

    def _tx(self, x): return x * self._scale + self.ox
    def _ty(self, y): return y * self._scale + self.oy
    def _txy(self, x, y): return self._tx(x), self._ty(y)

    def _build_track_points(self):
        if len(self.track_xy) < 2:
            return []
        return [(self._tx(p[0]), self._ty(p[1])) for p in self.track_xy]

    # ── Track drawing ─────────────────────────────────────────────────────────

    def _draw_track(self):
        pts = self._track_pts
        if len(pts) < 2:
            return
        # Outer glow
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]; x1, y1 = pts[i + 1]
            arcade.draw_line(x0, y0, x1, y1, (25, 25, 45), 24)
        # Dark base
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]; x1, y1 = pts[i + 1]
            arcade.draw_line(x0, y0, x1, y1, TRACK_DARK, 18)
        # Mid
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]; x1, y1 = pts[i + 1]
            arcade.draw_line(x0, y0, x1, y1, TRACK_MID, 10)
        # Centre line
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]; x1, y1 = pts[i + 1]
            arcade.draw_line(x0, y0, x1, y1, TRACK_LIGHT, 2)

    # ── Update ────────────────────────────────────────────────────────────────

    def on_update(self, delta_time: float):
        self._glow_phase = (self._glow_phase + delta_time * 3.0) % (2 * math.pi)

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
        self._draw_corners()
        self._draw_sc()
        self._draw_cars()
        self._draw_hud()
        self._draw_leaderboard()
        if self.selected_drvs:
            self._draw_telemetry()
        if self.show_progress:
            self._draw_progress_bar()
        self._draw_controls_hint()

    def _draw_corners(self):
        for c in self.corners:
            sx, sy = self._txy(c["x"], c["y"])
            arcade.draw_text(
                str(c["number"]) + c.get("letter", ""),
                sx, sy, color=(90, 90, 110),
                font_size=CORNER_SIZE, anchor_x="center", anchor_y="center",
            )

    def _draw_sc(self):
        fi = self.frame_idx
        sc = self._sc_frames[fi]
        if sc is None:
            return

        sx, sy  = self._txy(sc["x"], sc["y"])
        alpha   = sc["alpha"]
        phase   = sc["phase"]

        # Pulsing glow for deploying/returning
        if phase in ("deploying", "returning"):
            glow_r = 18 + 6 * math.sin(self._glow_phase)
            glow_a = int(alpha * 100 * (0.5 + 0.5 * math.sin(self._glow_phase)))
            arcade.draw_circle_filled(sx, sy, glow_r, (*SC_COLOR, glow_a))
        else:
            # Steady glow
            glow_a = int(60 + 30 * math.sin(self._glow_phase))
            arcade.draw_circle_filled(sx, sy, 20, (*SC_COLOR, glow_a))

        # Body
        sc_col = (*SC_COLOR, int(alpha * 255))
        arcade.draw_circle_filled(sx, sy, SC_RADIUS, sc_col)
        arcade.draw_circle_outline(sx, sy, SC_RADIUS + 2, (*SC_COLOR, int(alpha * 200)), 2)

        label = {"deploying": "SC DEPLOYING", "returning": "SC IN", "on_track": "SC"}[phase]
        arcade.draw_text(
            label, sx, sy + SC_RADIUS + 4,
            color=(255, 220, 0, int(alpha * 255)),
            font_size=8, bold=True, anchor_x="center", anchor_y="bottom",
        )

    def _draw_cars(self):
        fi = self.frame_idx
        for drv in self.drivers:
            xy  = self.positions[drv][fi]
            if np.isnan(xy[0]):
                continue
            sx, sy   = self._txy(xy[0], xy[1])
            color    = _hex(self.meta[drv]["color"])
            is_sel   = drv in self.selected_drvs
            is_ret   = self.retired.get(drv, np.zeros(1, bool))[fi]

            draw_color = (80, 80, 80) if is_ret else color

            # Glow for selected
            if is_sel:
                arcade.draw_circle_filled(sx, sy, CAR_RADIUS + 5, (*draw_color, 80))

            arcade.draw_circle_filled(sx, sy, CAR_RADIUS, draw_color)
            arcade.draw_circle_outline(sx, sy, CAR_RADIUS, (255, 255, 255), 1.5 if is_sel else 1)

            if self.show_labels:
                arcade.draw_text(
                    self.meta[drv]["abbr"],
                    sx, sy + CAR_RADIUS + 2,
                    color=(255, 255, 255) if not is_ret else (120, 120, 120),
                    font_size=LABEL_SIZE, bold=True,
                    anchor_x="center", anchor_y="bottom",
                )

    def _draw_hud(self):
        fi = self.frame_idx
        event_name = self.session.event["EventName"]

        # Title bar
        arcade.draw_lrbt_rectangle_filled(0, WINDOW_W, WINDOW_H - 36, WINDOW_H, (15, 15, 25, 220))

        arcade.draw_text(
            f"  {config.YEAR}  {event_name}  —  Race Replay",
            WINDOW_W / 2, WINDOW_H - 18,
            color=(255, 255, 255), font_size=15, bold=True,
            anchor_x="center", anchor_y="center",
        )

        # Time
        t = self.time_axis[fi]
        arcade.draw_text(
            str(datetime.timedelta(seconds=int(t))),
            WINDOW_W - LB_W - 16, WINDOW_H - 18,
            color=(200, 200, 200), font_size=13, bold=True,
            anchor_x="right", anchor_y="center",
        )

        # Speed / Pause
        status = f"{'⏸  ' if self.paused else '▶  '}{SPEED_STEPS[self.speed_idx]}×"
        arcade.draw_text(
            status, 14, WINDOW_H - 18,
            color=(255, 215, 0), font_size=12, bold=True,
            anchor_x="left", anchor_y="center",
        )

        # Lap counter
        try:
            # Use best-placed driver's lap as current lap
            cur_lap = 1
            for drv in self.drivers:
                if not self.retired.get(drv, np.zeros(1, bool))[fi]:
                    laps_arr = self.lap_number.get(drv)
                    if laps_arr is not None:
                        cur_lap = max(cur_lap, int(laps_arr[fi]))
                        break
            arcade.draw_text(
                f"Lap {cur_lap} / {self.total_laps}",
                WINDOW_W // 2, WINDOW_H - 54,
                color=(180, 180, 180), font_size=11,
                anchor_x="center", anchor_y="center",
            )
        except Exception:
            pass

        # Safety car banner
        ts = self.track_status[fi]
        if ts == '4':
            arcade.draw_lrbt_rectangle_filled(
                WINDOW_W // 2 - 110, WINDOW_W // 2 + 110,
                WINDOW_H - 80, WINDOW_H - 58,
                (200, 120, 0, 200)
            )
            arcade.draw_text(
                "⚠  SAFETY CAR DEPLOYED  ⚠",
                WINDOW_W // 2, WINDOW_H - 69,
                color=(255, 240, 0), font_size=11, bold=True,
                anchor_x="center", anchor_y="center",
            )
        elif ts == '5':
            arcade.draw_lrbt_rectangle_filled(
                WINDOW_W // 2 - 110, WINDOW_W // 2 + 110,
                WINDOW_H - 80, WINDOW_H - 58,
                (160, 140, 0, 200)
            )
            arcade.draw_text(
                "⚠  VIRTUAL SAFETY CAR  ⚠",
                WINDOW_W // 2, WINDOW_H - 69,
                color=(255, 240, 0), font_size=11, bold=True,
                anchor_x="center", anchor_y="center",
            )

    # ── Leaderboard ───────────────────────────────────────────────────────────

    def _draw_leaderboard(self):
        fi   = self.frame_idx
        bx   = WINDOW_W - LB_W
        by   = 0
        bh   = WINDOW_H - 36

        # Background
        arcade.draw_lrbt_rectangle_filled(bx, WINDOW_W, by, by + bh, (12, 12, 22, 230))
        arcade.draw_line(bx, by, bx, by + bh, (50, 50, 70), 1)

        # Header
        arcade.draw_lrbt_rectangle_filled(bx, WINDOW_W, bh - 26, bh, (20, 20, 35))
        arcade.draw_text(
            "LEADERBOARD", bx + LB_W // 2, bh - 13,
            color=(200, 200, 200), font_size=9, bold=True,
            anchor_x="center", anchor_y="center",
        )

        # Sort drivers by current race position
        def sort_key(d):
            rp = self.pos_ranking.get(d)
            return rp[fi] if rp is not None else 99

        sorted_drvs = sorted(self._lb_drivers, key=sort_key)
        self._lb_sorted = sorted_drvs   # store for click detection

        row_h = min(34, (bh - 28) // max(len(sorted_drvs), 1))
        for i, drv in enumerate(sorted_drvs):
            y_row = bh - 28 - (i + 1) * row_h
            is_sel = drv in self.selected_drvs
            is_ret = self.retired.get(drv, np.zeros(1, bool))[fi]

            color = _hex(self.meta[drv]["color"])
            bg_col = (30, 30, 50) if is_sel else (18, 18, 30)
            if is_ret:
                bg_col = (25, 15, 15)

            arcade.draw_lrbt_rectangle_filled(bx + 1, WINDOW_W - 1, y_row, y_row + row_h, bg_col)
            arcade.draw_line(bx + 1, y_row, WINDOW_W - 1, y_row, (30, 30, 50), 1)

            # Position number
            rp = self.pos_ranking.get(drv)
            pos_num = rp[fi] if rp is not None else "?"
            arcade.draw_text(
                f"P{pos_num}", bx + 10, y_row + row_h // 2,
                color=(150, 150, 160), font_size=8, bold=True,
                anchor_x="left", anchor_y="center",
            )

            # Team color bar
            arcade.draw_lrbt_rectangle_filled(bx + 36, bx + 39, y_row + 4, y_row + row_h - 4, color)

            # Driver abbr
            arcade.draw_text(
                self.meta[drv]["abbr"], bx + 44, y_row + row_h // 2,
                color=(80, 80, 80) if is_ret else (240, 240, 240),
                font_size=9, bold=True,
                anchor_x="left", anchor_y="center",
            )

            if is_ret:
                arcade.draw_text(
                    "OUT", bx + 90, y_row + row_h // 2,
                    color=(200, 60, 60), font_size=8, bold=True,
                    anchor_x="left", anchor_y="center",
                )
            else:
                # Tyre compound
                tyre_arr = self.tyre.get(drv)
                compound = tyre_arr[fi] if tyre_arr is not None else "UNKNOWN"
                tc = _tyre_color(compound)
                arcade.draw_circle_filled(bx + 95, y_row + row_h // 2, 5, tc)
                arcade.draw_text(
                    compound[:1], bx + 104, y_row + row_h // 2,
                    color=tc, font_size=8,
                    anchor_x="left", anchor_y="center",
                )

            # Lap
            lap_arr = self.lap_number.get(drv)
            if lap_arr is not None and not is_ret:
                arcade.draw_text(
                    f"L{lap_arr[fi]}", bx + 145, y_row + row_h // 2,
                    color=(120, 120, 140), font_size=7,
                    anchor_x="left", anchor_y="center",
                )

        # Store row height for click detection
        self._lb_row_h  = row_h
        self._lb_top    = bh - 28
        self._lb_bx     = bx

    # ── Telemetry Panel ───────────────────────────────────────────────────────

    def _draw_telemetry(self):
        fi  = self.frame_idx
        bx  = 0
        bh  = WINDOW_H - 36
        bw  = TEL_W

        arcade.draw_lrbt_rectangle_filled(bx, bx + bw, 0, bh, (12, 12, 22, 230))
        arcade.draw_line(bx + bw, 0, bx + bw, bh, (50, 50, 70), 1)

        arcade.draw_lrbt_rectangle_filled(bx, bx + bw, bh - 26, bh, (20, 20, 35))
        arcade.draw_text(
            "TELEMETRY", bx + bw // 2, bh - 13,
            color=(200, 200, 200), font_size=9, bold=True,
            anchor_x="center", anchor_y="center",
        )

        cy = bh - 40
        for drv in self.selected_drvs:
            if drv not in self.meta:
                continue
            color = _hex(self.meta[drv]["color"])

            # Fetch telemetry (cached)
            if drv not in self._tel_cache:
                print(f"[animator] Fetching telemetry for {self.meta[drv]['abbr']} …")
                self._tel_cache[drv] = data_loader.get_telemetry(self.session, drv, self.time_axis)
            speed_arr, gear_arr, drs_arr = self._tel_cache[drv]

            speed = speed_arr[fi] if not np.isnan(speed_arr[fi]) else 0
            gear  = gear_arr[fi]  if not np.isnan(gear_arr[fi])  else 0
            drs   = drs_arr[fi]   if not np.isnan(drs_arr[fi])   else 0

            # Driver header
            arcade.draw_lrbt_rectangle_filled(bx + 6, bx + bw - 6, cy - 20, cy + 4, (20, 20, 35))
            arcade.draw_lrbt_rectangle_filled(bx + 6, bx + 10, cy - 20, cy + 4, color)
            arcade.draw_text(
                self.meta[drv]["abbr"], bx + 16, cy - 8,
                color=color, font_size=10, bold=True,
                anchor_x="left", anchor_y="center",
            )
            arcade.draw_text(
                self.meta[drv]["team"], bx + 16, cy - 20,
                color=(120, 120, 140), font_size=7,
                anchor_x="left", anchor_y="center",
            )
            cy -= 30

            # Speed gauge
            max_speed = 350.0
            bar_w = bw - 30
            fill  = min(speed / max_speed, 1.0)
            arcade.draw_lrbt_rectangle_filled(bx + 14, bx + 14 + bar_w, cy - 14, cy - 2, (25, 25, 40))
            arcade.draw_lrbt_rectangle_filled(bx + 14, bx + 14 + int(bar_w * fill), cy - 14, cy - 2, color)
            arcade.draw_text(f"SPEED  {int(speed)} km/h", bx + 14, cy,
                color=(210, 210, 210), font_size=8, anchor_x="left", anchor_y="bottom")
            cy -= 22

            # Gear
            arcade.draw_text(
                f"GEAR    {int(gear)}", bx + 14, cy,
                color=(180, 180, 200), font_size=9, anchor_x="left", anchor_y="bottom"
            )
            cy -= 16

            # DRS
            drs_on = int(drs) in (10, 12, 14)
            drs_col = (0, 230, 100) if drs_on else (100, 100, 120)
            arcade.draw_text(
                f"DRS     {'ON' if drs_on else 'OFF'}", bx + 14, cy,
                color=drs_col, font_size=9, bold=drs_on, anchor_x="left", anchor_y="bottom"
            )
            cy -= 16

            # Current lap
            lap_arr = self.lap_number.get(drv)
            if lap_arr is not None:
                tyre_arr = self.tyre.get(drv)
                compound = tyre_arr[fi] if tyre_arr is not None else "?"
                tc = _tyre_color(compound)
                arcade.draw_text(
                    f"LAP     {lap_arr[fi]}", bx + 14, cy,
                    color=(180, 180, 200), font_size=9, anchor_x="left", anchor_y="bottom"
                )
                cy -= 16
                # Tyre
                arcade.draw_circle_filled(bx + 22, cy - 6, 5, tc)
                arcade.draw_text(
                    f"  {compound}", bx + 28, cy,
                    color=tc, font_size=9, anchor_x="left", anchor_y="bottom"
                )
                cy -= 20

            # Retired?
            ret = self.retired.get(drv, np.zeros(1, bool))[fi]
            if ret:
                arcade.draw_text(
                    "RETIRED", bx + 14, cy,
                    color=(200, 60, 60), font_size=9, bold=True,
                    anchor_x="left", anchor_y="bottom"
                )
                cy -= 14

            cy -= 10
            arcade.draw_line(bx + 10, cy, bx + bw - 10, cy, (40, 40, 60), 1)
            cy -= 10

    # ── Progress Bar ──────────────────────────────────────────────────────────

    def _draw_progress_bar(self):
        bx  = TEL_W + 10 if self.selected_drvs else 10
        by  = 8
        bw  = WINDOW_W - LB_W - bx - 10
        bh  = 10

        progress = self.frame_idx / max(self.n_frames - 1, 1)
        arcade.draw_lrbt_rectangle_filled(bx, bx + bw, by, by + bh, (30, 30, 50))
        arcade.draw_lrbt_rectangle_filled(bx, bx + int(bw * progress), by, by + bh, (220, 60, 60))
        arcade.draw_lrbt_rectangle_outline(bx, bx + bw, by, by + bh, (60, 60, 80), 1)

        # Scrub handle
        hx = bx + int(bw * progress)
        arcade.draw_circle_filled(hx, by + bh // 2, 6, (240, 80, 80))

    # ── Controls hint ─────────────────────────────────────────────────────────

    def _draw_controls_hint(self):
        hints = (
            "SPACE: pause  |  ←→: ±30s  |  ↑↓: speed  |  1-4: set speed  "
            "|  R: restart  |  L: labels  |  B: progress  |  ESC: quit  "
            "|  Click LB: telemetry  |  Shift+Click: multi"
        )
        arcade.draw_lrbt_rectangle_filled(0, WINDOW_W, 0, 18, (8, 8, 16, 200))
        arcade.draw_text(
            hints, WINDOW_W // 2, 9,
            color=(80, 80, 100), font_size=7,
            anchor_x="center", anchor_y="center",
        )

    # ── Input ─────────────────────────────────────────────────────────────────

    def on_key_press(self, key, modifiers):
        skip = int(30.0 / self.frame_step)   # 30 seconds

        if   key == arcade.key.SPACE:
            self.paused = not self.paused

        elif key == arcade.key.R:
            self.frame_idx = 0; self._accumulator = 0.0; self.paused = False

        elif key == arcade.key.LEFT:
            self.frame_idx = max(0, self.frame_idx - skip)

        elif key == arcade.key.RIGHT:
            self.frame_idx = min(self.n_frames - 1, self.frame_idx + skip)

        elif key == arcade.key.UP:
            self.speed_idx = min(self.speed_idx + 1, len(SPEED_STEPS) - 1)

        elif key == arcade.key.DOWN:
            self.speed_idx = max(self.speed_idx - 1, 0)

        elif key == arcade.key.ESCAPE:
            arcade.exit()

        elif key == arcade.key.L:
            self.show_labels = not self.show_labels

        elif key == arcade.key.B:
            self.show_progress = not self.show_progress

        elif key == arcade.key.D:
            self.show_drs = not self.show_drs

        elif key == arcade.key.KEY_1: self.speed_idx = 0
        elif key == arcade.key.KEY_2: self.speed_idx = 1
        elif key == arcade.key.KEY_3: self.speed_idx = 2
        elif key == arcade.key.KEY_4: self.speed_idx = 3

    def on_mouse_press(self, x, y, button, modifiers):
        if not hasattr(self, "_lb_sorted"):
            return

        bx = self._lb_bx
        if x < bx:
            return   # click not in leaderboard panel

        # Which row was clicked?
        top   = self._lb_top
        row_h = self._lb_row_h
        for i, drv in enumerate(self._lb_sorted):
            y_top = top - (i + 1) * row_h
            y_bot = y_top + row_h
            if y_bot >= y >= y_top:
                shift = modifiers & arcade.key.MOD_SHIFT
                if shift:
                    if drv in self.selected_drvs:
                        self.selected_drvs.remove(drv)
                    else:
                        self.selected_drvs.append(drv)
                else:
                    if self.selected_drvs == [drv]:
                        self.selected_drvs = []
                    else:
                        self.selected_drvs = [drv]
                self._compute_transform()
                self._track_pts = self._build_track_points()
                break

    def on_resize(self, width, height):
        super().on_resize(width, height)
        global WINDOW_W, WINDOW_H
        WINDOW_W, WINDOW_H = width, height
        self._compute_transform()
        self._track_pts = self._build_track_points()


# ── Public API ────────────────────────────────────────────────────────────────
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
            "Use animator_mpl.py for video saving."
        )
