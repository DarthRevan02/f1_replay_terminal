"""
race_selector.py — Beautiful Arcade-based race selector.
Step 1: pick a season year.
Step 2: pick a race from that season.
Returns (year, gp_round_number) or None if user closes.
"""

import arcade
import fastf1
import data_loader
import config

# ── Config ────────────────────────────────────────────────────────────────────
SEL_W = 800
SEL_H = 620
BG    = (10, 10, 20)

AVAILABLE_YEARS = list(range(2018, 2026))   # FastF1 reliably supports 2018+

ACCENT   = (220, 60, 60)
GOLD     = (255, 215, 0)
WHITE    = (240, 240, 240)
DIM      = (100, 100, 120)
PANEL_BG = (18, 18, 32)
HOVER_BG = (28, 28, 48)
SEL_BG   = (45, 18, 18)


class SelectorWindow(arcade.Window):

    def __init__(self):
        super().__init__(SEL_W, SEL_H, "F1 Race Selector", resizable=False)
        arcade.set_background_color(BG)

        self.stage          = "year"   # "year" or "race"
        self.selected_year  = None
        self.selected_round = None
        self.schedule       = []       # list of (round_num, name, date)
        self.hovered_idx    = -1
        self.scroll_offset  = 0
        self._result        = None
        self._loading       = False
        self._load_error    = ""

        # Year grid
        self._year_rects   = []        # (x, y, w, h, year)
        self._race_rects   = []        # (x, y, w, h, round_num)
        self._build_year_grid()

    # ── Layout builders ───────────────────────────────────────────────────────

    def _build_year_grid(self):
        self._year_rects = []
        cols = 4
        bw, bh = 160, 60
        gap    = 16
        total_w = cols * bw + (cols - 1) * gap
        sx = (SEL_W - total_w) // 2
        sy = SEL_H // 2 - 40

        for i, year in enumerate(AVAILABLE_YEARS):
            col = i % cols
            row = i // cols
            x = sx + col * (bw + gap)
            y = sy - row * (bh + gap)
            self._year_rects.append((x, y, bw, bh, year))

    def _build_race_list(self):
        self._race_rects = []
        row_h = 38
        pad   = 60
        for i, (rnd, name, date) in enumerate(self.schedule):
            y = SEL_H - pad - (i + 1) * row_h + self.scroll_offset
            self._race_rects.append((10, y, SEL_W - 20, row_h - 2, rnd))

    # ── Update ────────────────────────────────────────────────────────────────

    def on_update(self, dt):
        pass

    # ── Draw ──────────────────────────────────────────────────────────────────

    def on_draw(self):
        self.clear()
        self._draw_header()
        if self.stage == "year":
            self._draw_year_stage()
        elif self.stage == "race":
            self._draw_race_stage()

    def _draw_header(self):
        arcade.draw_lrbt_rectangle_filled(0, SEL_W, SEL_H - 70, SEL_H, (12, 12, 24))
        arcade.draw_line(0, SEL_H - 70, SEL_W, SEL_H - 70, (40, 40, 60), 1)
        arcade.draw_text(
            "🏎  F1  RACE  REPLAY  SELECTOR",
            SEL_W // 2, SEL_H - 35,
            color=GOLD, font_size=20, bold=True,
            anchor_x="center", anchor_y="center",
        )
        step_text = "STEP 1 — SELECT SEASON" if self.stage == "year" else f"STEP 2 — SELECT RACE  ({self.selected_year} SEASON)"
        arcade.draw_text(
            step_text, SEL_W // 2, SEL_H - 58,
            color=DIM, font_size=10,
            anchor_x="center", anchor_y="center",
        )

    def _draw_year_stage(self):
        for (x, y, bw, bh, year) in self._year_rects:
            mx, my = self._mouse_pos()
            is_hover = x <= mx <= x + bw and y <= my <= y + bh
            bg = SEL_BG if is_hover else PANEL_BG
            border = ACCENT if is_hover else (40, 40, 60)

            arcade.draw_lrbt_rectangle_filled(x, x + bw, y, y + bh, bg)
            arcade.draw_lrbt_rectangle_outline(x, x + bw, y, y + bh, border, 2)
            arcade.draw_text(
                str(year), x + bw // 2, y + bh // 2,
                color=ACCENT if is_hover else WHITE,
                font_size=18, bold=True,
                anchor_x="center", anchor_y="center",
            )

        arcade.draw_text(
            "Click a year to browse its race calendar",
            SEL_W // 2, 30,
            color=DIM, font_size=9,
            anchor_x="center", anchor_y="center",
        )

    def _draw_race_stage(self):
        if self._loading:
            arcade.draw_text(
                "Loading schedule …", SEL_W // 2, SEL_H // 2,
                color=GOLD, font_size=14, bold=True,
                anchor_x="center", anchor_y="center",
            )
            return

        if self._load_error:
            arcade.draw_text(
                f"Error: {self._load_error}", SEL_W // 2, SEL_H // 2,
                color=ACCENT, font_size=11,
                anchor_x="center", anchor_y="center",
            )
            return

        self._build_race_list()
        row_h = 38
        pad   = 70

        for i, ((x, y, w, h, rnd), (_, name, date)) in enumerate(
            zip(self._race_rects, self.schedule)
        ):
            mx, my = self._mouse_pos()
            is_hover = x <= mx <= x + w and y <= my <= y + h
            bg = HOVER_BG if is_hover else PANEL_BG

            # Only draw rows in view
            if y + h < 20 or y > SEL_H - pad:
                continue

            arcade.draw_lrbt_rectangle_filled(x, x + w, y, y + h, bg)
            arcade.draw_line(x, y, x + w, y, (30, 30, 50), 1)

            # Round badge
            arcade.draw_lrbt_rectangle_filled(x + 4, x + 36, y + 4, y + h - 4, (25, 25, 45))
            arcade.draw_text(
                f"R{rnd}", x + 20, y + h // 2,
                color=GOLD, font_size=9, bold=True,
                anchor_x="center", anchor_y="center",
            )

            arcade.draw_text(
                name, x + 44, y + h // 2 + 4,
                color=WHITE if is_hover else (200, 200, 210),
                font_size=11, bold=is_hover,
                anchor_x="left", anchor_y="center",
            )
            arcade.draw_text(
                date, x + 44, y + h // 2 - 10,
                color=DIM, font_size=8,
                anchor_x="left", anchor_y="center",
            )
            arcade.draw_text(
                "▶", x + w - 20, y + h // 2,
                color=ACCENT if is_hover else DIM, font_size=10,
                anchor_x="center", anchor_y="center",
            )

        # Back button
        arcade.draw_lrbt_rectangle_filled(10, 90, SEL_H - 68, SEL_H - 75 + 14, (25, 25, 40))
        arcade.draw_text(
            "← BACK", 50, SEL_H - 68 + 7,
            color=DIM, font_size=8,
            anchor_x="center", anchor_y="center",
        )
        arcade.draw_text(
            "Scroll to see more  |  Click race to load",
            SEL_W // 2, 15,
            color=DIM, font_size=8,
            anchor_x="center", anchor_y="center",
        )

    # ── Input ─────────────────────────────────────────────────────────────────

    def _mouse_pos(self):
        return getattr(self, "_mx", -1), getattr(self, "_my", -1)

    def on_mouse_motion(self, x, y, dx, dy):
        self._mx, self._my = x, y

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if self.stage == "race":
            row_h = 38
            max_scroll = max(0, len(self.schedule) * row_h - (SEL_H - 120))
            self.scroll_offset = max(-max_scroll, min(0, self.scroll_offset + scroll_y * row_h))

    def on_mouse_press(self, x, y, button, modifiers):
        if button != arcade.MOUSE_BUTTON_LEFT:
            return

        if self.stage == "year":
            for (bx, by, bw, bh, year) in self._year_rects:
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    self.selected_year = year
                    self._load_schedule(year)
                    return

        elif self.stage == "race":
            # Back button
            if 10 <= x <= 90 and SEL_H - 75 <= y <= SEL_H - 68 + 14:
                self.stage = "year"
                return

            self._build_race_list()
            for i, ((bx, by, bw, bh, rnd), _) in enumerate(
                zip(self._race_rects, self.schedule)
            ):
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    self.selected_round = rnd
                    self._result = (self.selected_year, rnd)
                    arcade.exit()
                    return

    def on_key_press(self, key, modifiers):
        if key == arcade.key.ESCAPE:
            if self.stage == "race":
                self.stage = "year"
            else:
                arcade.exit()

    # ── Schedule loading ──────────────────────────────────────────────────────

    def _load_schedule(self, year: int):
        self._loading = True
        self._load_error = ""
        self.stage = "race"
        self.scroll_offset = 0
        try:
            config.YEAR = year
            data_loader.enable_cache()
            sched = fastf1.get_event_schedule(year, include_testing=False)
            self.schedule = [
                (int(row["RoundNumber"]), row["EventName"], str(row["EventDate"])[:10])
                for _, row in sched.iterrows()
            ]
        except Exception as e:
            self._load_error = str(e)
        finally:
            self._loading = False


def pick_race() -> tuple[int, int] | None:
    """
    Open the selector window.
    Returns (year, round_number) or None if cancelled.
    """
    win = SelectorWindow()
    arcade.run()
    result = win._result
    if result:
        config.YEAR = result[0]
    return result
