"""
animator.py — Renders the F1 race replay animation using matplotlib.

Usage (from Python):
    from animator import RaceAnimator
    anim = RaceAnimator(session)
    anim.show()                    # interactive window
    anim.save("bahrain_2026.mp4")  # export video
"""

import datetime
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import numpy as np
import fastf1

import config
import data_loader
import track_map


class RaceAnimator:
    """
    Builds and displays (or saves) a frame-by-frame race position replay.
    """

    def __init__(
        self,
        session: fastf1.core.Session,
        frame_step: float = config.FRAME_STEP_S,
        fps: int = config.FPS,
    ):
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
        self.bounds = track_map.get_track_bounds(self.track_xy)

        self._fig = None
        self._anim = None

    # ── Setup ────────────────────────────────────────────────────────────────

    def _build_figure(self):
        """Initialise figure, track background, car markers, legend, timer."""
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(14, 10))
        fig.patch.set_facecolor("#0F0F0F")
        ax.set_facecolor("#0F0F0F")

        event_name = self.session.event["EventName"]
        fig.suptitle(
            f"{config.YEAR} {event_name} — Race Replay",
            color="white",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )

        # Track outline
        if len(self.track_xy) > 0:
            ax.plot(
                self.track_xy[:, 0],
                self.track_xy[:, 1],
                color="#2A2A2A",
                linewidth=12,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=1,
            )
            ax.plot(
                self.track_xy[:, 0],
                self.track_xy[:, 1],
                color="#444444",
                linewidth=6,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=2,
            )

        # Corner numbers
        for corner in self.corners:
            ax.text(
                corner["x"], corner["y"],
                str(corner["number"]) + corner["letter"],
                color="#666666",
                fontsize=6,
                ha="center", va="center",
                zorder=3,
            )

        # Axis limits
        x_min, x_max, y_min, y_max = self.bounds
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.axis("off")

        # ── Car markers ──────────────────────────────────────────────────────
        scatters  = {}   # driver_num -> scatter
        labels    = {}   # driver_num -> text

        drivers_on_track = [
            d for d in self.positions if d in self.meta
        ]

        for drv in drivers_on_track:
            color = self.meta[drv]["color"]
            abbr  = self.meta[drv]["abbr"]

            sc = ax.scatter(
                [], [],
                s=config.CAR_MARKER_SIZE ** 2,
                color=color,
                zorder=10,
                edgecolors="white",
                linewidths=0.5,
            )
            txt = ax.text(
                0, 0, abbr,
                color="white",
                fontsize=6,
                fontweight="bold",
                ha="center", va="bottom",
                zorder=11,
            )
            scatters[drv] = sc
            labels[drv]   = txt

        # ── Legend ───────────────────────────────────────────────────────────
        legend_handles = [
            mpatches.Patch(
                color=self.meta[d]["color"],
                label=f"{self.meta[d]['abbr']} — {self.meta[d]['team']}",
            )
            for d in drivers_on_track
        ]
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            fontsize=6,
            framealpha=0.2,
            facecolor="#111111",
            edgecolor="#333333",
            labelcolor="white",
            ncol=2,
        )

        # ── Timer text ───────────────────────────────────────────────────────
        timer_text = ax.text(
            0.99, 0.99,
            "",
            transform=ax.transAxes,
            color="white",
            fontsize=12,
            fontweight="bold",
            ha="right", va="top",
        )

        return fig, ax, scatters, labels, timer_text

    # ── Animation ────────────────────────────────────────────────────────────

    def _make_animation(self):
        fig, ax, scatters, labels, timer_text = self._build_figure()

        n_frames = len(self.time_axis)
        drivers  = list(scatters.keys())

        def _update(frame_idx: int):
            t = self.time_axis[frame_idx]

            for drv in drivers:
                xy = self.positions[drv][frame_idx]
                if np.isnan(xy[0]):
                    scatters[drv].set_offsets([[np.nan, np.nan]])
                    labels[drv].set_visible(False)
                else:
                    scatters[drv].set_offsets([xy])
                    labels[drv].set_position((xy[0], xy[1]))
                    labels[drv].set_visible(True)

            # Timer
            elapsed = str(datetime.timedelta(seconds=int(t)))
            timer_text.set_text(elapsed)

            return list(scatters.values()) + list(labels.values()) + [timer_text]

        anim = animation.FuncAnimation(
            fig,
            _update,
            frames=n_frames,
            interval=1000 / self.fps,
            blit=True,
        )
        return fig, anim

    # ── Public API ───────────────────────────────────────────────────────────

    def show(self):
        """Open interactive matplotlib window."""
        self._fig, self._anim = self._make_animation()
        plt.tight_layout()
        plt.show()

    def save(self, path: str, dpi: int = 150):
        """
        Export animation to a file.

        Args:
            path: Output path, e.g. 'replay.mp4' or 'replay.gif'
            dpi:  Render resolution.
        """
        self._fig, self._anim = self._make_animation()
        writer = (
            animation.PillowWriter(fps=self.fps)
            if path.endswith(".gif")
            else animation.FFMpegWriter(fps=self.fps, bitrate=3000)
        )
        print(f"[animator] Saving to {path} …")
        self._anim.save(path, writer=writer, dpi=dpi)
        print(f"[animator] Done — {path}")
