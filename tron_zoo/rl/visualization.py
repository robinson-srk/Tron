from __future__ import annotations

import numpy as np


def obs_to_rgb(obs: np.ndarray) -> np.ndarray | None:
    if obs is None:
        return None
    arr = np.asarray(obs)
    if arr.ndim == 2:
        rgb = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        height, width, channels = arr.shape
        if channels >= 3 and channels % 3 == 0:
            start = channels - 3
            rgb = arr[:, :, start:start + 3]
        elif channels >= 3:
            rgb = arr[:, :, :3]
        elif channels == 1:
            rgb = np.repeat(arr[:, :, :1], 3, axis=2)
        else:
            rgb = np.zeros((height, width, 3), dtype=arr.dtype)
    else:
        return None

    if rgb.dtype != np.uint8:
        max_val = float(np.nanmax(rgb)) if rgb.size > 0 else 0.0
        if max_val <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


class ObservationViewer:
    def __init__(self, agent_ids: list[str], scale: int) -> None:
        try:
            import tkinter as tk
            from PIL import Image, ImageTk
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Observation viewer unavailable: {exc}") from exc

        self._tk = tk
        self._Image = Image
        self._ImageTk = ImageTk
        self._scale = max(1, int(scale))
        self._root = tk.Tk()
        self._root.title("Tron observations")
        self._labels: dict[str, tk.Label] = {}
        self._photos: dict[str, ImageTk.PhotoImage] = {}

        for col, agent_id in enumerate(agent_ids):
            frame = tk.Frame(self._root)
            frame.grid(row=0, column=col, padx=6, pady=6)
            title = tk.Label(frame, text=agent_id)
            title.pack()
            label = tk.Label(frame)
            label.pack()
            self._labels[agent_id] = label

        self._root.protocol("WM_DELETE_WINDOW", self.close)
        self._root.update_idletasks()
        self._root.update()

    def update(self, observations: dict[str, np.ndarray]) -> bool:
        if not self._root.winfo_exists():
            return False
        try:
            for agent_id, obs in observations.items():
                label = self._labels.get(agent_id)
                if label is None:
                    continue
                rgb = obs_to_rgb(obs)
                if rgb is None:
                    continue
                image = self._Image.fromarray(rgb)
                if self._scale != 1:
                    image = image.resize(
                        (image.width * self._scale, image.height * self._scale),
                        resample=self._Image.NEAREST,
                    )
                photo = self._ImageTk.PhotoImage(image)
                label.configure(image=photo)
                self._photos[agent_id] = photo
            self._root.update_idletasks()
            self._root.update()
        except self._tk.TclError:
            return False
        return True

    def close(self) -> None:
        try:
            if self._root.winfo_exists():
                self._root.destroy()
        except Exception:
            pass
