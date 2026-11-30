"""Recorded episodes, replayed for export: a collection made by collect.py with --park_reset, replayed from its
recorded commands (and DART noise drawn again from each seed) exactly as rerender.py --from_actions does, its states
checked bit for bit at every frame."""

import json
from pathlib import Path

import numpy as np

from .export import export_episode, scene_meshes


class Source:
    def __init__(self, src):
        from ..rerender import Replayer

        self.src = Path(src)
        self.info = json.loads((self.src / "meta" / "info.json").read_text())
        assert self.info.get("park_reset") and not self.info.get("hold_steps"), "needs a --park_reset collection"
        assert not self.info.get("rerender"), "export from the source collection, not a re-rendered set"
        self.entries = [json.loads(x) for x in (self.src / "meta" / "episodes.jsonl").read_text().splitlines()]
        self.replayer = Replayer(self.info)
        self.sigma = float(self.info.get("action_noise") or 0.0)
        self.quiet = float(self.info.get("action_noise_quiet_cm") or 0.0) / 100
        self.tail = int(self.info.get("tail_steps", 0))

    @property
    def env(self):
        return self.replayer.env

    def meshes(self):
        return scene_meshes(self.env.model)

    def table(self, index):
        from ..rerender import recorded_columns

        return recorded_columns(self.src / "data" / "chunk-000" / f"episode_{index:06d}.parquet")

    def export(self, index, on_frame=None):
        """Episode `index` of the collection: (entry, arrays of its frames, recorded table). `on_frame(t)` is called
        with the simulator at frame t (the alignment check renders MuJoCo's own images there)."""
        from ..collect import ActionNoise

        entry = self.entries[index]
        assert entry["episode_index"] == index
        table = self.table(index)
        states = np.array(table["state"].to_pylist(), dtype=np.float32)
        actions = np.array(table["action"].to_pylist(), dtype=np.float32)
        noise = ActionNoise(entry["seed"], self.sigma, self.quiet) if self.sigma > 0 else None
        arrays = export_episode(self.replayer, entry["seed"], states, actions, noise, self.tail, on_frame=on_frame)
        return entry, arrays, table
