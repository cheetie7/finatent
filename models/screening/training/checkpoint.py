"""Atomically persist model and optimizer state for best and last epochs."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


class CheckpointManager:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, filename, state):
        with NamedTemporaryFile(dir=self.directory, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(state, temporary)
            os.replace(temporary, self.directory / filename)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, filename, model, optimizer=None, device="cpu"):
        state = torch.load(self.directory / filename, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        return state
