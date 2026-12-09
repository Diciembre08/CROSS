import sys
from pathlib import Path

import numpy as np
import torch

_BEATS_DIR = Path(__file__).resolve().parent
if str(_BEATS_DIR) not in sys.path:
    sys.path.insert(0, str(_BEATS_DIR))

from BEATs import BEATs, BEATsConfig


class BEATsExtractor:
    def __init__(self, checkpoint, device="cuda"):
        self.device = torch.device(device) if isinstance(device, str) else device
        ckpt = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.cfg = BEATsConfig(ckpt.get("cfg", {}))
        self.model = BEATs(self.cfg)
        self.model.load_state_dict(ckpt["model"], strict=False)
        self.model.eval()
        self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def extract(self, waveform):
        wav = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0).to(self.device)
        tokens, _ = self.model.extract_features(wav)
        if tokens.dim() == 3:
            tokens = tokens.squeeze(0)
        return tokens.cpu().numpy()
