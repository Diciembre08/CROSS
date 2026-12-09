import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from beats.extractor import BEATsExtractor
from lib.io_utils import load_grbas_labels

TEXT_FILES = [f"text{i}.wav" for i in range(1, 7)]
SUFFIX = re.compile(r"(?i)[\s._]*e?nss$")


def record_id(name):
    return SUFFIX.sub("", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--labels-dir", default="data/labels")
    ap.add_argument("--out", default="data/embeddings/layer12_text_frame_embeddings.npz")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import librosa

    audio_dir = Path(args.audio_dir)
    valid = set(load_grbas_labels(args.labels_dir)["record_id"].astype(str))
    dirs = {record_id(d.name): d for d in sorted(audio_dir.iterdir()) if d.is_dir()}
    dirs = {k: v for k, v in dirs.items() if k in valid}

    extractor = BEATsExtractor(args.checkpoint, device=args.device)
    out = {}
    t0 = time.time()

    for i, (rid, d) in enumerate(sorted(dirs.items()), 1):
        utts = []
        for name in TEXT_FILES:
            path = d / name
            if not path.exists():
                utts.append(None)
                continue
            wav, _ = librosa.load(str(path), sr=16000)
            utts.append(extractor.extract(wav).astype(np.float16))
        out[rid] = np.array(utts, dtype=object)
        if i % 50 == 0:
            print(f"{i}/{len(dirs)}  {time.time() - t0:.0f}s", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"saved {len(out)} records -> {args.out}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
