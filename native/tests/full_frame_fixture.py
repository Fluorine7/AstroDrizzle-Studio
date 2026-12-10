"""Create a deterministic full-sensor synthetic Bayer SER for the lunar parity benchmark."""
import argparse
import struct
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, default=3552)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    if args.side < 32 or args.side % 2 or args.frames < 1:
        parser.error("side must be even and at least 32, frame count must be positive")
    noise = np.random.default_rng(837)
    y, x = np.ogrid[:args.side, :args.side]
    y, x = y.astype(np.float32), x.astype(np.float32)
    with args.output.open("xb") as stream:
        stream.write(struct.pack("<14s7I136x", b"LUCAM-RECORDER", 0, 8, 0, args.side, args.side, 16, args.frames))
        for k in range(args.frames):
            # Subpixel drift and spatial texture; each exposure is sampled on the same CFA.
            sx, sy = x - 0.67*k, y + 0.39*k
            image = (17000 + 3200*np.sin(sx/54.2 + sy/76.1) + 1900*np.sin(sx/18.8 - sy/50.2)
                     + 1500*np.cos(sx/11.4 + sy/23.8)
                     + 950*np.sin(sx/5.2 + sy/16.1)*np.cos(sy/10.3 - sx/13.4)).astype(np.float32)
            image += noise.integers(0, 64, size=image.shape, dtype=np.uint16)
            image[::2, ::2] *= 0.94
            image[1::2, 1::2] *= 0.82
            image.astype("<u2").tofile(stream)


if __name__ == "__main__":
    main()
