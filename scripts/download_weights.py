#!/usr/bin/env python3
"""Download the five released model weights into checkpoints/standard/ and verify their sha256.

The weights (about 85 MB each) are attached to a GitHub release of this repository, not stored in git.
    python scripts/download_weights.py            # download everything that is missing
    python scripts/download_weights.py --force    # re-download
Uses only the Python standard library.
"""
import argparse, hashlib, sys, urllib.request
from pathlib import Path

REPO = "benKarpol/diabetic-retinopathy-lesion-segmentation"
TAG = "v1.0.0"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "checkpoints" / "standard"


def expected_hashes():
    out = {}
    for line in (ROOT / "checkpoints" / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            out[Path(name).name] = digest
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="download again even if the file exists and is valid")
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, digest in expected_hashes().items():
        target = DEST / name
        if target.exists() and not args.force and sha256(target) == digest:
            print(f"ok       {name} (already present)")
            continue
        url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
        print(f"download {name} <- {url}")
        tmp = target.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as exc:  # network / 404
            print(f"  FAILED: {exc}")
            ok = False
            continue
        if sha256(tmp) != digest:
            print("  FAILED: sha256 mismatch, file discarded")
            tmp.unlink()
            ok = False
            continue
        tmp.replace(target)
        print("  verified")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
