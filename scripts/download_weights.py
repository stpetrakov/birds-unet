"""Fetch the published model and verify its SHA-256 before making it available."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def download(manifest_path, output):
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = spec["sha256"]
    if output.is_file():
        with output.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() == digest:
                print(f"Verified {output}")
                return
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        request = Request(spec["url"], headers={"User-Agent": "birds-unet-model-downloader"})
        with urlopen(request, timeout=120) as response:
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
                tmp = Path(handle.name)
                received = hashlib.sha256()
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    received.update(block)
                    handle.write(block)
        if received.hexdigest() != digest or tmp.stat().st_size != spec["bytes"]:
            raise ValueError("Downloaded weights differ from the published checksum or size")
        os.replace(tmp, output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(f"Downloaded and verified {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "weights/submission.json")
    parser.add_argument("--output", type=Path, default=ROOT / "weights/submission.pt")
    args = parser.parse_args()
    download(args.manifest, args.output)
