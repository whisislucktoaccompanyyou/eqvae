"""Download a seeded, fixed-size subset of public Open Images training images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
from time import sleep
from urllib.request import Request, urlopen

from PIL import Image

BUCKET = "https://open-images-dataset.s3.amazonaws.com"
INDEX = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
INDEX_BYTES = 638_407_721
WINDOW_BYTES = 128 * 1024
SEED = 42
ROW = re.compile(rb"^([0-9a-f]{16}),train,")


def fetch(url, headers=None, start=None):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers or {}), timeout=15) as response:
                if start is not None and not (response.status == 206 and
                        response.headers.get("Content-Range", "").startswith(f"bytes {start}-")):
                    raise OSError(f"Wrong byte range for {url}")
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            sleep(0.5 * (attempt + 1))


def read_window(window):
    start = window * WINDOW_BYTES
    end = start + WINDOW_BYTES - 1
    data = fetch(f"{INDEX}?figure5-window={window}", {"Range": f"bytes={start}-{end}"}, start)
    ids = (ROW.match(line) for line in data.split(b"\n")[1:-1])
    return [f"train/{match[1].decode()}.jpg" for match in ids if match]


def download(key, directory):
    destination = directory / Path(key).name
    if destination.is_file():
        return key
    try:
        raw = fetch(f"{BUCKET}/{key}")
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if min(image.size) < 64:
                return None
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(raw)
        temporary.replace(destination)
        return key
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=10_000)
    args = parser.parse_args()
    output = args.output
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest = output / "openimages.json"
    if manifest.is_file():
        existing = json.loads(manifest.read_text())
        if len(existing["keys"]) != args.count:
            raise RuntimeError("The requested size differs from the saved subset")
        if not all((images / Path(key).name).is_file() for key in existing["keys"]):
            raise RuntimeError("The saved subset is missing downloaded images")
        print(f"Open Images subset ready: {args.count:,} images")
        return

    rng = random.Random(SEED)
    windows = rng.sample(range(INDEX_BYTES // WINDOW_BYTES), 120)
    candidates = output / "openimages_candidates.json"
    if candidates.is_file():
        keys = json.loads(candidates.read_text())
    else:
        with ThreadPoolExecutor(max_workers=20) as pool:
            keys = list(dict.fromkeys(key for group in pool.map(read_window, windows) for key in group))
        rng.shuffle(keys)
        candidates.write_text(json.dumps(keys))
    print(f"Selected {len(keys):,} candidate objects from the boxable training split")
    chosen = []
    offset = 0
    with ThreadPoolExecutor(max_workers=48) as pool:
        while len(chosen) < args.count:
            group = keys[offset:offset + min(240, args.count - len(chosen))]
            if not group:
                raise RuntimeError(f"Downloaded only {len(chosen):,} valid images")
            offset += len(group)
            chosen.extend(key for key in pool.map(lambda key: download(key, images), group) if key)
            print(f"Open Images {len(chosen):,}/{args.count:,}")
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps({"source": BUCKET, "index": INDEX, "seed": SEED, "keys": chosen},
                                    indent=2) + "\n")
    temporary.replace(manifest)


if __name__ == "__main__":
    main()
