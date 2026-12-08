"""Download the BDD100K validation split (10,000 images + labels) from Hugging Face.

Source: https://huggingface.co/datasets/dronefreak/BDD100K (the link in our proposal).
Only the validation split is downloaded. Files that already exist are skipped,
so the script can be stopped and started again.

Usage:
    python download_bdd100k_val.py <output_dir>

Output:
    <output_dir>/images/<name>.jpg          the 1280x720 images
    <output_dir>/metadata_shard_XXX.jsonl   one row per image with its boxes
"""
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

REPO = "dronefreak/BDD100K"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
VAL_DIR = "data/images_100k/100k/val"
WORKERS = 8

session = requests.Session()
pause_lock = threading.Lock()
pause_until = 0.0


def wait_if_paused():
    while True:
        with pause_lock:
            left = pause_until - time.time()
        if left <= 0:
            return
        time.sleep(min(left, 5))


def note_rate_limit(resp):
    """The server said 'too many requests': make every thread wait."""
    global pause_until
    wait = 60.0
    m = re.search(r"t=(\d+)", resp.headers.get("ratelimit", ""))
    if m:
        wait = float(m.group(1)) + 2
    elif resp.headers.get("retry-after", "").isdigit():
        wait = float(resp.headers["retry-after"]) + 2
    with pause_lock:
        new_until = time.time() + wait
        if new_until > pause_until:
            pause_until = new_until
            print(f"  rate limited, waiting {wait:.0f} s", flush=True)


def get(url, **kw):
    last = "rate limited"
    for attempt in range(12):
        wait_if_paused()
        try:
            resp = session.get(url, timeout=60, **kw)
        except requests.RequestException as e:
            time.sleep(2 + 2 * attempt)
            last = e
            continue
        if resp.status_code == 429:
            note_rate_limit(resp)
            continue
        if resp.status_code >= 500:
            time.sleep(2 + 2 * attempt)
            last = RuntimeError(f"HTTP {resp.status_code}")
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError(f"gave up on {url}: {last}")


def list_dir(path):
    """List one folder of the dataset repo (follows the 'next page' links)."""
    out = []
    url = API + path + "?limit=1000"
    while url:
        resp = get(url)
        out.extend(resp.json())
        url = resp.links.get("next", {}).get("url")
    return out


def download(entry, dest):
    if dest.exists() and dest.stat().st_size == entry["size"]:
        return "skip"
    resp = get(RESOLVE + entry["path"])
    data = resp.content
    if len(data) != entry["size"]:
        raise RuntimeError(f"size mismatch for {entry['path']}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return "ok"


def main():
    out = Path(sys.argv[1])
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    shards = [e["path"] for e in list_dir(VAL_DIR) if e["type"] == "directory"]
    print("shards:", shards, flush=True)

    jobs = []
    for shard in sorted(shards):
        for e in list_dir(shard):
            if e["type"] != "file":
                continue
            name = e["path"].rsplit("/", 1)[1]
            if name.endswith(".jpg"):
                jobs.append((e, img_dir / name))
            elif name == "metadata.jsonl":
                jobs.append((e, out / f"metadata_{shard.rsplit('/', 1)[1]}.jsonl"))
    total_mb = sum(e["size"] for e, _ in jobs) / 1e6
    print(f"{len(jobs)} files, {total_mb:.0f} MB", flush=True)

    done = skipped = 0
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(download, e, d): e for e, d in jobs}
        for fut in as_completed(futures):
            try:
                if fut.result() == "skip":
                    skipped += 1
            except Exception as ex:  # keep going, report at the end
                failed.append((futures[fut]["path"], str(ex)))
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)}  ({skipped} already there, {len(failed)} failed, "
                      f"{time.time() - t0:.0f} s)", flush=True)

    for path, err in failed[:20]:
        print("FAILED", path, err, flush=True)
    print("DONE" if not failed else f"DONE WITH {len(failed)} FAILURES", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
