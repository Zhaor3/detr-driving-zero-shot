"""Download the KITTI 2D object validation images and their labels.

Usage:
    python download_kitti_val.py <val.txt> <out_dir>

<val.txt> has one image ID per line (000001, 000002, ...). The team uses the usual
3,769-image validation list.

KITTI's left color images come as one 12 GB zip (training and test images together).
This script does not download the whole file. It reads the zip's table of contents from
the server and then asks only for the bytes of the images in val.txt (about 3 GB).
The labels are a small zip (5 MB) and are downloaded whole.

It writes:
    <out_dir>/training/image_2/000001.png ...
    <out_dir>/training/label_2/000001.txt ...

Files that are already there are skipped, so it can be run again after a break.
"""
import io
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
IMAGE_ZIP = BASE + "data_object_image_2.zip"
LABEL_ZIP = BASE + "data_object_label_2.zip"
WORKERS = 12
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


def fetch(url, start, end):
    """Bytes [start, end) of the file at url."""
    last = ""
    for attempt in range(6):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == end - start:
                return r.content
            last = f"HTTP {r.status_code}, {len(r.content)} of {end - start} bytes"
        except requests.RequestException as e:
            last = repr(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"could not read bytes {start}-{end} of {url}: {last}")


class RemoteFile(io.RawIOBase):
    """Just enough of a file for zipfile to read the table of contents of a remote zip."""

    def __init__(self, url, tail=8 << 20):
        r = session().head(url, timeout=60)
        r.raise_for_status()
        self.url, self.size, self.pos = url, int(r.headers["Content-Length"]), 0
        self.buf_start = max(0, self.size - tail)       # the table of contents is at the end
        self.buf = fetch(url, self.buf_start, self.size)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            self.buf_start = self.pos
            self.buf = fetch(self.url, self.pos, min(self.size, max(end, self.pos + (1 << 20))))
        out = self.buf[self.pos - self.buf_start:end - self.buf_start]
        self.pos = end
        return out


def get_member(url, total_size, info, dest):
    """Download one file of the remote zip and write it to dest."""
    if dest.is_file() and dest.stat().st_size == info.file_size:
        return 0
    start = info.header_offset
    guess = 30 + len(info.filename.encode()) + 256 + info.compress_size
    raw = fetch(url, start, min(total_size, start + guess))
    if raw[:4] != b"PK\x03\x04":
        raise RuntimeError(f"unexpected data for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    data_start = 30 + name_len + extra_len
    if data_start + info.compress_size > len(raw):
        raw += fetch(url, start + len(raw), start + data_start + info.compress_size)
    data = raw[data_start:data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(data)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError(f"unknown compression in {info.filename}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise RuntimeError(f"checksum failed for {info.filename}")
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return len(raw)


def main():
    ids = [l.strip() for l in Path(sys.argv[1]).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    out = Path(sys.argv[2])
    image_dir, label_dir = out / "training" / "image_2", out / "training" / "label_2"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # labels: small zip, downloaded whole
    r = session().get(LABEL_ZIP, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for i in ids:
            (label_dir / f"{i}.txt").write_bytes(z.read(f"training/label_2/{i}.txt"))
    print(f"labels: {len(ids)} files written ({len(r.content) / 1e6:.1f} MB downloaded)", flush=True)

    # images: read the table of contents, then only the files we need
    remote = RemoteFile(IMAGE_ZIP)
    with zipfile.ZipFile(remote) as z:
        infos = {i: z.getinfo(f"training/image_2/{i}.png") for i in ids}
        print(f"image zip: {remote.size / 1e9:.2f} GB on the server, {len(z.namelist())} entries; "
              f"taking {len(ids)} images, {sum(x.compress_size for x in infos.values()) / 1e9:.2f} GB", flush=True)

    done = got = failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(get_member, IMAGE_ZIP, remote.size, info, image_dir / f"{i}.png"): i
                for i, info in infos.items()}
        for job in as_completed(jobs):
            try:
                got += job.result()
            except Exception as e:                       # keep going, report at the end
                failed += 1
                print(f"FAILED {jobs[job]}: {e}", flush=True)
            done += 1
            if done % 250 == 0 or done == len(jobs):
                dt = time.time() - t0
                print(f"images: {done}/{len(jobs)}  {got / 1e9:.2f} GB  {dt:.0f} s  "
                      f"({got / 1e6 / max(dt, 1):.1f} MB/s)", flush=True)

    have = sum((image_dir / f"{i}.png").is_file() for i in ids)
    print(f"done: {have} of {len(ids)} images in {image_dir}, {failed} failed, {time.time() - t0:.0f} s")
    sys.exit(1 if failed or have != len(ids) else 0)


if __name__ == "__main__":
    main()
