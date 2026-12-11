#!/usr/bin/env python3
"""Download the Diffusion Policy RoboMimic image datasets used for the paper's downstream results.

The Diffusion Policy release ships all tasks in one 85 GB zip (robomimic_image.zip). This script
reads the zip's directory over HTTP range requests and extracts only the requested members, e.g.
<task>/ph/image.hdf5 for Can (2.0 GB), Square (2.6 GB) and Tool Hang (66.5 GB). Files are used as-is.

Example:
    python scripts/download_dp_datasets.py --tasks can square tool_hang --out data/robomimic/datasets
"""
import argparse
import io
import os
import shutil
import urllib.request
import zipfile

URL = "https://diffusion-policy.cs.columbia.edu/data/training/robomimic_image.zip"


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        data = urllib.request.urlopen(req).read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["can", "square", "tool_hang"])
    p.add_argument("--dataset-type", default="ph")
    p.add_argument("--file", default="image.hdf5", help="image.hdf5 (delta actions) or image_abs.hdf5")
    p.add_argument("--out", default="data/robomimic/datasets")
    args = p.parse_args()

    archive = zipfile.ZipFile(io.BufferedReader(_HTTPRangeFile(URL), buffer_size=16 << 20))
    for task in args.tasks:
        rel = f"{task}/{args.dataset_type}/{args.file}"
        dst = os.path.join(args.out, rel)
        if os.path.exists(dst):
            print(f"exists, skipping: {dst}")
            continue
        info = archive.getinfo(f"robomimic/datasets/{rel}")
        print(f"downloading {rel} ({info.file_size / 1e9:.1f} GB) -> {dst}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with archive.open(info) as src, open(dst + ".part", "wb") as f:
            shutil.copyfileobj(src, f, length=16 << 20)
        os.replace(dst + ".part", dst)


if __name__ == "__main__":
    main()
