#!/usr/bin/env python3
# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Download and verify the raw dataset archive from Zenodo into data/raw/.

    download_data.py [--dest DIR] [--keep-archive]
    download_data.py --unpack ARCHIVE [--dest DIR]
    download_data.py --verify-only [--dest DIR]

Downloads the archive from Zenodo, checks it against the MD5 checksum reported
by Zenodo, unpacks it into DIR (default: data/raw), and checks the unpacked
files against DIR/SHA256SUMS.

Using this script is optional: gen_dataset.py and run.py prepare are completely
offline and read USA-road-d.<region>.co (or .co.gz) and
USA_rw_pois/USA_<kind>.co from data/raw/ directly.
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.error
import urllib.request

ZENODO_RECORD_ID = "24616046"
ARCHIVE_NAME = "gpu_rknn_exp_data.tar.gz"
ARCHIVE_MD5 = "373547cc20bd308621d83ba67ede2572"
ZENODO_FILE_URL = "https://zenodo.org/records/{}/files/{}?download=1"
ZENODO_API = "https://zenodo.org/api/records/{}"
CHUNK_SIZE = 1 << 20


def digest_file(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(sums_path):
    """-> [(expected_hex, rel_path)] from a sha256sum-format file."""
    entries = []
    with open(sums_path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise SystemExit(f"{sums_path}:{lineno}: malformed SHA256SUMS line")
            rel = parts[1].lstrip("*").strip()
            entries.append((parts[0].lower(), rel))
    return entries


def verify_sha256sums(dest, quiet=False):
    """Check every entry in dest/SHA256SUMS. -> True if all match."""
    sums_path = os.path.join(dest, "SHA256SUMS")
    if not os.path.exists(sums_path):
        if not quiet:
            raise SystemExit(f"missing {sums_path}")
        return False
    entries = parse_sha256sums(sums_path)
    if not entries:
        raise SystemExit(f"{sums_path} contains no checksums")
    ok = True
    for expected, rel in entries:
        target = os.path.join(dest, rel)
        if not os.path.exists(target):
            if not quiet:
                print(f"MISSING {rel}", file=sys.stderr)
            ok = False
            continue
        got = digest_file(target, "sha256")
        if got != expected:
            if not quiet:
                print(f"FAIL    {rel} (expected {expected}, got {got})", file=sys.stderr)
            ok = False
        elif not quiet:
            print(f"ok      {rel}")
    return ok


def safe_extract(archive_path, dest):
    """Extract a tar archive into dest, refusing paths that escape dest."""
    dest_real = os.path.realpath(dest)
    with tarfile.open(archive_path, "r:*") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(dest, filter="data")
            return
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise SystemExit(f"{archive_path}: refusing link entry {member.name}")
            target = os.path.realpath(os.path.join(dest_real, member.name))
            if target != dest_real and not target.startswith(dest_real + os.sep):
                raise SystemExit(f"{archive_path}: refusing unsafe path {member.name}")
        tf.extractall(dest)


def fetch_zenodo_entry(record_id, archive_name):
    """-> (download_url, expected_md5_or_None, expected_size) from Zenodo API."""
    url = ZENODO_API.format(record_id)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "gpu-rknn-exp/download_data"})
    try:
        with urllib.request.urlopen(req) as resp:
            record = json.load(resp)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Zenodo API request failed for record {record_id}: HTTP {e.code}") from None
    except urllib.error.URLError as e:
        raise SystemExit(f"Zenodo API request failed for record {record_id}: {e.reason}") from None

    files = record.get("files") or []
    entry = next((f for f in files if f.get("key") == archive_name), None)
    if entry is None:
        names = ", ".join(f.get("key", "?") for f in files) or "(none)"
        raise SystemExit(f"Zenodo record {record_id} has no file named {archive_name}; available: {names}")

    links = entry.get("links") or {}
    download_url = links.get("self") or links.get("content") or (
        f"https://zenodo.org/records/{record_id}/files/{archive_name}?download=1"
    )
    checksum = entry.get("checksum", "")
    md5 = checksum.removeprefix("md5:").lower() if checksum.startswith("md5:") else None
    return download_url, md5, entry.get("size")


def download_file(url, dst, expected_size=None):
    """Download url to dst via a .part temp file, printing MB progress."""
    part = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "gpu-rknn-exp/download_data"})
    done = 0
    with urllib.request.urlopen(req) as resp, open(part, "wb") as out:
        total = expected_size or (int(resp.headers["Content-Length"]) if resp.headers.get("Content-Length") else None)
        while chunk := resp.read(CHUNK_SIZE):
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100.0 * done / total
                print(f"\rdownloading {os.path.basename(dst)}: {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)",
                      end="", file=sys.stderr, flush=True)
            else:
                print(f"\rdownloading {os.path.basename(dst)}: {done / 1e6:.1f} MB",
                      end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    os.replace(part, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="data/raw", help="directory for raw files (default: data/raw)")
    ap.add_argument("--record", default=ZENODO_RECORD_ID, help="Zenodo record ID (default: script constant)")
    ap.add_argument("--archive", default=ARCHIVE_NAME, help="archive filename on Zenodo")
    ap.add_argument("--unpack", metavar="ARCHIVE", help="unpack and verify a local archive without downloading")
    ap.add_argument("--verify-only", action="store_true", help="only verify existing files against SHA256SUMS")
    ap.add_argument("--keep-archive", action="store_true", help="keep the downloaded archive after unpacking")
    args = ap.parse_args()

    if args.verify_only:
        if not verify_sha256sums(args.dest):
            raise SystemExit("SHA256 verification failed")
        print(f"all files in {args.dest}/ match SHA256SUMS")
        return

    os.makedirs(args.dest, exist_ok=True)

    if args.unpack:
        archive_path = args.unpack
        if not os.path.exists(archive_path):
            raise SystemExit(f"archive not found: {archive_path}")
        print(f"unpacking {archive_path} into {args.dest}/")
        safe_extract(archive_path, args.dest)
        if os.path.exists(os.path.join(args.dest, "SHA256SUMS")):
            if not verify_sha256sums(args.dest):
                raise SystemExit("SHA256 verification failed after unpacking")
        return

    if verify_sha256sums(args.dest, quiet=True):
        print(f"raw files in {args.dest}/ already exist and match SHA256SUMS")
        return

    if not args.record:
        raise SystemExit("Zenodo record ID is empty; pass --record <ID>")

    if args.record == ZENODO_RECORD_ID and args.archive == ARCHIVE_NAME and ARCHIVE_MD5:
        download_url = ZENODO_FILE_URL.format(args.record, args.archive)
        expected_md5, expected_size = ARCHIVE_MD5, None
    else:
        download_url, expected_md5, expected_size = fetch_zenodo_entry(args.record, args.archive)
    archive_path = os.path.join(args.dest, args.archive)

    need_download = True
    if os.path.exists(archive_path):
        if expected_md5 is None or digest_file(archive_path, "md5") == expected_md5:
            print(f"reusing verified {archive_path}")
            need_download = False
        else:
            print(f"existing {archive_path} failed MD5 check; re-downloading", file=sys.stderr)

    if need_download:
        download_file(download_url, archive_path, expected_size)
        if expected_md5 is not None:
            got_md5 = digest_file(archive_path, "md5")
            if got_md5 != expected_md5:
                raise SystemExit(f"MD5 mismatch for {archive_path}: expected {expected_md5}, got {got_md5}")
            print(f"ok      {args.archive} (md5)")

    print(f"unpacking {archive_path} into {args.dest}/")
    safe_extract(archive_path, args.dest)

    if os.path.exists(os.path.join(args.dest, "SHA256SUMS")):
        if not verify_sha256sums(args.dest):
            raise SystemExit("SHA256 verification failed after unpacking")

    if not args.keep_archive:
        os.remove(archive_path)
    print(f"ready: {args.dest}/")


if __name__ == "__main__":
    main()
