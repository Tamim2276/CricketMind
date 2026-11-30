"""Downloading the Cricsheet zip (Day 127), resumable: a power cut leaves a .part file, and
the next try asks the server only for the bytes still missing (an HTTP Range request).
The finished file appears in one step (os.replace), so a half file is never taken for a
whole one."""

import os
import urllib.error
import urllib.request
from pathlib import Path

CRICSHEET = "https://cricsheet.org/downloads/all_json.zip"
AGENT = "CricketMind/3 (research prototype)"  # names no person (privacy)
PIECE = 1024 * 1024


def download(url: str, path: Path, say=print, timeout: float = 60.0) -> int:
    """The file at url, saved at path; the bytes it holds."""
    path = Path(path)
    if path.exists():
        return path.stat().st_size  # finished before a stop: nothing to fetch
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    have = 0
    if part.exists():
        have = part.stat().st_size
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    if have:
        request.add_header("Range", f"bytes={have}-")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as problem:
        if problem.code == 416 and have:  # nothing after what we have: it was whole
            os.replace(part, path)
            return have
        raise
    with response:
        mode = "wb"
        if have and response.status == 206:
            mode = "ab"  # the server sends only the rest
            say(f"carrying on from {have:,} bytes")
        written = 0
        if mode == "ab":
            written = have
        with open(part, mode) as out:
            while True:
                piece = response.read(PIECE)
                if not piece:
                    break
                out.write(piece)
                written += len(piece)
            out.flush()
            os.fsync(out.fileno())
    os.replace(part, path)
    say(f"downloaded {written:,} bytes")
    return written
