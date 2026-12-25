# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Read only the needed parts of remote HDF5/NetCDF products, without downloading whole files.

A NISAR GUNW file is about 2-3 GB, but a typical study area needs only a few tens of MB of it. HDF5 files can
be read with HTTP range requests (the same approach as opera-utils' ``open_h5``): the file is opened as a
file-like object that fetches blocks on demand.

ASF download links redirect (with your Earthdata token) to a short-lived signed address on Amazon S3. That
address is resolved first with the authenticated session, then read anonymously; the file size comes from the
first request, because signed S3 addresses usually refuse HEAD requests.

Speed. An HDF5 layer is stored in many small chunks, and the library asks for them one by one. Over the internet most of
that time is waiting. ``read_window`` therefore looks up first where the chunks of an area lie in the file, fetches them all
at once over several connections, and only then lets the library read.
"""

from __future__ import annotations

import io
import itertools
import os
import time
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import urlparse

STREAMABLE_SUFFIXES = (".h5", ".nc", ".he5", ".hdf5")


def is_streamable(url: str | None) -> bool:
    return bool(url) and url.split("?")[0].lower().endswith(STREAMABLE_SUFFIXES)


class AccessError(Exception):
    """The server refused the file (login, permission). Downloading it in full would fail the same way."""


class UnavailableError(RuntimeError):
    """The login worked but the storage server refused this one file (often: not, or no longer, published).
    Downloading would fail the same way; the file is skipped."""


AUTHORIZE_HELP = (
    "Fix: sign in at https://urs.earthdata.nasa.gov, open Applications > Authorized Apps, and make sure "
    "'Alaska Satellite Facility Data Access' is listed (if not: Approve More Applications, search 'Alaska "
    "Satellite Facility', Authorize). Signing in once at https://search.asf.alaska.edu does the same. "
    "If the token is older than 60 days, generate a new one and save it again.")


def _host(url: str) -> str:
    return urlparse(url).hostname or "?"


def hops(r) -> str:
    """Redirect chain as host names and status codes only (signed addresses are not shown)."""
    steps = [*getattr(r, "history", []), r]
    return " -> ".join(f"{_host(x.url)} ({x.status_code})" for x in steps)


def access_problem(r) -> str | None:
    """Plain-language reason when a response is a refusal or a login page instead of the file."""
    host = _host(r.url)
    html = "text/html" in r.headers.get("Content-Type", "").lower()
    if host.endswith("urs.earthdata.nasa.gov") or (html and r.status_code in (200, 206)):
        return ("NASA Earthdata answered with its login page instead of the file, so the token was not "
                f"accepted for ASF downloads [{hops(r)}]. " + AUTHORIZE_HELP)
    if r.status_code == 401:
        return f"the token was refused (HTTP 401) [{hops(r)}]. It may be expired or revoked. " + AUTHORIZE_HELP
    hosts = [_host(x.url) for x in [*getattr(r, "history", []), r]]
    if r.status_code in (403, 404) and len(set(hosts)) > 1 and not any("earthdata" in h for h in hosts[-1:]):
        return None  # redirected past the login to storage: this file is unavailable, not the account (see probe)
    if r.status_code == 403:
        return (f"access refused (HTTP 403) [{hops(r)}]. The account may still need to approve ASF's application "
                "or a data-use agreement; download one file by hand at https://search.asf.alaska.edu and "
                "accept any prompts. " + AUTHORIZE_HELP)
    return None


def probe(url: str, session, timeout: float = 60) -> tuple[str, int]:
    """Follow redirects with the authenticated session; return (final URL, file size in bytes)."""
    r = session.get(url, headers={"Range": "bytes=0-0"}, stream=True, allow_redirects=True, timeout=timeout)
    try:
        problem = access_problem(r)
        if problem:
            raise AccessError(problem)
        if r.status_code in (403, 404) and r.history:
            raise UnavailableError(f"the storage server refused this file (HTTP {r.status_code}) [{hops(r)}] after the "
                                   "login succeeded; it may not be published (yet) or may have been withdrawn")
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} when opening {url.split('?')[0]} [{hops(r)}]")
        if r.status_code != 206:
            raise RuntimeError("the server does not support partial reads (HTTP range requests)")
        content_range = r.headers.get("Content-Range", "")
        if "/" not in content_range or content_range.endswith("/*"):
            raise RuntimeError("the server did not report the file size")
        return r.url, int(content_range.rsplit("/", 1)[1])
    finally:
        r.close()


class RemoteFile(io.RawIOBase):
    """A file on a web server, read like a local one. Blocks are fetched when they are asked for and the latest ones kept;
    ``prefetch`` fetches many byte ranges at once and keeps them until ``release``."""

    GAP = 512 * 1024  # ranges this close together are fetched in one request
    LONGEST = 8 * 1024 * 1024  # ... of at most about this length
    KEEP = 24  # blocks

    def __init__(self, url: str, size: int, headers: dict | None = None, block_size: int = 8 * 1024 * 1024,
                 connections: int = 8):
        import requests

        super().__init__()
        self.url, self.size, self.block_size, self.connections = url, size, block_size, connections
        self.at = 0
        self._http = requests.Session()
        self._http.headers.update({"Accept-Encoding": "identity", **(headers or {})})
        self._http.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=connections))
        self._http.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=connections))
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        self._starts: list[int] = []
        self._parts: list[bytes] = []

    def _get(self, start: int, stop: int, tries: int = 4) -> bytes:
        """The bytes from ``start`` up to ``stop``, tried again when the connection breaks."""
        import requests

        problem = None
        for k in range(tries):
            if k:
                time.sleep(2 ** (k - 1))
            try:
                r = self._http.get(self.url, headers={"Range": f"bytes={start}-{stop - 1}"}, timeout=60)
            except requests.RequestException as e:
                problem = type(e).__name__  # without the address: it is signed
                continue
            if r.status_code == 206 and len(r.content) == stop - start:
                return r.content
            problem = f"HTTP {r.status_code}, {len(r.content)} of {stop - start} bytes"
            if r.status_code in (400, 401, 403, 404, 416):
                break
        raise OSError(f"reading {self.url.split('?')[0]} failed ({problem})")

    def prefetch(self, ranges: list[tuple[int, int]]) -> None:
        """Fetch these (offset, length) ranges now, over several connections."""
        wanted: list[list[int]] = []
        for start, length in sorted(ranges):
            stop = min(start + length, self.size)
            if wanted and start - wanted[-1][1] <= self.GAP and stop - wanted[-1][0] <= self.LONGEST:
                wanted[-1][1] = max(wanted[-1][1], stop)
            elif stop > start:
                wanted.append([start, stop])
        with ThreadPoolExecutor(self.connections) as pool:
            parts = list(pool.map(lambda r: self._get(*r), wanted))
        self._starts, self._parts = [r[0] for r in wanted], parts

    def release(self) -> None:
        """Let go of what ``prefetch`` fetched."""
        self._starts, self._parts = [], []

    def _block(self, k: int) -> bytes:
        if k in self._blocks:
            self._blocks.move_to_end(k)
        else:
            self._blocks[k] = self._get(k * self.block_size, min((k + 1) * self.block_size, self.size))
            if len(self._blocks) > self.KEEP:
                self._blocks.popitem(last=False)
        return self._blocks[k]

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        n = min(len(view), max(self.size - self.at, 0))
        k = bisect_right(self._starts, self.at) - 1
        if k >= 0 and self.at + n <= self._starts[k] + len(self._parts[k]):
            begin = self.at - self._starts[k]
            view[:n] = memoryview(self._parts[k])[begin:begin + n]
        else:
            done = 0
            while done < n:
                k, begin = divmod(self.at + done, self.block_size)
                piece = memoryview(self._block(k))[begin:begin + n - done]
                view[done:done + len(piece)] = piece
                done += len(piece)
        self.at += n
        return n

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.at = max(0, offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.at, io.SEEK_END: self.size}[whence])
        return self.at

    def tell(self) -> int:
        return self.at

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def close(self) -> None:
        if not self.closed:
            self._http.close()
            self._blocks.clear()
            self.release()
        super().close()


@contextmanager
def open_remote(url: str, session, block_size: int = 8 * 1024 * 1024):
    """Yield a seekable file-like object for ``url`` that downloads only the parts that are read."""
    final, size = probe(url, session)
    headers = {}
    if final == url and getattr(session, "headers", None) and "Authorization" in session.headers:
        headers["Authorization"] = session.headers["Authorization"]  # no redirect: same host still needs auth
    if os.environ.get("OPENSAR_READER") == "new":  # until it has proved itself on ASF's servers
        f = RemoteFile(final, size, headers, block_size)
    else:
        import fsspec

        # encoded=True keeps signed URLs byte-for-byte (re-quoting would break the signature)
        fs = fsspec.filesystem("https", encoded=True, skip_instance_cache=True, client_kwargs={"headers": headers})
        f = fs.open(final, mode="rb", block_size=block_size, cache_type="blockcache", size=size)
    try:
        yield f
    finally:
        f.close()


def chunk_ranges(ds, *window: slice) -> list[tuple[int, int]]:
    """Where the chunks of an HDF5 dataset that a window touches lie in the file: (offset, length)."""
    if not ds.chunks:
        return []
    out = []
    for corner in itertools.product(*(range(w.start // c * c, w.stop, c) for w, c in zip(window, ds.chunks))):
        info = ds.id.get_chunk_info_by_coord(corner)
        if info.byte_offset is not None and info.size:
            out.append((info.byte_offset, info.size))
    return out


def read_window(ds, rows: slice, cols: slice, source=None):
    """``ds[rows, cols]``; when ``source`` is a remote file, all it needs is fetched at once first."""
    if not isinstance(source, RemoteFile):
        return ds[rows, cols]
    source.prefetch(chunk_ranges(ds, rows, cols))
    try:
        return ds[rows, cols]
    finally:
        source.release()
