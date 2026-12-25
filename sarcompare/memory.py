# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Small servers stop an app that takes too much memory."""

from __future__ import annotations


def give_back(quick: bool = False) -> None:
    """Hand the memory that is no longer needed back to the system. Images that refer to themselves (xarray's do) wait for
    Python's rare full clean-up, and the C library keeps freed pieces for later use. Both still count as the app's memory:
    with large images that is more than a GB. ``quick``: only what became free lately, between two images."""
    import ctypes
    import gc

    gc.collect(1 if quick else 2)
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # Windows and macOS do this by themselves
        pass
