"""Run-length encoding for binary masks in HSPO detection records.

Masks are flattened in row-major order. Runs alternate between background
and foreground, starting with a background run that may have length zero.
Each record stores [height, width] in "size" and a Base64 string in "counts".
The string encodes the run lengths as unsigned LEB128 integers.
"""

import base64

import numpy as np


def _bytes_to_counts(b: bytes) -> list[int]:
    """Decode unsigned LEB128 bytes into run lengths."""
    counts = []
    val = 0
    shift = 0
    for byte in b:
        val |= (byte & 0x7F) << shift
        shift += 7
        if not (byte & 0x80):
            counts.append(val)
            val = 0
            shift = 0
    return counts


def _counts_to_bytes(counts: list[int]) -> bytes:
    """Encode run lengths as unsigned LEB128 integers."""
    out = bytearray()
    for v in counts:
        while True:
            c = v & 0x7F
            v >>= 7
            if v:
                out.append(c | 0x80)
            else:
                out.append(c)
                break
    return bytes(out)


def encode(mask: np.ndarray) -> dict:
    """Encode a two-dimensional binary mask in row-major order."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

    H, W = mask.shape
    flat = mask.ravel(order="C").astype(np.uint8)

    if flat[0] == 0:
        counts = []
    else:
        counts = [0]

    changes = np.where(np.diff(flat) != 0)[0]
    if len(changes) == 0:
        counts.append(len(flat))
    else:
        prev = 0
        for idx in changes:
            length = (idx + 1) - prev
            counts.append(length)
            prev = idx + 1
        counts.append(len(flat) - prev)

    # Pad a final background run with a zero-length foreground run.
    if len(counts) % 2 == 1:
        counts.append(0)

    counts_bytes = _counts_to_bytes(counts)
    return {"size": [H, W], "counts": base64.b64encode(counts_bytes).decode("ascii")}


def decode(rle: dict) -> np.ndarray:
    """Decode an HSPO mask record into a boolean array of shape [H, W]."""
    H, W = rle["size"]
    counts_bytes = base64.b64decode(rle["counts"])
    counts = _bytes_to_counts(counts_bytes)

    mask = np.zeros(H * W, dtype=np.uint8)
    pos = 0
    val = 0
    for k in counts:
        if k > 0:
            mask[pos : pos + k] = val
        pos += k
        val = 1 - val

    return mask.reshape(H, W, order="C").astype(bool)


def from_cells(cells: list[int], grid: tuple[int, int], size: tuple[int, int]) -> dict:
    """Encode one-based grid cell numbers as a mask of size (height, width)."""
    H, W = size
    rows, cols = grid
    cell_h = (H + rows - 1) // rows
    cell_w = (W + cols - 1) // cols

    mask = np.zeros((H, W), dtype=bool)
    for cn in cells:
        idx = cn - 1
        i = idx // cols
        j = idx % cols
        y0 = i * cell_h
        x0 = j * cell_w
        y1 = min(y0 + cell_h, H)
        x1 = min(x0 + cell_w, W)
        mask[y0:y1, x0:x1] = True

    return encode(mask)
