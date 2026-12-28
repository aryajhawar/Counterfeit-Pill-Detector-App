"""Local contrast registration and independent color samples from both halves."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from tqdm import tqdm

WINDOW = 60
SHIFT = 6
PATCH = 24
SCALES = (72, 80, 88, 98, 110, 124, 140, 158)
PLANES = 4
STATS = 16


def read(path):
    raw = cv2.imread(str(path))
    if raw is None:
        raise ValueError(f"Missing image {path}")
    rows, cols = [np.flatnonzero(raw.mean(axis=a) > 3) for a in ((1, 2), (0, 2))]
    if not rows.size or not cols.size:
        raise ValueError(f"Blank crop {path}")
    crop = raw[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    if len(rows) > len(cols):
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    h, w = crop.shape[:2]
    # Use interior medians to limit the influence of glare, text and shadows.
    tile = cv2.resize(crop, (80, 40), interpolation=cv2.INTER_AREA)
    samples = np.stack([tile[14:26, x:x+14] for x in (20, 46)])
    color = np.median(samples, axis=(1, 2)).astype(np.float32)
    values = np.log(color + 10)
    chroma = values - values.mean(1, keepdims=True)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    pad = (w-h)//2
    gray = cv2.copyMakeBorder(gray, pad, w-h-pad, 0, 0, cv2.BORDER_REPLICATE)
    return gray.astype(np.float32), h/w, chroma


def detail(image, size):
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(resized, (0, 0), .66)
    high = blur - cv2.GaussianBlur(resized, (0, 0), 3.2)
    power = cv2.GaussianBlur(high*high, (0, 0), 4.5)
    # Preserve relative ink density. Stronger normalization downweights glare.
    signed = high / np.sqrt(power+9.)
    return signed, high


def query(path):
    image, aspect, color = read(path)
    views = []
    for size in SCALES:
        c = size//2
        radius = WINDOW//2 + SHIFT
        crop = slice(c-radius, c+radius)
        signed, high = detail(image, size)
        views.append(np.stack((signed[crop, crop], high[crop, crop])))
    return np.stack(views), aspect, color


def reference(path):
    image, aspect, color = read(path)
    signed, high = detail(image, 72)
    y, x = np.mgrid[:WINDOW, :WINDOW] + .5 - WINDOW/2
    dist = np.maximum(abs(x)/28, abs(y)/(27*aspect))
    ellipse = np.hypot(x/28, y/(27*aspect))
    mask = np.clip(5*(1.08 - np.maximum(dist, .86*ellipse)), 0, 1).astype(np.float32)
    raw = np.stack((signed, high))[:, SHIFT:-SHIFT, SHIFT:-SHIFT]
    return raw, mask, aspect, color


def norm(x):
    return np.sqrt(np.sum(x*x) + 1e-6)


def compare(q, r):
    views, ratio, color = q
    raw, mask, aspect, ref_color = r
    delta = np.minimum(*[np.linalg.norm(color-c, axis=1).mean() for c in (ref_color, ref_color[::-1])])
    hue_gap = np.linalg.norm(color.mean(0)-ref_color.mean(0))
    masked = raw[0] * mask
    # Stack scales vertically and discard all responses that straddle scale boundaries.
    size = WINDOW+2*SHIFT
    stack = views[:, 0].reshape(-1, size)
    turns = (0, 2, 1, 3) if aspect > .8 else (0, 2)
    peaks = []
    best = -1
    for turn in turns:
        template = np.ascontiguousarray(np.rot90(masked, turn))
        response = cv2.matchTemplate(stack, template, cv2.TM_CCORR_NORMED)
        # Drop the bottom WINDOW - 1 rows at each scale, including the last.
        response = np.lib.stride_tricks.sliding_window_view(response, 2*SHIFT+1, axis=0)[::size]
        peak = response.max()
        peaks.append(peak)
        if peak > best:
            best = peak
            scale, x, y = np.unravel_index(response.argmax(), response.shape)
            match = np.rot90(views[scale, :, y:y+WINDOW, x:x+WINDOW], -turn, axes=(1, 2))
            scale_index = scale
            background = response.std()
    a, b = match[0]*mask, masked
    u, v = match[1]*mask, raw[1]*mask
    den = norm(mask)
    def cosine(x, y):
        return (x*y).sum() / (norm(x)*norm(y))
    def ink(x):
        return np.clip(x/26, -1, 1)
    stats = [best, best-sorted(peaks)[-2], background, scale_index/len(SCALES),
             cosine(a, b), cosine(abs(a), abs(b)), cosine(u, v), cosine(ink(u), ink(v)),
             norm(a)/den, norm(b)/den, norm(u)/den, norm(v)/den,
             abs(aspect-ratio), hue_gap, delta, aspect]
    planes = [cv2.resize(p, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
              for p in (a, b, ink(u), ink(v))]
    return np.concatenate([np.asarray(stats, np.float32), np.asarray(planes).ravel()])


def register(query_paths, reference_paths, workers):
    # Bound cache lifetime to one dataset build.
    read_ref = lru_cache(maxsize=1500)(reference)

    def one(i):
        faces = [query(p) for p in query_paths[i]]
        return np.array([[[compare(q, read_ref(path)) for path in pair] for q in faces]
                         for pair in reference_paths[i]], dtype=np.float16)

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.stack(list(tqdm(pool.map(one, range(len(query_paths))), total=len(query_paths),
                                  desc="V12 image registration", mininterval=10)))
