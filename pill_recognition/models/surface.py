"""Texture and coating descriptors from central regions of tightly cropped pills."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from pill_recognition.models.multiscale_v7 import MultiScaleEncoder

VERSION = "surface_v1"
MARKS = ("spots", "abrasion", "line")
# Six coating measurements for each of two halves. Five bands with eight
# statistics, ten local-pattern frequencies and six orientation measurements.
COAT = 12
HAND = COAT + 40 + 10 + 6
CHANNELS = (64, 128, 256)


def interior(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Unreadable image {path}")
    ys, xs = (np.flatnonzero(bgr.mean(axis=a)>3) for a in ((1,2),(0,2)))
    if not len(ys) or not len(xs):
        raise ValueError("Blank surface crop")
    crop = bgr[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1]
    if crop.shape[0] > crop.shape[1]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    h,w = crop.shape[:2]
    # Omit the rim, cast shadows and most of the background.
    roi = crop[round(.25*h):round(.75*h), round(.22*w):round(.78*w)]
    if min(roi.shape[:2]) < 8:
        raise ValueError("Insufficient pill interior")
    return cv2.resize(roi, (128,96), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0,0), sigma)


def describe(tile):
    halves = tile.reshape(96,2,64,3)
    quantiles = np.percentile(halves, [20,50,80], axis=(0,2))
    log = np.log(quantiles[1]+10)
    hue = log-log.mean(1, keepdims=True)
    coating = np.column_stack([hue, (quantiles[2]-quantiles[0])/(quantiles[1]+20)])
    gray = cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    x = 100*np.log(gray+20)
    bands = [x]+[blur(x,s) for s in (.75,1.5,3.,6.,12.)]
    measures = []
    for a,b in zip(bands,bands[1:]):
        detail = a-b
        rms = np.sqrt(np.mean(detail.reshape(6,16,8,16)**2, axis=(1,3)))
        measures.extend(np.percentile(rms, [10,50,90,100]))
        measures.extend(np.percentile(abs(detail), [50,90,98,99.8]))
    # Rotation-invariant uniform local binary patterns with a noise dead band.
    center = bands[1][1:-1,1:-1]
    bits = np.stack([bands[1][i:i+94,j:j+126] > center+.5
                     for i,j in ((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))])
    transitions = (bits != np.roll(bits,1,axis=0)).sum(0)
    codes = np.where(transitions <= 2, bits.sum(0), 9)
    patterns = np.bincount(codes.ravel(), minlength=10)/codes.size
    alignment = []
    for band in bands[1:4]:
        dy,dx = np.gradient(band)
        xx, yy, xy = (blur(v,3.) for v in (dx*dx,dy*dy,dx*dy))
        coherence = np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+.1)
        alignment.extend(np.percentile(coherence,[50,95]))
    return np.concatenate([coating.ravel(), np.log1p(measures), patterns, alignment])


@torch.inference_mode()
def encode(tiles, encoder, device):
    """Pool channel means and deviations in natural color and local contrast."""
    color = np.stack(tiles)[..., ::-1].copy()/255.
    mono = color.mean(3)
    residual = np.stack([m-blur(m,4.) for m in mono])
    contrast = np.clip(.5+2.5*residual,0,1)
    batch = np.concatenate([color, np.repeat(contrast[...,None],3,axis=3)])
    batch -= np.array([.485,.456,.406],np.float32)
    batch /= np.array([.229,.224,.225],np.float32)
    x = torch.from_numpy(batch).permute(0,3,1,2).to(device)
    net = encoder.backbone
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    parts = []
    for layer in (net.layer1, net.layer2, net.layer3):
        x = layer(x)
        for v in (x.mean((2,3)),x.std((2,3))):
            parts.append(F.normalize(v, dim=1))
    return torch.cat(torch.cat(parts,1).chunk(2,0),1).cpu().numpy()


def extract(paths, checkpoint, device):
    encoder = MultiScaleEncoder(checkpoint).eval().to(device)
    output = []
    for start in range(0,len(paths),32):
        tiles = [interior(p) for p in paths[start:start+32]]
        hand = np.stack([describe(tile) for tile in tiles])
        output.append(np.column_stack([hand, encode(tiles,encoder,device)]))
    values = np.vstack(output)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite surface descriptor")
    return values


def distances(a,b):
    """Symmetric measurements with capsule halves compared in both directions."""
    u,v = [x[...,:COAT].reshape(*x.shape[:-1],2,6) for x in (a,b)]
    diffs = []
    for sl in (slice(3),slice(3,6)):
        direct = np.linalg.norm(u[...,sl]-v[...,sl],axis=-1).mean(-1)
        reverse = np.linalg.norm(u[...,sl]-v[...,::-1,sl],axis=-1).mean(-1)
        diffs.extend([np.minimum(direct,reverse),
                      np.linalg.norm((u[...,sl]-v[...,sl]).mean(-2),axis=-1)])
    hand = abs(a[...,COAT:HAND]-b[...,COAT:HAND])
    sims = []
    start = HAND
    for width in [c for c in CHANNELS for _ in range(2)]*2:
        d = a[...,start:start+width]-b[...,start:start+width]
        sims.append(np.sum(d*d,axis=-1))
        start += width
    return np.concatenate([np.stack(diffs,-1),hand,np.stack(sims,-1)],axis=-1)


def perturb(tile, kind, seed):
    """Synthetic sensitivity probes only. Never assign authenticity from these."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(tile.shape[:2],np.float32)
    x,y = rng.integers([30,24],[98,72])
    if kind == "spots":
        for _ in range(12):
            at = tuple(rng.integers([6,6],[122,90]))
            cv2.circle(mask,at,int(rng.integers(1,4)),float(rng.uniform(.35,1)), -1)
    elif kind == "abrasion":
        cv2.ellipse(mask,(int(x),int(y)),(18,9),float(rng.uniform(0,180)),0,360,1,-1)
        mask *= rng.uniform(.1,1,size=mask.shape).astype(np.float32)
    elif kind == "line":
        path = np.column_stack([x+np.arange(-25,26,5),y+rng.integers(-5,6,11)])
        if rng.integers(2):
            path = np.column_stack([y+16+path[:,1]-y,path[:,0]-x+48])
        cv2.polylines(mask,[path.astype(np.int32)],False,1,int(rng.integers(1,3)))
    else:
        raise ValueError("Unknown perturbation")
    delta = rng.uniform(35,85)*rng.choice([-1,1])
    return np.clip(tile+blur(mask,.65)[...,None]*delta,0,255).astype(np.float32)
