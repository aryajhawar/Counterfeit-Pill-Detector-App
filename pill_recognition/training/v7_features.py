"""Cache multiscale image features and mine V5 lookalikes for V7."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pill_recognition.data.pill_dataset import PairedPillDataset, PillDataset, image_transform
from pill_recognition.models.multiscale_v7 import MultiScaleEncoder
from pill_recognition.models.pill_matcher_v6 import pair_scores
from pill_recognition.scripts.evaluate_pill_v6 import gallery_index

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
WEIGHTS = ROOT / "weights"
CACHE = WEIGHTS / "v7_cache"
ENCODER = WEIGHTS / "pill_cnn_metric_v5.pth"


def cache_path(path):
    """Keep the original cache keys for dataset files moved under pill_recognition."""
    if path.is_relative_to(ROOT / "data"):
        return ROOT.parent / path.relative_to(ROOT)
    return path


def cache_names(paths):
    return np.asarray([str(cache_path(p)) for p in paths.flat]).tobytes()


def fingerprint(paths, checkpoint):
    digest = hashlib.sha256(checkpoint.read_bytes())
    digest.update((ROOT / "models/multiscale_v7.py").read_bytes())
    digest.update((ROOT / "data/pill_dataset.py").read_bytes())
    for path in paths.flat:
        info = path.stat()
        digest.update(f"{cache_path(path)}:{info.st_size}:{info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def cached(name, build):
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / f"{name}.npy"
    if not path.exists():
        features = build()
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite V7 features")
        # Interruptions during the expensive first build must not leave a partial cache.
        import tempfile
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            np.save(out, features, allow_pickle=False)
        Path(out.name).replace(path)
    return np.load(path, allow_pickle=False)


@torch.inference_mode()
def extract(dataset, paired, checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model = MultiScaleEncoder(checkpoint).eval().to(device)
    outputs = []
    loader = DataLoader(dataset, batch_size=32 if paired else 64)
    for batch in tqdm(loader, desc=f"ResNet layers 2/3/4 ({device})", mininterval=5):
        x = (torch.stack([batch["front_image"], batch["back_image"]], 1).flatten(0, 1)
             if paired else batch["image"])
        outputs.append(model(x.to(device)).cpu())
    return torch.cat(outputs).numpy()


class Images:
    def __init__(self, csv_path, gallery=False, checkpoint=ENCODER):
        dataset = (PillDataset if gallery else PairedPillDataset)(csv_path, image_transform)
        df = dataset.df
        if gallery:
            self.ids, order = gallery_index(df)
            paths = np.array([ROOT / p for p in df.resolved_path], dtype=object)
        else:
            self.ids = df.pilltype_id.to_numpy()
            paths = np.array([(ROOT / a, ROOT / b) for a, b in zip(df.front_path, df.back_path)])
        if not len(paths):
            raise ValueError(f"Empty image list {csv_path}")
        self.key = fingerprint(paths, checkpoint)
        vectors = cached("resnet_" + self.key, lambda: extract(dataset, not gallery, checkpoint))
        self.paths = paths[order] if gallery else paths
        self.embeddings = vectors[order] if gallery else vectors.reshape(len(paths), 2, -1)


def shortlist(query, gallery, k, targets=None):
    """Without targets inference never inserts a positive into the shortlist."""
    if not 2 <= k <= len(gallery):
        raise ValueError("Need 2 or more candidates within the gallery")
    q = query[..., -512:].reshape(-1, 512)
    g = gallery[..., -512:].reshape(-1, 512)
    raw = (q @ g.T).reshape(len(query), 2, len(gallery), 2).transpose(0, 2, 1, 3)
    order = np.argsort(-pair_scores(raw), axis=1, kind="stable")
    if targets is None:
        return order[:, :k].copy(), order
    # During training draw k-1 distinct wrong IDs closest to the query pair.
    negatives = order[order != targets[:, None]].reshape(len(query), -1)
    return np.column_stack([targets, negatives[:, :k-1]]), order


def local_features(query, gallery, candidates, workers):
    """Registration costs more than training. Reuse it for repeated runs."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    from pill_recognition.models.imprint_v7 import compare_candidates

    digest = hashlib.sha256((query.key + gallery.key).encode())
    for module in ("imprint_v7.py", "pill_matcher_v6.py"):
        digest.update((ROOT / "models" / module).read_bytes())
    digest.update(cache_names(gallery.paths[candidates]))
    digest.update(candidates.tobytes())

    def build():
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(compare_candidates, query.paths, gallery.paths[candidates])
            return np.stack(list(tqdm(results, total=len(candidates), desc="Registering imprints",
                                      mininterval=10)))

    return cached("imprints_" + digest.hexdigest(), build)


def data_for_split(query, gallery, k, workers, training=False):
    lookup = {label: i for i, label in enumerate(gallery.ids)}
    targets = np.array([lookup[label] for label in query.ids])
    candidates, order = shortlist(query.embeddings, gallery.embeddings, k,
                                  targets if training else None)
    local = local_features(query, gallery, candidates, workers)
    return candidates, order, targets, local


def candidate_features(query, gallery, candidates, local):
    """Per reference, keep both front/back assignments and every feature scale."""
    from pill_recognition.models.imprint_v7 import LOCAL_DIM

    blocks = [local[..., :LOCAL_DIM].astype(np.float32)]
    offset = 0
    for dim in MultiScaleEncoder.dims:
        q = query.embeddings[..., offset:offset+dim]
        g = gallery.embeddings[..., offset:offset+dim]
        sim = q[:, None] @ g[candidates].swapaxes(-1, -2)
        bias = (g @ g.mean(axis=(0, 1)))[candidates]
        blocks.extend([sim[..., None], np.broadcast_to(bias[:, :, None, :, None], sim.shape + (1,))])
        offset += dim
    return torch.from_numpy(np.concatenate(blocks, -1)), torch.from_numpy(local[..., LOCAL_DIM:])


class Comparisons:
    def __init__(self, query, gallery, k, workers, training=False):
        self.query = query
        self.gallery = gallery
        c, self.order, self.targets, local = data_for_split(query, gallery, k, workers, training)
        self.candidates = c
        self.features, self.patches = candidate_features(query, gallery, c, local)

    def rerank(self, scores):
        order = self.order.copy()
        ranking = np.argsort(-scores.numpy(), axis=1, kind="stable")
        order[:, :self.candidates.shape[1]] = np.take_along_axis(self.candidates, ranking, axis=1)
        return order

    def ranks(self, order):
        return (order == self.targets[:, None]).argmax(1) + 1


def side_negatives(embeddings, references, target_ids, sides, k):
    """For unpaired photos keep the true side and k-1 similar but distinct IDs."""
    if not 2 <= k <= len(references):
        raise ValueError("Need 2 or more candidates within the gallery")
    similarities = embeddings[:, -512:] @ references[..., -512:].reshape(-1, 512).T
    similarities = similarities.reshape(len(embeddings), len(references), 2)
    closest = similarities.argmax(2)
    scores = similarities.max(2)
    scores[np.arange(len(scores)), target_ids] = -np.inf
    negatives = np.argsort(-scores, axis=1, kind="stable")[:, :k-1]
    negative_sides = np.take_along_axis(closest, negatives, axis=1)
    return np.column_stack([2 * target_ids + sides, 2 * negatives + negative_sides])


def unpaired_data(csv_path, gallery, val, workers, k=5):
    """Auxiliary training on individual consumer photos that lack a second face."""
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    from pill_recognition.models.imprint_v7 import imprint_features, reference_face, describe, LOCAL_DIM

    dataset = PillDataset(csv_path, image_transform)
    df = dataset.df
    if df.is_ref.any() or set(df.pilltype_id) & set(val.ids):
        raise ValueError("Unpaired training data contains references or validation identities")
    paths = np.array([ROOT / p for p in df.resolved_path])
    key = fingerprint(paths, ENCODER)
    q = cached("resnet_" + key, lambda: extract(dataset, False, ENCODER))
    lookup = {label: i for i, label in enumerate(gallery.ids)}
    targets = np.array([lookup[label] for label in df.pilltype_id])
    sides = (~df.is_front).to_numpy(dtype=int)
    candidates = side_negatives(q, gallery.embeddings, targets, sides, k)
    reference_paths = gallery.paths.ravel()[candidates]
    digest = hashlib.sha256((key + gallery.key).encode())
    for module in ("imprint_v7.py", "pill_matcher_v6.py"):
        digest.update((ROOT / "models" / module).read_bytes())
    digest.update(cache_names(reference_paths))

    def register(path, refs):
        face = describe(path, False)
        return np.array([imprint_features(face, reference_face(r)) for r in refs], np.float16)

    def build():
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(register, paths, reference_paths)
            return np.stack(list(tqdm(results, total=len(paths), desc="Single sides", mininterval=10)))

    local = cached("single_" + digest.hexdigest(), build)
    blocks = [local[..., :LOCAL_DIM].astype(np.float32)]
    offset = 0
    for dim in MultiScaleEncoder.dims:
        g = gallery.embeddings[..., offset:offset+dim].reshape(-1, dim)
        sim = (q[:, None, offset:offset+dim] * g[candidates]).sum(-1)
        bias = (g @ g.mean(0))[candidates]
        blocks.extend([sim[..., None], bias[..., None]])
        offset += dim
    return torch.from_numpy(np.concatenate(blocks, -1)), torch.from_numpy(local[..., LOCAL_DIM:])
