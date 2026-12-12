"""Precomputed BiomedCLIP feature store for the medical FSL protocol.

The backbone is frozen and train-time augmentation is drawn once, at extraction
(``n_views`` stochastic passes over the K-shot set), so a training run only ever
sees fixed feature tensors. ``extract_features.py`` writes them once; every
training script then reads them, with no images and no backbone forward passes.

Layout, one directory per dataset (``<feature_dir>/<DATASET.NAME>/``):
  shared.pt                    test features/labels (single view, ``preprocess``),
                               text classifier, projection init, metadata
  shot_<K>-seed_<S>_nv<V>.pt   K-shot train features (V augmented views per image)
                               + val features (single view), for one exact
                               BiomedCoOp draw (split_fewshot/shot_K-seed_S.json)

All features are pre-projection (768-d trunk output), L2-normalised, fp32.
"""

import json
import os
import shutil
import tempfile

import torch

FORMAT_VERSION = 1


def dataset_dir(feature_dir, dataset_name):
    return os.path.join(feature_dir, dataset_name)


def shared_path(feature_dir, dataset_name):
    return os.path.join(dataset_dir(feature_dir, dataset_name), "shared.pt")


def split_path(feature_dir, dataset_name, shots, seed, n_views):
    return os.path.join(dataset_dir(feature_dir, dataset_name),
                        f"shot_{int(shots)}-seed_{int(seed)}_nv{int(n_views)}.pt")


def save(obj, path):
    """torch.save via a local temp file + move, so a partial file never lands
    at ``path`` (and large saves survive FUSE mounts that truncate big writes)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        shutil.move(tmp, path + ".part")
        os.replace(path + ".part", path)
        os.chmod(path, 0o644)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def fewshot_split_data(dataset, shots, seed):
    """Exact BiomedCoOp K-shot train / val draw for one seed, as Datum lists."""
    from datasets.utils import Datum
    fs_path = os.path.join(dataset.split_fewshot_dir, f"shot_{shots}-seed_{seed}.json")
    with open(fs_path) as f:
        fs = json.load(f)
    mk = lambda items: [Datum(impath=os.path.join(dataset.image_dir, p), label=int(l),
                              classname=c) for p, l, c in items]
    return mk(fs['train']), mk(fs['val']), fs_path, fs.get('source')


def has_bundle(feature_dir, dataset_name, shots, seed, n_views):
    return (os.path.exists(shared_path(feature_dir, dataset_name))
            and os.path.exists(split_path(feature_dir, dataset_name, shots, seed, n_views)))


def load_bundle(feature_dir, dataset_name, shots, seed, n_views,
                use_biomedcoop_templates=True, device="cuda"):
    """Return a bundle dict in the exact shape ``extract_bundle`` produces."""
    shared = torch.load(shared_path(feature_dir, dataset_name), map_location="cpu")
    split = torch.load(split_path(feature_dir, dataset_name, shots, seed, n_views),
                       map_location="cpu")
    meta = shared['meta']
    if meta['format_version'] != FORMAT_VERSION:
        raise ValueError(f"{feature_dir}/{dataset_name}: feature format "
                         f"{meta['format_version']} != {FORMAT_VERSION}; re-extract")
    if bool(meta['use_biomedcoop_templates']) != bool(use_biomedcoop_templates):
        raise ValueError(f"{feature_dir}/{dataset_name}: text weights were built with "
                         f"use_biomedcoop_templates={meta['use_biomedcoop_templates']}, "
                         f"config asks for {use_biomedcoop_templates}")
    if int(split['meta']['n_views']) != int(n_views):
        raise ValueError(f"split file n_views={split['meta']['n_views']} != {n_views}")
    print(f"[feature_dir] {dataset_name} {shots}-shot seed{seed} nv{n_views}: "
          f"{tuple(split['features'].shape)} train / {tuple(split['val_features'].shape)} val / "
          f"{tuple(shared['test_features'].shape)} test")
    return dict(
        features=split['features'].float().to(device),
        labels=split['labels'].to(device),
        val_features=split['val_features'].float().to(device),
        val_labels=split['val_labels'].to(device),
        test_features_=shared['test_features'].float().to(device),
        test_labels_=shared['test_labels'].to(device),
        text_weights_=shared['text_weights'].float().to(device),
        proj_init=shared['proj_init'].float().to(device),
        device=device,
    )
