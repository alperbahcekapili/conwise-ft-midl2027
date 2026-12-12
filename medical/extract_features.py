"""Precompute BiomedCLIP features for the medical FSL protocol (see feature_store.py).

For every dataset this writes the shared test features / text classifier /
projection init once, then the K-shot train (``n_views`` augmented views) and
val features for each exact BiomedCoOp draw split_fewshot/shot_K-seed_S.json.
Training with ``feature_dir`` set then needs neither the images nor the backbone.

Train views: seed set right before the loader is built, random resized crop +
horizontal flip, batch size 64, shuffled; 100 passes over the K-shot set.

usage (from medical/):
  python extract_features.py --root_path DATA_ROOT \\
      --feature_dir FEATURES
  python extract_features.py ... --datasets btmri busi --shots 16 --seeds 1
Re-runnable: existing files are skipped.

The GPU mostly idles while each view's loader starts its workers, so run a few
shards side by side (one process each): --shard 0/4, 1/4, 2/4, 3/4. Every
split seeds its own RNG, so the output does not depend on sharding or order.
"""

import argparse
import os
import random
import time

import torch
import torchvision.transforms as transforms

import feature_store
from datasets import build_dataset
from datasets.utils import build_data_loader
from trainers import __dict__ as all_methods
from utils import biomedclip_classifier, load_cfg_from_cfg_file
from open_clip.src.open_clip import create_model_from_pretrained

ALL_DATASETS = ["btmri", "busi", "chmnist", "covid", "ctkidney", "dermamnist",
                "kneexray", "kvasir", "lungcolon", "octmnist", "retina"]

# Train-time augmentation (random resized crop + horizontal flip).
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(size=224, scale=(0.5, 1),
                                 interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                         std=(0.26862954, 0.26130258, 0.27577711)),
])


def _cfg(dataset, root_path, base_config):
    cfg = load_cfg_from_cfg_file(base_config)
    cfg.update(load_cfg_from_cfg_file(f"configs/datasets/{dataset}.yaml"))
    cfg['root_path'] = root_path
    cfg['cache_bundles'] = False
    cfg.DATASET.ROOT = root_path
    cfg.SEED = 1
    cfg.DATASET.SUBSAMPLE_CLASSES = 'all'
    cfg.DATASET.NUM_SHOTS = 0          # full pools only; draws come from split files
    return cfg


_DATASETS = {}


def _load(dataset, args):
    if dataset not in _DATASETS:
        cfg = _cfg(dataset, args.root_path, args.base_config)
        _DATASETS[dataset] = (cfg, all_methods[cfg['method']](args=cfg), build_dataset(cfg))
    return _DATASETS[dataset]


def extract_shared(dataset, args, clip_model, preprocess):
    cfg, method, ds = _load(dataset, args)
    bmc = bool(cfg.get('use_biomedcoop_templates', False))
    name = cfg.DATASET.NAME
    shared = feature_store.shared_path(args.feature_dir, name)
    if not os.path.exists(shared):
        t0 = time.time()
        test_loader = build_data_loader(data_source=ds.test, batch_size=100, is_train=False,
                                        tfm=preprocess, shuffle=False)
        test_f, test_l = method._extract_loader(test_loader, clip_model, n_views=1)
        if bmc:
            text_weights = method._build_biomedcoop_text_weights(
                clip_model, ds.classnames, "cuda")
        else:
            text_weights = biomedclip_classifier(ds.classnames, ['a photo of a {}.'], clip_model)
        proj_init = method._init_proj(test_f.shape[1], text_weights.shape[0], clip_model, "cuda")
        feature_store.save(dict(
            test_features=test_f.float().cpu(), test_labels=test_l.cpu(),
            text_weights=text_weights.float().cpu(), proj_init=proj_init.float().cpu(),
            classnames=list(ds.classnames),
            meta=dict(format_version=feature_store.FORMAT_VERSION, dataset=name,
                      use_biomedcoop_templates=bmc, clip_model=cfg['clip_model'],
                      root_path=args.root_path),
        ), shared)
        print(f"[{name}] shared: {tuple(test_f.shape)} test in {time.time() - t0:.0f}s", flush=True)


def extract_split(dataset, shots, seed, args, clip_model, preprocess):
    cfg, method, ds = _load(dataset, args)
    name = cfg.DATASET.NAME
    out = feature_store.split_path(args.feature_dir, name, shots, seed, args.n_views)
    if os.path.exists(out):
        return
    t0 = time.time()
    # Seed, build the
    # loaders, then extract train views before val.
    random.seed(seed)
    torch.manual_seed(seed)
    train, val, fs_path, source = feature_store.fewshot_split_data(ds, shots, seed)
    train_loader = build_data_loader(data_source=train, batch_size=cfg['batch_size'],
                                     tfm=TRAIN_TRANSFORM, is_train=True, shuffle=True)
    val_loader = build_data_loader(data_source=val, batch_size=cfg['batch_size'],
                                   tfm=preprocess, is_train=False, shuffle=False)
    f, l = method._extract_loader(train_loader, clip_model, n_views=args.n_views)
    vf, vl = method._extract_loader(val_loader, clip_model, n_views=1)
    feature_store.save(dict(
        features=f.float().cpu(), labels=l.cpu(),
        val_features=vf.float().cpu(), val_labels=vl.cpu(),
        meta=dict(dataset=name, shots=shots, seed=seed, n_views=args.n_views,
                  split_file=os.path.basename(fs_path), source=source,
                  n_train_images=len(train), n_val_images=len(val)),
    ), out)
    print(f"[{name}] {shots}-shot seed{seed}: {tuple(f.shape)} train / "
          f"{tuple(vf.shape)} val in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_path", required=True, help="BiomedCoOp data root (official splits)")
    ap.add_argument("--feature_dir", required=True, help="where to write the features")
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--n_views", type=int, default=100, help="must match hp_grid n_views")
    ap.add_argument("--base_config", default="configs/trainers/ContrastivePlus/few_shot_1.yaml")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--shared_only", action="store_true",
                    help="only test features + text classifier (domain-generalization targets)")
    args = ap.parse_args()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))

    clip_model, preprocess = create_model_from_pretrained(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    clip_model = clip_model.cuda().eval()
    jobs = [(d, None, None) for d in args.datasets] + ([] if args.shared_only else [
        (d, k, s) for d in args.datasets for k in args.shots for s in args.seeds])
    for d, k, s in jobs[shard_i::shard_n]:
        if k is None:
            extract_shared(d, args, clip_model, preprocess)
        else:
            extract_split(d, k, s, args, clip_model, preprocess)
    print(f"done: {args.feature_dir}")


if __name__ == "__main__":
    main()
