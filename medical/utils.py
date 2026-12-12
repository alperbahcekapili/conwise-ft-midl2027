"""Config + BiomedCLIP helpers for the medical-domain ConWise-FT pipeline.

Slimmed from the upstream BiomedCoOp ``utils.py`` to the BiomedCLIP path only:
the CLIP / PMCCLIP classifiers and the OpenAI-``clip`` dependency are dropped.
"""

import os
import copy
import yaml
from ast import literal_eval
from typing import List

from tqdm import tqdm
import numpy as np
import torch

from open_clip.src.open_clip import get_tokenizer

# BiomedCLIP tokenizer (shared by biomedclip_classifier and the trainer).
tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')


def warp_tqdm(data_loader, disable_tqdm):
    return data_loader if disable_tqdm else tqdm(data_loader, total=len(data_loader))


def compute_confidence_interval(data, axis=0):
    """95% confidence interval (mean, +/- half-width) over a list of metrics."""
    a = 1.0 * np.array(data)
    m = np.mean(a, axis=axis)
    std = np.std(a, axis=axis)
    pm = 1.96 * (std / np.sqrt(a.shape[axis]))
    return m, pm


def biomedclip_classifier(classnames, template, clip_model):
    """Zero-shot text classifier (class anchors) using the BiomedCLIP tokenizer."""
    with torch.no_grad():
        clip_weights = []
        for classname in classnames:
            classname = classname.replace('_', ' ')
            texts = [t.format(classname) for t in template]
            texts = tokenizer(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            clip_weights.append(class_embedding)
        clip_weights = torch.stack(clip_weights, dim=1).cuda()
    return clip_weights


def pre_load_features(cfg, split, clip_model, loader):
    """Extract (or load cached) image features + labels for one split.

    Loads from the cache only when ``load_pre_feat`` is set *and* the cache
    exists; otherwise it computes the features and writes the cache (so the
    first run on a fresh checkout just works).
    """
    cache_f = cfg['cache_dir'] + "/" + split + "_f.pt"
    cache_l = cfg['cache_dir'] + "/" + split + "_l.pt"

    if cfg.get('load_pre_feat', False) and os.path.exists(cache_f) and os.path.exists(cache_l):
        return torch.load(cache_f), torch.load(cache_l)

    features, labels = [], []
    with torch.no_grad():
        for images, target in tqdm(loader):
            images, target = images.cuda(), target.cuda()
            image_features = clip_model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            features.append(image_features)
            labels.append(target)
    features, labels = torch.cat(features), torch.cat(labels)
    os.makedirs(cfg['cache_dir'], exist_ok=True)
    torch.save(features, cache_f)
    torch.save(labels, cache_l)
    return features, labels


class CfgNode(dict):
    """A dict that also allows attribute-based access to its keys."""

    def __init__(self, init_dict=None, key_list=None, new_allowed=False):
        init_dict = {} if init_dict is None else init_dict
        key_list = [] if key_list is None else key_list
        for k, v in init_dict.items():
            if type(v) is dict:
                init_dict[k] = CfgNode(v, key_list=key_list + [k])
        super(CfgNode, self).__init__(init_dict)

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value

    def __str__(self):
        def _indent(s_, num_spaces):
            s = s_.split("\n")
            if len(s) == 1:
                return s_
            first = s.pop(0)
            s = [(num_spaces * " ") + line for line in s]
            return first + "\n" + "\n".join(s)

        s = []
        for k, v in sorted(self.items()):
            seperator = "\n" if isinstance(v, CfgNode) else " "
            attr_str = "{}:{}{}".format(str(k), seperator, str(v))
            s.append(_indent(attr_str, 2))
        return "\n".join(s)

    def __repr__(self):
        return "{}({})".format(self.__class__.__name__,
                               super(CfgNode, self).__repr__())


def _decode_cfg_value(v):
    if not isinstance(v, str):
        return v
    try:
        v = literal_eval(v)
    except (ValueError, SyntaxError):
        pass
    return v


def _check_and_coerce_cfg_value_type(replacement, original, key, full_key):
    original_type = type(original)
    replacement_type = type(replacement)
    if replacement_type == original_type:
        return replacement
    # a dict replaces a nested section wholesale, e.g. `--opts hp_grid "{...}"`
    if isinstance(original, CfgNode) and isinstance(replacement, dict):
        return CfgNode(replacement)

    def conditional_cast(from_type, to_type):
        if replacement_type == from_type and original_type == to_type:
            return True, to_type(replacement)
        return False, None

    for (from_type, to_type) in [(tuple, list), (list, tuple)]:
        converted, converted_value = conditional_cast(from_type, to_type)
        if converted:
            return converted_value

    raise ValueError(
        "Type mismatch ({} vs. {}) with values ({} vs. {}) for config "
        "key: {}".format(original_type, replacement_type, original,
                         replacement, full_key)
    )


def load_cfg_from_cfg_file(file: str):
    cfg = {}
    assert os.path.isfile(file) and file.endswith('.yaml'), \
        '{} is not a yaml file'.format(file)
    with open(file, 'r') as f:
        cfg_from_file = yaml.safe_load(f)
    for key in cfg_from_file:
        cfg[key] = cfg_from_file[key]
    return CfgNode(cfg)


def merge_cfg_from_list(cfg: CfgNode, cfg_list: List[str]):
    new_cfg = copy.deepcopy(cfg)
    assert len(cfg_list) % 2 == 0, cfg_list
    for full_key, v in zip(cfg_list[0::2], cfg_list[1::2]):
        subkey = full_key.split('.')[-1]
        assert subkey in cfg, 'Non-existent key: {}'.format(full_key)
        value = _decode_cfg_value(v)
        value = _check_and_coerce_cfg_value_type(value, cfg[subkey], subkey, full_key)
        setattr(new_cfg, subkey, value)
    return new_cfg
