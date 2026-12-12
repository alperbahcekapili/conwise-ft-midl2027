from typing import List

import torch
import torch.nn as nn

from trainers.ContrastivePlus.base_1 import ContrastivePlusBase_v1
from utils import tokenizer as biomedclip_tokenizer


class ContrastivePlus_BiomedCLIP_v1(ContrastivePlusBase_v1):
    """Contrastive+ trainer (BiomedCLIP backbone, v1).

    Same architecture as :class:`ContrastivePlus_BiomedCLIP` but uses the v1
    base, which adds a post-training WiSE-FT alpha scan and tail-SWA on top of
    the projection. See :class:`ContrastivePlusBase_v1` for details.

    Pre-projection features come from ``model.visual.trunk`` (timm ViT-B/16, 768-d);
    BiomedCLIP's own head maps 768 -> 512 to match the text embedding. When no
    pretrained projection head is supplied via ``linear_proj_head_weight_path``,
    we warm-start from that built-in head. The first time the trainer runs, the
    head weights are exported once to :pyattr:`default_proj_init_path` and reused
    by subsequent runs.
    """

    default_proj_init_path = "checkpoints/biomedclip_visual_head_proj.pt"

    def encode_features(self, model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        return model.visual.trunk(images)

    def encode_text_prompts(self, model: nn.Module, texts: List[str]) -> torch.Tensor:
        toks = biomedclip_tokenizer(texts).cuda()
        return model.encode_text(toks)

    def default_proj_init(self, model: nn.Module, in_dim: int, out_dim: int):
        """Pull the (in_dim, out_dim) weight out of BiomedCLIP's built-in vision head."""
        head = getattr(model.visual, 'head', None)
        if head is None:
            return None

        # Walk the head module tree and find a Linear with the right shape.
        candidates = []
        for mod in head.modules() if isinstance(head, nn.Module) else []:
            if isinstance(mod, nn.Linear) and mod.weight.shape == (out_dim, in_dim):
                candidates.append(mod.weight.detach().t().contiguous())

        if not candidates:
            return None
        # Use the last matching Linear (final projection in the head).
        return candidates[-1]
