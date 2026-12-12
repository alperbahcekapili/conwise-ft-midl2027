"""Trainer registry for medical-domain ConWise-FT.

Pruned to the single method used by this repo. ``main.py`` looks methods up via
``trainers.__dict__[cfg['method']]``, so the class just needs to be importable
here under its name ``ContrastivePlus_BiomedCLIP_v1``.
"""

from .ContrastivePlus.contrastive_plus_biomedclip_1 import ContrastivePlus_BiomedCLIP_v1

__all__ = ["ContrastivePlus_BiomedCLIP_v1"]
