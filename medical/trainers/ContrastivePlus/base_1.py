import os
import re
import math
import logging
import argparse
import itertools
from collections import deque
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    _TB_AVAILABLE = False

from trainers.method import FSCLIPmethod
from trainers.ContrastivePlus.supcon_loss import SupConLoss
from trainers.prompt_templates import BIOMEDCOOP_TEMPLATES


def _eval_proj(proj_eval, feats, labels, text_weights, scale):
    """Evaluate a (D_in, D_out) projection against (feats, labels) and the text
    classifier. Returns (acc%, ce_loss, preds). Used by the WiSE-FT post-train
    alpha scan in :class:`ContrastivePlusBase_v1`."""
    img    = F.normalize(feats @ proj_eval, dim=-1)
    logits = scale * (img @ text_weights)
    loss   = F.cross_entropy(logits, labels).item()
    preds  = logits.argmax(dim=1)
    acc    = (preds == labels).float().mean().item() * 100.0
    return acc, loss, preds


def _slugify(s: str) -> str:
    s = re.sub(r"\s+", "_", s.strip())
    s = re.sub(r"[^A-Za-z0-9._=/-]+", "-", s)
    return s or "run"


def _macro_prf1(y_true: torch.Tensor, y_pred: torch.Tensor):
    """Macro precision / recall / F1 in [0, 100]. Returns (precision, recall, f1)."""
    yt = y_true.detach().cpu().numpy()
    yp = y_pred.detach().cpu().numpy()
    p, r, f, _ = precision_recall_fscore_support(
        yt, yp, average='macro', zero_division=0,
    )
    return float(p) * 100.0, float(r) * 100.0, float(f) * 100.0


def _get_logger(name: str = "ContrastivePlus") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = _get_logger()


def _load_proj_weights(path: str, expected_shape, device) -> torch.Tensor:
    if not os.path.exists(path):
        raise FileNotFoundError(f"linear_proj_head_weight_path not found: {path}")
    loaded = torch.load(path, map_location=device)
    if isinstance(loaded, dict):
        for k in ("proj", "weight", "state_dict"):
            if k in loaded:
                loaded = loaded[k]
                break
    loaded = loaded.to(dtype=torch.float32, device=device)
    if tuple(loaded.shape) != tuple(expected_shape):
        raise ValueError(
            f"Loaded proj shape {tuple(loaded.shape)} != expected {tuple(expected_shape)}"
        )
    return loaded


class ContrastivePlusBase_v1(FSCLIPmethod):
    """Contrastive+ trainer (v1 extension).

    Extends :class:`ContrastivePlusBase` with two stabilisation tricks that
    target DermaMNIST-style 1-shot collapse:

    * **Post-training WiSE-FT mix.** After training, scan
      ``alpha ∈ {0, 0.1, ..., 1.0}`` over ``proj_eval = (1-α)·proj_init + α·proj``
      and pick the α that maximises val accuracy. ``α=0`` is the pure zero-shot
      head, so this guarantees we never select a projection worse than zero-shot
      on val. The chosen α is logged and used for the reported test metrics.

    * **Tail SWA.** Keep a running average of ``proj`` over the last
      ``swa_tail_epochs`` epochs and include it as an extra candidate in the
      same val-driven mix scan above. Helps smooth out late-epoch noise.

    All other behaviour matches :class:`ContrastivePlusBase`.

    Original docstring follows.

    Learns a linear projection head on top of *pre-projection* frozen image
    features. Objective is CE (against text-classifier weights) + projection
    regularisation + supervised contrastive loss.

    Subclasses override :meth:`encode_features` to return the per-backbone
    pre-projection embedding, and optionally :meth:`default_proj_init` to expose
    the backbone's built-in projection head as a warm-start.
    """

    #: Default path under which the backbone's built-in projection head is cached
    #: when the user does not set ``linear_proj_head_weight_path`` explicitly.
    #: Subclasses set this so the head is exported once and reused thereafter.
    default_proj_init_path: str = None

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.lr             = args['proj_lr']
        self.shot           = args['shots']
        self.batch_size     = args['batch_size']
        self.supcon_lambda  = args['supcon_lambda']
        self.supcon_temp    = args['supcon_temperature']
        self.scale          = args['scale']
        self.optim_name     = args.get('optim', 'adam')
        self.proj_init_path = args.get('linear_proj_head_weight_path', None)
        self.save_proj      = args.get('save_proj', True)
        self.output_dir     = args['output_dir']
        # Number of augmented views per training image. With n_views > 1, the
        # train loader is iterated K times and the resulting feature bank is K*N.
        # This makes SupCon's positive pairs non-empty at shots=1 (same image,
        # different augmentations) and adds within-class pairs at higher shots.
        self.n_views        = int(args.get('n_views', 1))
        # Whether SupCon also gets the class text embeddings as additional
        # samples (one per class, labelled with that class index) on top of the
        # image batch.
        self.text_emb_cont  = bool(args.get('text_emb_cont', False))
        # When True, rebuild text classifier weights from BIOMEDCOOP_TEMPLATES
        # (per-class sentence ensembles) instead of using the single
        # 'a photo of a {}.' template that main.py builds.
        self.use_biomedcoop_templates = bool(args.get('use_biomedcoop_templates', False))
        self.log            = log

        # ---- tensorboard ----------------------------------------------------
        self.tb_enabled = bool(args.get('tensorboard', True)) and _TB_AVAILABLE
        self.tb_logdir  = args.get('tb_logdir', None)
        if args.get('tensorboard', True) and not _TB_AVAILABLE:
            self.log.warning(
                "tensorboard requested but torch.utils.tensorboard is unavailable; "
                "install `tensorboard` to enable logging."
            )

        # ---- eval-only path (base-to-new style) -----------------------------
        # When eval_only is True, forward() skips training entirely and just
        # evaluates the projection loaded from self.proj_path against the
        # current test features + text classifier. main.py sets proj_path per
        # seed; subclasses or callers can also set it directly.
        self.eval_only = bool(args.get('eval_only', False))
        self.proj_path = args.get('proj_path', None)

        # ---- v1 stabilisation knobs -----------------------------------------
        # Number of alpha values to scan in [0, 1] for the WiSE-FT mix.
        # Set 0 to disable (reverts to the trained-only proj behaviour).
        self.wise_alphas = args.get('wise_alphas', None)
        if self.wise_alphas is None:
            self.wise_alphas = [round(x * 0.1, 2) for x in range(0, 11)]
        # Number of final epochs whose proj weights are averaged for SWA.
        # 0 disables tail-SWA (only the trained proj + α-mix is considered).
        self.swa_tail_epochs = int(args.get('swa_tail_epochs', 0))

        # ---- fixed-epoch checkpoints (no early stopping) --------------------
        # Training always runs straight through to max(checkpoint_epochs); the
        # projection is snapshotted + scored at each milestone (no
        # best-over-training val tracking). HP selection is then done
        # independently per checkpoint epoch downstream, matching combos at
        # the same epoch budget against each other.
        self.checkpoint_epochs = args.get('checkpoint_epochs', None) or [20, 30, 40, 50]
        self.checkpoint_epochs = sorted(int(e) for e in self.checkpoint_epochs)

        # ---- hyper-parameter search -----------------------------------------
        # Dict of {name: [values, ...]}; keys not present here use the scalar value.
        self.hp_grid_cfg      = args.get('hp_grid', None) or {}

        # ---- bundle disk cache ----------------------------------------------
        # The feature bundle (train/val/test features, text weights) is fully
        # determined by (dataset, shots, seed, subsample, n_views, clip_model,
        # biomedcoop_flag). The combo-level sweep mutates only training HPs, so
        # we cache the bundle to disk and reload it on subsequent combos with a
        # matching key. main.py sets cfg['cache_dir'] = caches/<DATASET.NAME>.
        self.cache_bundles      = bool(args.get('cache_bundles', True))
        self.bundle_cache_dir   = args.get('cache_dir', None)
        self.clip_model_name    = args.get('clip_model', None)
        self.subsample          = args.get('subsample_classes', 'all')

    # ---- backbone-specific hooks ------------------------------------------

    def encode_features(self, model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """Return the *pre-projection* embedding for a batch of images.

        Default falls back to ``model.encode_image`` (post-projection). Override
        per-backbone to expose the trunk output.
        """
        feats = model.encode_image(images)
        if isinstance(feats, dict):
            feats = feats.get('image_features', feats)
        return feats

    def encode_text_prompts(self, model: nn.Module, texts: List[str]) -> torch.Tensor:
        """Tokenize and encode a list of prompt strings, returning (N, D)
        unnormalised text embeddings on cuda. Subclasses override per-backbone.
        Required when ``use_biomedcoop_templates`` is enabled."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement encode_text_prompts to use "
            f"BIOMEDCOOP_TEMPLATES."
        )

    def _build_biomedcoop_text_weights(
        self, model: nn.Module, classnames: List[str], device,
    ) -> torch.Tensor:
        """Build a (D, C) text classifier by mean-pooling the per-class sentence
        ensemble in :data:`BIOMEDCOOP_TEMPLATES`. Classes without an entry fall
        back to a single 'a photo of a {classname}.' prompt."""
        weights = []
        missing = []
        for cn in classnames:
            key = cn.replace('_', ' ')
            prompts = BIOMEDCOOP_TEMPLATES.get(key)
            if prompts is None:
                missing.append(key)
                prompts = [f"a photo of a {key}."]
            with torch.no_grad():
                emb = self.encode_text_prompts(model, prompts).float()
                emb = emb / emb.norm(dim=-1, keepdim=True)
                mean_emb = emb.mean(dim=0)
                mean_emb = mean_emb / mean_emb.norm()
            weights.append(mean_emb)
        if missing:
            self.log.warning(
                f"BIOMEDCOOP_TEMPLATES has no entry for {len(missing)} class(es): "
                f"{missing}. Used 'a photo of a {{}}' fallback for those."
            )
        return torch.stack(weights, dim=1).to(device)

    def default_proj_init(self, model: nn.Module, in_dim: int, out_dim: int):
        """Return the backbone's built-in projection head as a `(in_dim, out_dim)`
        tensor, or ``None`` if not available. Used when no
        ``linear_proj_head_weight_path`` is provided and dims are not square.
        """
        return None

    # ---- feature extraction ----------------------------------------------

    def _extract_loader(self, loader, model, n_views: int = 1):
        """Extract features for every sample in `loader`. With ``n_views > 1``
        the loader is iterated K times, producing K augmented views per sample
        (assumes the loader's transform is stochastic, e.g. RandomResizedCrop).
        Output shape is (K * N, D) with labels replicated accordingly."""
        if n_views < 1:
            raise ValueError(f"n_views must be >= 1, got {n_views}")
        feats, labs = [], []
        with torch.no_grad():
            for view in range(n_views):
                view_iter = tqdm(loader,
                                 desc=f"extract view {view + 1}/{n_views}" if n_views > 1 else None,
                                 leave=False)
                for images, target in view_iter:
                    images, target = images.cuda(), target.cuda()
                    f = self.encode_features(model, images)
                    f = f / f.norm(dim=-1, keepdim=True)
                    feats.append(f)
                    labs.append(target)
        return torch.cat(feats), torch.cat(labs)

    def _extract_test_features(self, test_features, test_labels, test_loader, model, device):
        """test_features is already extracted by the framework using
        ``model.encode_image`` (post-projection). When our trunk dim differs we
        need to re-extract pre-projection features from the test loader.
        """
        if test_loader is None:
            return test_features.float().to(device), test_labels.to(device)
        feats, labs = self._extract_loader(test_loader, model)
        return feats.float(), labs

    # ---- projection initialisation ---------------------------------------

    def _save_proj_to(self, path: str, proj: torch.Tensor) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(proj.detach().cpu(), path)

    def _init_proj(self, in_dim: int, out_dim: int, model: nn.Module, device) -> torch.Tensor:
        expected_shape = (in_dim, out_dim)
        print(f"Projection init: target shape {expected_shape} (in_dim={in_dim}, out_dim={out_dim})")

        # 1) explicit user-supplied path wins
        if self.proj_init_path not in (None, "", "None", "null"):
            print(f"Loading projection head from user-supplied path: {self.proj_init_path}")
            w = _load_proj_weights(self.proj_init_path, expected_shape, device)
            print("Projection head loaded from user path.")
            return w

        # 2) backbone default cache path: load if present, otherwise export
        default_path = self.default_proj_init_path
        if default_path:
            if os.path.exists(default_path):
                print(f"Loading projection head from default cache: {default_path}")
                w = _load_proj_weights(default_path, expected_shape, device)
                print("Projection head loaded from default cache.")
                return w

            print(
                f"Default projection cache not found at {default_path}; "
                f"attempting to export from backbone's built-in head."
            )
            extracted = self.default_proj_init(model, in_dim, out_dim)
            if extracted is not None:
                extracted = extracted.to(dtype=torch.float32, device=device)
                if tuple(extracted.shape) != expected_shape:
                    raise ValueError(
                        f"default_proj_init returned shape {tuple(extracted.shape)} "
                        f"!= expected {expected_shape}"
                    )
                self._save_proj_to(default_path, extracted)
                print(f"Exported backbone projection head -> {default_path}")
                return extracted
            self.log.warning(
                f"default_proj_init() returned None for {type(self).__name__}; "
                f"falling back to identity / error path."
            )

        # 3) fall back to identity when shapes are square
        if in_dim == out_dim:
            print("Initialising projection head as identity matrix.")
            return torch.eye(in_dim, dtype=torch.float32, device=device)

        # 4) try default_proj_init without caching (no default_path configured)
        extracted = self.default_proj_init(model, in_dim, out_dim)
        if extracted is not None:
            extracted = extracted.to(dtype=torch.float32, device=device)
            if tuple(extracted.shape) != expected_shape:
                raise ValueError(
                    f"default_proj_init returned shape {tuple(extracted.shape)} "
                    f"!= expected {expected_shape}"
                )
            print("Using backbone's built-in projection head (not cached).")
            return extracted

        raise ValueError(
            f"Cannot initialise projection of shape {expected_shape}: "
            f"dims are not square and no `linear_proj_head_weight_path` was "
            f"provided. Either set `linear_proj_head_weight_path` in the config "
            f"or implement `default_proj_init` for this backbone."
        )

    # ---- single training run ---------------------------------------------

    # Sweep keys split into two groups:
    #   TRAIN_HP_KEYS — passed straight into `_train_one`.
    #   EXTRACT_HP_KEYS — affect the cached feature bundle. The sweep driver
    #     keys its bundle cache by these, so different values re-extract.
    TRAIN_HP_KEYS: Tuple[str, ...] = (
        'proj_lr', 'supcon_lambda', 'supcon_temperature',
        'scale', 'optim', 'text_emb_cont',
    )
    EXTRACT_HP_KEYS: Tuple[str, ...] = (
        'n_views',
    )
    HP_KEYS: Tuple[str, ...] = TRAIN_HP_KEYS + EXTRACT_HP_KEYS

    def _compute_train_step_loss(self, *, img, labels, logits, text_weights_,
                                 supcon, supcon_lambda, text_emb_bank,
                                 text_emb_labels):
        """Compute one training step's loss.

        Default = the headline objective ``CE + supcon_lambda * SupCon``.
        Subclasses override this to swap the auxiliary term (e.g. the
        loss-function ablation). Returns ``(total, ce_scalar, aux_scalar)``
        where ``ce_scalar`` / ``aux_scalar`` feed the per-epoch logging.
        """
        loss_ce = F.cross_entropy(logits, labels)
        if text_emb_bank is not None:
            sc_feats  = torch.cat([img, text_emb_bank], dim=0)
            sc_labels = torch.cat([labels, text_emb_labels], dim=0)
        else:
            sc_feats  = img
            sc_labels = labels
        loss_sc = supcon_lambda * supcon(sc_feats, sc_labels)
        return loss_ce + loss_sc, loss_ce, loss_sc

    def _train_one(
        self,
        *,
        features: torch.Tensor,
        labels: torch.Tensor,
        val_features: torch.Tensor,
        val_labels: torch.Tensor,
        test_features_: torch.Tensor,
        test_labels_: torch.Tensor,
        text_weights_: torch.Tensor,
        proj_init: torch.Tensor,
        epochs: int,
        proj_lr: float,
        supcon_lambda: float,
        supcon_temperature: float,
        scale: float,
        optim: str,
        device: str,
        text_emb_cont: bool = False,
        tag: str = "",
        checkpoint_epochs: Optional[List[int]] = None,
    ) -> Dict[int, Dict]:
        """Train one (hp-combo) pass straight through ``epochs`` with no early
        stopping / best-over-training tracking. Snapshot + score the
        projection at each milestone in ``checkpoint_epochs`` (defaults to
        ``self.checkpoint_epochs``). Returns ``{epoch: result_dict}``."""
        if checkpoint_epochs is None:
            checkpoint_epochs = self.checkpoint_epochs
        checkpoint_epochs = sorted(int(e) for e in checkpoint_epochs)

        proj        = nn.Parameter(proj_init.clone())
        proj_anchor = proj_init.detach().clone()

        supcon = SupConLoss(temperature=supcon_temperature)
        if optim.lower() == 'sgd':
            optimizer = torch.optim.SGD([proj], lr=proj_lr, momentum=0.9)
        else:
            optimizer = torch.optim.Adam([proj], lr=proj_lr)

        N = features.shape[0]
        B = min(self.batch_size, N)
        steps_per_epoch = max(1, N // B)
        print(f"Training with N={N} samples, batch size {B}, steps/epoch {steps_per_epoch}")

        last_total     = 0.0
        min_val_loss   = float('inf')   # min val CE seen so far (diagnostic only)
        swa_buffer      = (
            deque(maxlen=self.swa_tail_epochs) if self.swa_tail_epochs > 0 else None
        )
        checkpoints: Dict[int, Dict] = {}

        prefix = f"[{tag}] " if tag else ""
        print(
            f"{prefix}train start: N={N}, B={B}, steps/epoch={steps_per_epoch}, "
            f"epochs={epochs}, proj_lr={proj_lr}, optim={optim}, scale={scale}, "
            f"supcon_lambda={supcon_lambda}, "
            f"supcon_temp={supcon_temperature}, text_emb_cont={text_emb_cont}"
        )

        writer = None
        if self.tb_enabled:
            base_dir = self.tb_logdir or os.path.join(self.output_dir, "tensorboard")
            run_name = _slugify(tag) if tag else f"shots{self.shot}"
            tb_dir = os.path.join(base_dir, run_name)
            os.makedirs(tb_dir, exist_ok=True)
            writer = SummaryWriter(log_dir=tb_dir)
            hparams = {
                'proj_lr': proj_lr,
                'supcon_lambda': supcon_lambda,
                'supcon_temperature': supcon_temperature,
                'scale': scale, 'optim': optim,
                'text_emb_cont': int(text_emb_cont),
                'batch_size': B, 'epochs': epochs, 'shots': self.shot,
                'n_views': self.n_views,
            }
            try:
                writer.add_text("config", str(hparams), 0)
            except Exception:
                pass
            print(f"{prefix}tensorboard logdir: {tb_dir}")
        if text_emb_cont:
            # text_weights_ has shape (D, C); each column is a class text
            # embedding. Build a (C, D) bank and label each row with its class
            # index so SupCon treats image features and the class text
            # embedding as positives.
            text_emb_bank   = F.normalize(text_weights_.T, dim=-1).detach()
            text_emb_labels = torch.arange(text_emb_bank.shape[0], device=device)
        else:
            text_emb_bank   = None
            text_emb_labels = None
        for epoch in range(epochs):
            perm   = torch.randperm(N, device=device)
            f_shuf = features[perm]
            y_shuf = labels[perm]

            ep_ce = ep_sc = ep_tot = 0.0
            for i in range(steps_per_epoch):
                x_b = f_shuf[i * B:(i + 1) * B]
                y_b = y_shuf[i * B:(i + 1) * B]

                optimizer.zero_grad(set_to_none=True)
                img      = F.normalize(x_b @ proj, dim=-1)
                logits   = scale * (img @ text_weights_)
                total, loss_ce, loss_sc = self._compute_train_step_loss(
                    img=img, labels=y_b, logits=logits,
                    text_weights_=text_weights_, supcon=supcon,
                    supcon_lambda=supcon_lambda,
                    text_emb_bank=text_emb_bank, text_emb_labels=text_emb_labels,
                )
                total.backward()
                optimizer.step()

                ep_ce  += loss_ce.item()
                ep_sc  += loss_sc.item()
                ep_tot += total.item()

            S = steps_per_epoch
            ep_ce  /= S
            ep_sc  /= S
            ep_tot /= S
            last_total = ep_tot

            with torch.no_grad():
                v_img     = F.normalize(val_features @ proj, dim=-1)
                v_logits  = scale * (v_img @ text_weights_)
                val_loss  = F.cross_entropy(v_logits, val_labels).item()
                acc_val   = (v_logits.argmax(dim=1) == val_labels).float().mean().item() * 100.0

            min_val_loss = min(min_val_loss, val_loss)

            self.log.debug(
                f"{prefix}epoch {epoch:3d} | ce {ep_ce:.4f} | "
                f"supcon {ep_sc:.4f} | total {ep_tot:.4f} | "
                f"val_acc {acc_val:.2f} | val_loss {val_loss:.4f}"
            )

            if writer is not None:
                writer.add_scalar("train/loss_ce",      ep_ce,  epoch)
                writer.add_scalar("train/loss_supcon",  ep_sc,  epoch)
                writer.add_scalar("train/loss_total",   ep_tot, epoch)
                writer.add_scalar("val/loss",           val_loss, epoch)
                writer.add_scalar("val/acc",            acc_val,  epoch)

            # tail-SWA accumulation: sliding window of the last swa_tail_epochs
            # completed epochs (so every checkpoint sees a correctly-windowed
            # tail, not just the run's final swa_tail_epochs).
            if swa_buffer is not None:
                swa_buffer.append(proj.detach().clone())

            epoch_num = epoch + 1  # 1-indexed completed-epoch count
            if epoch_num in checkpoint_epochs:
                ckpt = self._checkpoint_one(
                    proj=proj, proj_anchor_dev=proj_anchor.to(device),
                    swa_buffer=swa_buffer,
                    val_features=val_features, val_labels=val_labels,
                    test_features_=test_features_, test_labels_=test_labels_,
                    text_weights_=text_weights_, scale=scale,
                    last_total=last_total, min_val_loss=min_val_loss,
                )
                checkpoints[epoch_num] = ckpt
                print(
                    f"{prefix}[epoch {epoch_num}] WiSE-FT mix: "
                    f"alpha={ckpt['wise_alpha']} candidate={ckpt['wise_candidate']} -> "
                    f"val_acc={ckpt['val']:.2f}, test_acc={ckpt['test']:.2f}, "
                    f"test_f1={ckpt['test_macro_f1']:.2f} "
                    f"(pre-mix test_acc={ckpt['pre_mix_test']:.2f})"
                )
                if writer is not None:
                    writer.add_scalar("checkpoint/val_acc",  ckpt['val'],  epoch)
                    writer.add_scalar("checkpoint/test_acc", ckpt['test'], epoch)
                    writer.add_scalar("checkpoint/alpha",    ckpt['wise_alpha'], epoch)

        if writer is not None:
            writer.flush()
            writer.close()

        return checkpoints

    @torch.no_grad()
    def _checkpoint_one(self, *, proj: nn.Parameter, proj_anchor_dev: torch.Tensor,
                        swa_buffer, val_features: torch.Tensor, val_labels: torch.Tensor,
                        test_features_: torch.Tensor, test_labels_: torch.Tensor,
                        text_weights_: torch.Tensor, scale: float,
                        last_total: float, min_val_loss: float) -> Dict:
        """WiSE-FT alpha scan against ``{current, swa_tail}`` for the *current*
        projection (no best-over-training tracking) -- the single-combo analogue
        of :meth:`BatchedFewShotProjectionRoutine_v2.checkpoint`."""
        cur_proj = proj.detach().clone()
        cur_acc, cur_loss, _ = _eval_proj(
            cur_proj, val_features, val_labels, text_weights_, scale,
        )
        pm_acc, _, pm_preds = _eval_proj(
            cur_proj, test_features_, test_labels_, text_weights_, 1.0,
        )
        pm_prec, pm_rec, pm_f1 = _macro_prf1(test_labels_, pm_preds)

        candidates = [('current', cur_proj)]
        if swa_buffer is not None and len(swa_buffer) > 0:
            swa_mean = torch.stack(list(swa_buffer), dim=0).mean(dim=0)
            candidates.append(('swa_tail', swa_mean))

        best_mix = {
            'val_acc': -1.0, 'val_loss': float('inf'),
            'test_acc': float(pm_acc), 'test_f1': float(pm_f1),
            'test_prec': float(pm_prec), 'test_rec': float(pm_rec),
            'alpha': 1.0, 'candidate': 'current', 'proj_eval': cur_proj.clone(),
        }
        for cand_name, cand_proj in candidates:
            cand_proj = cand_proj.to(cur_proj.device)
            for alpha in self.wise_alphas:
                proj_eval = (1.0 - float(alpha)) * proj_anchor_dev + float(alpha) * cand_proj
                v_acc, v_loss, _ = _eval_proj(
                    proj_eval, val_features, val_labels, text_weights_, scale,
                )
                if v_acc > best_mix['val_acc'] or (
                    v_acc == best_mix['val_acc']
                    and v_loss < best_mix['val_loss']
                ):
                    t_acc, _, t_preds = _eval_proj(
                        proj_eval, test_features_, test_labels_, text_weights_, 1.0,
                    )
                    t_prec, t_rec, t_f1 = _macro_prf1(test_labels_, t_preds)
                    best_mix.update({
                        'val_acc': float(v_acc), 'val_loss': float(v_loss),
                        'test_acc': float(t_acc),
                        'test_f1':  float(t_f1),
                        'test_prec': float(t_prec),
                        'test_rec':  float(t_rec),
                        'alpha': float(alpha), 'candidate': cand_name,
                        'proj_eval': proj_eval.clone(),
                    })

        # If the mix beat the raw current proj on val, take it.
        used_mix = best_mix['val_acc'] >= float(cur_acc)
        if used_mix:
            final_val   = best_mix['val_acc']
            final_test  = best_mix['test_acc']
            final_f1    = best_mix['test_f1']
            final_prec  = best_mix['test_prec']
            final_rec   = best_mix['test_rec']
            final_vloss = best_mix['val_loss']
            final_proj  = best_mix['proj_eval'].detach().clone()
        else:
            final_val   = float(cur_acc)
            final_test  = float(pm_acc)
            final_f1    = float(pm_f1)
            final_prec  = float(pm_prec)
            final_rec   = float(pm_rec)
            final_vloss = float(cur_loss)
            final_proj  = cur_proj

        return {
            'val':              final_val,
            'val_loss_at_best': final_vloss,
            'best_val_loss':    min_val_loss,
            'test':             final_test,
            'test_macro_f1':    final_f1,
            'test_precision':   final_prec,
            'test_recall':      final_rec,
            'proj':             final_proj,
            'proj_pre':         cur_proj.detach().cpu(),
            'last_loss':        last_total,
            'wise_alpha':       best_mix['alpha'],
            'wise_candidate':   best_mix['candidate'],
            'used_mix':         used_mix,
            'pre_mix_test':     float(pm_acc),
        }

    # ---- HP search --------------------------------------------------------

    def resolve_hp_grid(self) -> List[Dict]:
        """Build a list of param-dicts to sweep (cartesian product)."""
        scalar_defaults = {
            'proj_lr':            self.lr,
            'supcon_lambda':      self.supcon_lambda,
            'supcon_temperature': self.supcon_temp,
            'scale':              self.scale,
            'optim':              self.optim_name,
            'n_views':            self.n_views,
            'text_emb_cont':      self.text_emb_cont,
        }

        # Pull sweep axes from hp_grid (preferred) or from scalar values
        # that the user passed as a list directly under the top-level cfg.
        sweep_axes: Dict[str, List] = {}
        for key in self.HP_KEYS:
            vals = self.hp_grid_cfg.get(key, None)
            if vals is None:
                continue
            if not isinstance(vals, (list, tuple)):
                vals = [vals]
            sweep_axes[key] = list(vals)

        if not sweep_axes:
            return [scalar_defaults]

        keys  = list(sweep_axes.keys())
        grid  = list(itertools.product(*[sweep_axes[k] for k in keys]))
        combos = []
        for combo in grid:
            c = dict(scalar_defaults)
            for k, v in zip(keys, combo):
                c[k] = v
            combos.append(c)
        return combos

    @staticmethod
    def combo_tag(combo: Dict, idx: int, total: int) -> str:
        bits = [f"{k}={combo[k]}" for k in
                ('proj_lr', 'supcon_lambda', 'supcon_temperature',
                 'scale', 'optim', 'text_emb_cont')]
        return f"hp {idx + 1}/{total} | " + " ".join(bits)

    # ---- feature bundle (extract once, reuse across combos) --------------

    def _bundle_cache_path(self, n_views: int, has_train: bool, has_val: bool) -> Optional[str]:
        """Disk cache path for the feature bundle, keyed by everything that
        affects its contents. Returns None when caching is disabled or the
        seed cannot be inferred from ``self.output_dir`` (e.g. sweep mode,
        which already has a RAM cache)."""
        if not self.cache_bundles or not self.bundle_cache_dir:
            return None
        m = re.search(r'seed(\d+)', self.output_dir or '')
        if not m:
            return None
        seed = int(m.group(1))
        sub  = _slugify(str(self.subsample or 'all'))
        clip_name = _slugify(str(self.clip_model_name or 'unk'))
        fname = (
            f"shots{self.shot}_seed{seed}_sub{sub}_nv{int(n_views)}"
            f"_tr{int(bool(has_train))}_va{int(bool(has_val))}"
            f"_clip{clip_name}_bmc{int(self.use_biomedcoop_templates)}.pt"
        )
        return os.path.join(self.bundle_cache_dir, 'bundles', fname)

    def extract_bundle(self,
                       train_loader,
                       val_loader,
                       test_features: torch.Tensor,
                       test_labels: torch.Tensor,
                       text_weights: torch.Tensor,
                       model: nn.Module,
                       test_loader=None,
                       n_views: int = None,
                       classnames: Optional[List[str]] = None) -> Dict:
        """Run feature extraction + projection init once for a
        (dataset, seed, n_views) tuple. The returned bundle is the only thing
        :meth:`train_with_combo` needs and is safe to keep around in RAM across
        HP combos that share the same ``n_views``."""
        device = "cuda"
        if n_views is None:
            n_views = self.n_views

        has_train = train_loader is not None
        has_val   = val_loader is not None
        cache_path = self._bundle_cache_path(n_views, has_train, has_val)
        if cache_path and os.path.exists(cache_path):
            print(f"[bundle cache] loading {cache_path}")
            payload = torch.load(cache_path, map_location='cpu')
            features = payload.get('features')
            labels   = payload.get('labels')
            val_features = payload.get('val_features')
            val_labels   = payload.get('val_labels')
            test_features_ = payload['test_features_'].float().to(device)
            test_labels_   = payload['test_labels_'].to(device)
            text_weights_  = payload['text_weights_'].float().to(device)
            if features is not None:
                features = features.float().to(device)
                labels   = labels.to(device)
            if val_features is not None:
                val_features = val_features.float().to(device)
                val_labels   = val_labels.to(device)
            in_dim = features.shape[1] if features is not None else test_features_.shape[1]
            out_dim = text_weights_.shape[0]
            proj_init = self._init_proj(in_dim, out_dim, model, device)
            print(
                f"Projection init ready: shape={tuple(proj_init.shape)}, "
                f"||proj||_F={proj_init.norm().item():.4f}"
            )
            return dict(
                features=features, labels=labels,
                val_features=val_features, val_labels=val_labels,
                test_features_=test_features_, test_labels_=test_labels_,
                text_weights_=text_weights_, proj_init=proj_init, device=device,
            )

        if train_loader is not None:
            print(
                f"Extracting visual features from train set ({n_views} view(s) per image)."
            )
            features, labels = self._extract_loader(train_loader, model, n_views=n_views)
            print(f"Train features: {tuple(features.shape)}, labels: {tuple(labels.shape)}")
            features = features.float()
        else:
            features = None
            labels = None

        if val_loader is not None:
            print("Extracting visual features and labels from val set.")
            val_features, val_labels = self._extract_loader(val_loader, model, n_views=1)
            print(f"Val features: {tuple(val_features.shape)}, labels: {tuple(val_labels.shape)}")
            val_features  = val_features.float()
            val_labels    = val_labels.to(device)
        else:
            val_features = None
            val_labels = None
        text_weights_ = text_weights.float().to(device)

        if self.use_biomedcoop_templates:
            if classnames is None:
                raise ValueError(
                    "use_biomedcoop_templates=True but classnames was not passed "
                    "to extract_bundle. Update the call site to forward classnames."
                )
            print(
                f"Rebuilding text weights from BIOMEDCOOP_TEMPLATES for "
                f"{len(classnames)} class(es)."
            )
            text_weights_ = self._build_biomedcoop_text_weights(
                model, classnames, device
            ).float()

        out_dim = text_weights_.shape[0]

        if features is not None:
            in_dim = features.shape[1]
            if test_features.shape[1] != in_dim:
                print(
                    f"Framework test features have dim {test_features.shape[1]} but "
                    f"trunk dim is {in_dim}; re-extracting test features from test loader."
                )
                test_features_, test_labels_ = self._extract_test_features(
                    test_features, test_labels, test_loader, model, device
                )
            else:
                test_features_ = test_features.float().to(device)
                test_labels_   = test_labels.to(device)
        else:
            # eval-only: no train features to infer in_dim from. Always
            # re-extract test from the loader so we land on the pre-projection
            # trunk dim (matches the saved proj's expected input shape).
            if test_loader is None:
                raise ValueError(
                    "eval-only extract_bundle requires test_loader to "
                    "re-extract pre-projection test features."
                )
            test_features_, test_labels_ = self._extract_loader(test_loader, model, n_views=1)
            in_dim = test_features_.shape[1]
        test_features_ = test_features_.float()
        test_labels_   = test_labels_.to(device)
        print(f"Test features: {tuple(test_features_.shape)}")

        proj_init = self._init_proj(in_dim, out_dim, model, device)
        print(
            f"Projection init ready: shape={tuple(proj_init.shape)}, "
            f"||proj||_F={proj_init.norm().item():.4f}"
        )

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            payload = {
                'features':       features.detach().cpu() if features is not None else None,
                'labels':         labels.detach().cpu()   if labels   is not None else None,
                'val_features':   val_features.detach().cpu() if val_features is not None else None,
                'val_labels':     val_labels.detach().cpu()   if val_labels   is not None else None,
                'test_features_': test_features_.detach().cpu(),
                'test_labels_':   test_labels_.detach().cpu(),
                'text_weights_':  text_weights_.detach().cpu(),
            }
            tmp_path = cache_path + ".tmp"
            torch.save(payload, tmp_path)
            os.replace(tmp_path, cache_path)
            print(f"[bundle cache] saved {cache_path}")

        return dict(
            features=features, labels=labels,
            val_features=val_features, val_labels=val_labels,
            test_features_=test_features_, test_labels_=test_labels_,
            text_weights_=text_weights_, proj_init=proj_init, device=device,
        )

    def train_with_combo(self, bundle: Dict, combo: Dict,
                         checkpoint_epochs: Optional[List[int]] = None,
                         tag: str = "") -> Dict[int, Dict]:
        """Train one combo on a precomputed bundle. ``combo`` may include
        EXTRACT_HP_KEYS (e.g. n_views) — those are dropped here since the
        caller has already used them to pick the right bundle. Returns
        ``{epoch: result_dict}`` for each milestone in ``checkpoint_epochs``
        (defaults to ``self.checkpoint_epochs``)."""
        if checkpoint_epochs is None:
            checkpoint_epochs = self.checkpoint_epochs
        epochs = max(int(e) for e in checkpoint_epochs)
        train_combo = {k: v for k, v in combo.items() if k in self.TRAIN_HP_KEYS}
        return self._train_one(epochs=epochs, tag=tag, checkpoint_epochs=checkpoint_epochs,
                               **train_combo, **bundle)

    # ---- batched HP-grid training (combos trained simultaneously) --------

    @staticmethod
    def _batched_supcon(feats: torch.Tensor,
                        labels: torch.Tensor,
                        temperature: torch.Tensor) -> torch.Tensor:
        """SupCon loss for ``H`` combos at once. Vectorised, 1:1 with
        :class:`trainers.ContrastivePlus.supcon_loss.SupConLoss` (the labels +
        row-max-stabilised path); labels are shared across the combo axis.

        Args:
            feats:       ``(H, B, D)`` L2-normalised features.
            labels:      ``(B,)`` integer labels (shared by every combo).
            temperature: ``(H,)`` per-combo temperature.
        Returns:
            ``(H,)`` per-combo loss.
        """
        H, B, _ = feats.shape
        logits = torch.bmm(feats, feats.transpose(1, 2)) / temperature.view(H, 1, 1)
        logits = logits - logits.max(dim=2, keepdim=True).values.detach()

        self_mask = torch.eye(B, device=feats.device)
        lab = labels.contiguous().view(-1, 1)
        mask = torch.eq(lab, lab.T).float()
        pos_mask = mask * (1.0 - self_mask)              # (B, B)
        neg_mask = (1.0 - self_mask).unsqueeze(0)        # (1, B, B)

        exp_logits = torch.exp(logits) * neg_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=2, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)                  # (B,)
        valid = pos_count > 0
        if not valid.any():
            return torch.zeros(H, device=feats.device, dtype=feats.dtype)
        mean_log_prob_pos = (pos_mask.unsqueeze(0) * log_prob).sum(dim=2) / pos_count.clamp_min(1.0)
        return -mean_log_prob_pos[:, valid].mean(dim=1)  # (H,)

    def train_with_combo_grid(self, bundle: Dict, combos: List[Dict],
                              checkpoint_epochs: Optional[List[int]] = None,
                              tag: str = "") -> Dict[int, List[Dict]]:
        """Train every combo in ``combos`` on a shared ``bundle`` in one batched
        pass and return ``{epoch: [result dict, ...]}`` (grid order) for each
        milestone in ``checkpoint_epochs`` (defaults to
        ``self.checkpoint_epochs``).

        All combos must share the bundle's ``n_views`` (the caller groups by it).
        Combos that the batched path can't represent (non-Adam optimiser or
        ``text_emb_cont=True``) transparently fall back to the per-combo loop, so
        results are always correct.
        """
        if checkpoint_epochs is None:
            checkpoint_epochs = self.checkpoint_epochs
        checkpoint_epochs = sorted(int(e) for e in checkpoint_epochs)
        if not combos:
            return {ep: [] for ep in checkpoint_epochs}
        batchable = all(
            str(c.get('optim', self.optim_name)).lower() == 'adam'
            and not bool(c.get('text_emb_cont', self.text_emb_cont))
            for c in combos
        )
        if not batchable:
            per_combo = [self.train_with_combo(bundle, c, checkpoint_epochs=checkpoint_epochs, tag=tag)
                        for c in combos]
            return {ep: [pc[ep] for pc in per_combo] for ep in checkpoint_epochs}
        return self._train_grid(bundle=bundle, combos=combos,
                                 checkpoint_epochs=checkpoint_epochs, tag=tag)

    def _train_grid(self, *, bundle: Dict, combos: List[Dict],
                    checkpoint_epochs: List[int], tag: str = "") -> Dict[int, List[Dict]]:
        """Vectorised analogue of :meth:`_train_one` over ``H = len(combos)``
        stacked projections (batched matmuls + a hand-rolled vectorised Adam
        with per-combo lr). Per-combo loss/grad/Adam are independent, so each
        combo's result is identical to training it alone. Trains straight
        through to ``max(checkpoint_epochs)`` with no early stopping; snapshots
        + scores every combo at each milestone."""
        epochs = max(checkpoint_epochs)
        device         = bundle['device']
        features       = bundle['features']
        labels         = bundle['labels']
        val_features   = bundle['val_features']
        val_labels     = bundle['val_labels']
        test_features_ = bundle['test_features_']
        test_labels_   = bundle['test_labels_']
        text_weights_  = bundle['text_weights_']
        proj_init      = bundle['proj_init'].detach().to(device)

        H = len(combos)
        proj_anchor = proj_init.clone()

        # Per-combo scalars (Adam betas/eps fixed to torch.optim.Adam defaults
        # so this matches the eager `_train_one` update exactly).
        lr    = torch.tensor([float(c['proj_lr']) for c in combos],
                             device=device).view(H, 1, 1)
        lam   = torch.tensor([float(c['supcon_lambda']) for c in combos],
                             device=device)
        temp  = torch.tensor([float(c['supcon_temperature']) for c in combos],
                             device=device)
        scale = torch.tensor([float(c.get('scale', self.scale)) for c in combos],
                             device=device).view(H, 1, 1)
        b1, b2, eps = 0.9, 0.999, 1e-8

        P = proj_init.unsqueeze(0).repeat(H, 1, 1).clone().requires_grad_(True)
        adam_m = torch.zeros_like(P)
        adam_v = torch.zeros_like(P)
        adam_t = 0

        N = features.shape[0]
        B = min(self.batch_size, N)
        steps_per_epoch = max(1, N // B)
        C = text_weights_.shape[1]
        Nv = val_features.shape[0]

        prefix = f"[{tag}] " if tag else ""
        print(f"{prefix}grid train: H={H} combos, N={N}, B={B}, "
              f"steps/epoch={steps_per_epoch}, epochs={epochs}")

        min_val_loss = torch.full((H,), float('inf'), device=device)  # diagnostic only
        swa_buffer   = (
            deque(maxlen=self.swa_tail_epochs) if self.swa_tail_epochs > 0 else None
        )
        last_total   = torch.zeros(H, device=device)
        checkpoints: Dict[int, List[Dict]] = {}

        for epoch in range(epochs):
            perm   = torch.randperm(N, device=device)
            f_shuf = features[perm]
            y_shuf = labels[perm]

            ep_tot = torch.zeros(H, device=device)
            for i in range(steps_per_epoch):
                x_b = f_shuf[i * B:(i + 1) * B]
                y_b = y_shuf[i * B:(i + 1) * B]
                bs  = y_b.numel()

                img    = F.normalize(torch.matmul(x_b, P), dim=-1)        # (H,bs,Dout)
                logits = scale * torch.matmul(img, text_weights_)         # (H,bs,C)
                ce_h = F.cross_entropy(
                    logits.reshape(H * bs, C), y_b.repeat(H), reduction='none',
                ).reshape(H, bs).mean(1)
                sc_h = lam * self._batched_supcon(img, y_b, temp)
                total_h = ce_h + sc_h
                loss = total_h.sum()

                grad, = torch.autograd.grad(loss, P)
                adam_t += 1
                adam_m.mul_(b1).add_(grad, alpha=1.0 - b1)
                adam_v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                bc1 = 1.0 - b1 ** adam_t
                bc2 = 1.0 - b2 ** adam_t
                denom = (adam_v.sqrt() / math.sqrt(bc2)).add_(eps)
                P.data.add_(-(lr / bc1) * adam_m / denom)
                with torch.no_grad():
                    ep_tot += total_h.detach()
            last_total = ep_tot / steps_per_epoch

            with torch.no_grad():
                v_img    = F.normalize(torch.matmul(val_features, P), dim=-1)
                v_logits = scale * torch.matmul(v_img, text_weights_)     # (H,Nv,C)
                val_loss = F.cross_entropy(
                    v_logits.reshape(H * Nv, C), val_labels.repeat(H),
                    reduction='none',
                ).reshape(H, Nv).mean(1)
                acc_val = (v_logits.argmax(-1) == val_labels).float().mean(1) * 100.0

            min_val_loss = torch.minimum(min_val_loss, val_loss)

            if swa_buffer is not None:
                swa_buffer.append(P.detach().clone())

            epoch_num = epoch + 1  # 1-indexed completed-epoch count
            if epoch_num in checkpoint_epochs:
                checkpoints[epoch_num] = self._checkpoint_grid_one(
                    P=P, proj_anchor=proj_anchor, swa_buffer=swa_buffer,
                    val_features=val_features, val_labels=val_labels,
                    test_features_=test_features_, test_labels_=test_labels_,
                    text_weights_=text_weights_, scale=scale,
                    last_total=last_total, min_val_loss=min_val_loss,
                )
                print(f"{prefix}[epoch {epoch_num}] grid checkpoint done ({H} combos).")

        return checkpoints

    @torch.no_grad()
    def _checkpoint_grid_one(self, *, P: torch.Tensor, proj_anchor: torch.Tensor,
                             swa_buffer, val_features: torch.Tensor, val_labels: torch.Tensor,
                             test_features_: torch.Tensor, test_labels_: torch.Tensor,
                             text_weights_: torch.Tensor, scale: torch.Tensor,
                             last_total: torch.Tensor, min_val_loss: torch.Tensor) -> List[Dict]:
        """WiSE-FT alpha scan against ``{current, swa_tail}`` for every combo's
        *current* projection (no best-over-training tracking) -- the batched
        analogue of :meth:`_checkpoint_one`."""
        H = P.shape[0]
        cur_proj = P.detach().clone()
        cur_acc  = torch.zeros(H, device=P.device)
        cur_loss = torch.zeros(H, device=P.device)
        for h in range(H):
            a, l, _ = _eval_proj(
                cur_proj[h], val_features, val_labels, text_weights_, float(scale[h].item()))
            cur_acc[h], cur_loss[h] = a, l

        swa_mean = None
        if swa_buffer is not None and len(swa_buffer) > 0:
            swa_mean = torch.stack(list(swa_buffer), dim=0).mean(dim=0)

        results: List[Dict] = []
        for h in range(H):
            sc_h = float(scale[h].item())
            # pre-mix reference: raw current-epoch proj on test.
            pm_acc, _, pm_preds = _eval_proj(
                cur_proj[h], test_features_, test_labels_, text_weights_, 1.0)
            pm_prec, pm_rec, pm_f1 = _macro_prf1(test_labels_, pm_preds)

            candidates = [('current', cur_proj[h])]
            if swa_mean is not None:
                candidates.append(('swa_tail', swa_mean[h]))

            best_mix = {
                'val_acc': -1.0, 'val_loss': float('inf'),
                'test_acc': float(pm_acc), 'test_f1': float(pm_f1),
                'test_prec': float(pm_prec), 'test_rec': float(pm_rec),
                'alpha': 1.0, 'candidate': 'current',
                'proj_eval': cur_proj[h].clone(),
            }
            for cand_name, cand_proj in candidates:
                for alpha in self.wise_alphas:
                    a = float(alpha)
                    proj_eval = (1.0 - a) * proj_anchor + a * cand_proj
                    v_acc, v_loss, _ = _eval_proj(
                        proj_eval, val_features, val_labels, text_weights_, sc_h)
                    if v_acc > best_mix['val_acc'] or (
                        v_acc == best_mix['val_acc'] and v_loss < best_mix['val_loss']
                    ):
                        t_acc, _, t_preds = _eval_proj(
                            proj_eval, test_features_, test_labels_, text_weights_, 1.0)
                        t_prec, t_rec, t_f1 = _macro_prf1(test_labels_, t_preds)
                        best_mix.update({
                            'val_acc': float(v_acc), 'val_loss': float(v_loss),
                            'test_acc': float(t_acc), 'test_f1': float(t_f1),
                            'test_prec': float(t_prec), 'test_rec': float(t_rec),
                            'alpha': a, 'candidate': cand_name,
                            'proj_eval': proj_eval.clone(),
                        })

            used_mix = best_mix['val_acc'] >= float(cur_acc[h].item())
            if used_mix:
                final_val, final_test = best_mix['val_acc'], best_mix['test_acc']
                final_f1, final_prec, final_rec = (
                    best_mix['test_f1'], best_mix['test_prec'], best_mix['test_rec'])
                final_vloss = best_mix['val_loss']
                final_proj  = best_mix['proj_eval']
            else:
                final_val, final_test = float(cur_acc[h].item()), float(pm_acc)
                final_f1, final_prec, final_rec = float(pm_f1), float(pm_prec), float(pm_rec)
                final_vloss = float(cur_loss[h].item())
                final_proj  = cur_proj[h]

            results.append({
                'val':              final_val,
                'val_loss_at_best': final_vloss,
                'best_val_loss':    float(min_val_loss[h].item()),
                'test':             final_test,
                'test_macro_f1':    final_f1,
                'test_precision':   final_prec,
                'test_recall':      final_rec,
                'proj':             final_proj.detach().cpu(),
                'proj_pre':         cur_proj[h].detach().cpu(),
                'last_loss':        float(last_total[h].item()),
                'wise_alpha':       best_mix['alpha'],
                'wise_candidate':   best_mix['candidate'],
                'used_mix':         bool(used_mix),
                'pre_mix_test':     float(pm_acc),
            })
        return results

    # ---- eval-only (base-to-new) -----------------------------------------

    def _eval_with_proj(self, bundle: Dict, proj: torch.Tensor) -> Dict:
        """Evaluate a loaded projection against the bundle's test set + text
        classifier. Mirrors the post-train return dict so forward() can hand
        the result back unchanged. Val metrics are filled in only when a val
        loader was extracted; otherwise NaN."""
        device          = bundle['device']
        text_weights_   = bundle['text_weights_']
        test_features_  = bundle['test_features_']
        test_labels_    = bundle['test_labels_']
        val_features    = bundle.get('val_features', None)
        val_labels      = bundle.get('val_labels', None)

        proj = proj.to(device).float()
        with torch.no_grad():
            t_img    = F.normalize(test_features_ @ proj, dim=-1)
            t_logits = t_img @ text_weights_
            t_preds  = t_logits.argmax(dim=1)
            test_acc = (t_preds == test_labels_).float().mean().item() * 100.0
            t_prec, t_rec, t_f1 = _macro_prf1(test_labels_, t_preds)

            if val_features is not None and val_labels is not None:
                v_acc, v_loss, _ = _eval_proj(
                    proj, val_features, val_labels, text_weights_, self.scale,
                )
            else:
                v_acc = float('nan')
                v_loss = float('nan')

        print(
            f"[eval-only] test_acc={test_acc:.2f} "
            f"test_f1={t_f1:.2f} test_prec={t_prec:.2f} test_rec={t_rec:.2f}"
        )

        return {
            'val':              v_acc,
            'val_loss_at_best': v_loss,
            'best_val_loss':    v_loss,
            'test':             float(test_acc),
            'test_macro_f1':    float(t_f1),
            'test_precision':   float(t_prec),
            'test_recall':      float(t_rec),
            'proj':             proj.detach().cpu(),
            'last_loss':        float('nan'),
            'wise_alpha':       float('nan'),
            'wise_candidate':   'eval_only',
            'used_mix':         False,
            'pre_mix_test':     float(test_acc),
        }

    # ---- main loop (single training) -------------------------------------

    def forward(self,
                train_loader: torch.utils.data.DataLoader,
                val_loader: torch.utils.data.DataLoader,
                test_features: torch.Tensor,
                test_labels: torch.Tensor,
                text_weights: torch.Tensor,
                model: nn.Module,
                classnames,
                test_loader: torch.utils.data.DataLoader = None) -> Dict[int, Dict]:
        """Single-combo training entrypoint used by the standard per-task loop.
        Trains straight through to ``max(self.checkpoint_epochs)`` with no
        early stopping and returns ``{epoch: result_dict}`` for each milestone.

        Hyper-parameter sweeps are driven from ``main.py`` (loops over combos,
        caches a bundle per seed, then calls :meth:`train_with_combo`)."""
        print(f"=== Contrastive+ run: {type(self).__name__} ===")
        print(
            f"checkpoint_epochs={self.checkpoint_epochs}, batch_size={self.batch_size}, "
            f"proj_lr={self.lr}, optim={self.optim_name}, scale={self.scale}, "
            f"supcon_lambda={self.supcon_lambda}, "
            f"supcon_temp={self.supcon_temp}, shots={self.shot}"
        )

        bundle = self.extract_bundle(
            train_loader=train_loader, val_loader=val_loader,
            test_features=test_features, test_labels=test_labels,
            text_weights=text_weights, model=model, test_loader=test_loader,
            classnames=classnames,
        )

        # eval-only path: skip training entirely, just score the loaded proj
        # (one per checkpoint epoch) against this run's test split + text
        # classifier (built from this split's classnames upstream).
        if self.eval_only:
            if not self.proj_path:
                raise ValueError("eval_only=True but proj_path is unset.")
            proj_init = bundle['proj_init']
            results: Dict[int, Dict] = {}
            for ep in self.checkpoint_epochs:
                ep_dir = os.path.join(self.proj_path, f"epoch{ep}")
                proj_file = os.path.join(ep_dir, "best_proj.pt")
                if not os.path.exists(proj_file):
                    print(f"[eval-only] no proj at {proj_file}; skipping epoch {ep}.")
                    continue
                proj = _load_proj_weights(
                    proj_file, expected_shape=tuple(proj_init.shape),
                    device=bundle['device'],
                )
                print(f"[eval-only] epoch {ep}: loaded proj from {proj_file}")
                result = self._eval_with_proj(bundle, proj)
                # If the train_base run saved a pre-WiSE-FT projection next to
                # the post-mix one, evaluate it here too so eval phases can
                # report the no-WiSE counterpart of the test acc. Otherwise
                # fall back to NaN (rather than the post-mix acc, which would
                # be misleading).
                pre_proj_path = os.path.join(ep_dir, "best_proj_pre.pt")
                pre_mix_test = float('nan')
                if os.path.exists(pre_proj_path):
                    proj_pre = _load_proj_weights(
                        pre_proj_path, expected_shape=tuple(proj_init.shape),
                        device=bundle['device'],
                    )
                    pre_result = self._eval_with_proj(bundle, proj_pre)
                    pre_mix_test = pre_result['test']
                    print(
                        f"[eval-only] epoch {ep}: pre-mix proj loaded from "
                        f"{pre_proj_path}; pre_mix_test={pre_mix_test:.2f}"
                    )
                else:
                    print(f"[eval-only] epoch {ep}: no pre-mix proj at "
                          f"{pre_proj_path}; pre_mix_acc will be NaN")
                result['pre_mix_test'] = pre_mix_test
                results[ep] = result
            return results

        combo = {
            'proj_lr':            self.lr,
            'supcon_lambda':      self.supcon_lambda,
            'supcon_temperature': self.supcon_temp,
            'scale':              self.scale,
            'optim':              self.optim_name,
            'text_emb_cont':      self.text_emb_cont,
        }
        results = self.train_with_combo(bundle, combo, checkpoint_epochs=self.checkpoint_epochs)

        for ep, result in results.items():
            print(
                f"[epoch {ep}] val_acc={result['val']:.2f} "
                f"test_acc={result['test']:.2f} "
                f"test_f1={result['test_macro_f1']:.2f}"
            )
            if self.save_proj:
                # Per-seed dir (set by main.py) already encodes shots/seed;
                # base2new eval-only phase looks for exactly this layout under
                # <proj_dir>/seed{SEED}/epoch{E}/.
                ep_dir = os.path.join(self.output_dir, f"epoch{ep}")
                os.makedirs(ep_dir, exist_ok=True)
                save_path = os.path.join(ep_dir, "best_proj.pt")
                torch.save(result['proj'].cpu(), save_path)
                # Also persist the *pre-WiSE-FT* projection (current-epoch proj
                # before the alpha mix) so eval-only base/new phases can report
                # the no-WiSE-FT counterpart of the post-mix test acc.
                if 'proj_pre' in result:
                    torch.save(result['proj_pre'].cpu(),
                              os.path.join(ep_dir, "best_proj_pre.pt"))
        return results
