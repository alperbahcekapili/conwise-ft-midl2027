"""Generate BiomedCoOp's exact few-shot splits with BiomedCoOp's own code.

Mirrors BiomedCoOp train.py: set_random_seed(cfg.SEED) and then construct the
dataset, whose __init__ draws K-shot train and min(K,4)-shot val with Dassl's
generate_fewshot_dataset. Writes the pkl BiomedCoOp itself would write, plus a
JSON copy (impath relative to image_dir, label, classname) that ConWise-FT reads.

usage: python gen_biomedcoop_fewshot.py <BiomedCoOp repo> <official root>
"""
import importlib, json, os, subprocess, sys
repo, root = sys.argv[1], sys.argv[2]
sys.path[:0] = [repo, os.path.join(repo, "Dassl.pytorch")]
from dassl.config import get_cfg_default
from dassl.utils import set_random_seed
commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"]).decode().strip()
MODS = dict(BTMRI="btmri", BUSI="busi", CHMNIST="chmnist", COVID_19="covid", CTKidney="ctkidney",
            DermaMNIST="dermamnist", KneeXray="kneexray", Kvasir="kvasir", LungColon="lungcolon",
            OCTMNIST="octmnist", RETINA="retina")
for ds, mod in MODS.items():
    m = importlib.import_module(f"datasets.{mod}")
    cls = [v for k, v in vars(m).items() if isinstance(v, type) and getattr(v, "dataset_dir", None) == ds][0]
    for k in [1, 2, 4, 8, 16]:
        for seed in [1, 2, 3]:
            cfg = get_cfg_default()
            cfg.DATASET.ROOT = root; cfg.DATASET.NUM_SHOTS = k; cfg.DATASET.SUBSAMPLE_CLASSES = "all"
            cfg.SEED = seed
            set_random_seed(seed)
            d = cls(cfg)
            rel = lambda x: os.path.relpath(x.impath, d.image_dir)
            out = dict(source=f"BiomedCoOp@{commit}", seed=seed, shots=k,
                       train=[[rel(x), x.label, x.classname] for x in d.train_x],
                       val=[[rel(x), x.label, x.classname] for x in d.val])
            json.dump(out, open(os.path.join(d.split_fewshot_dir, f"shot_{k}-seed_{seed}.json"), "w"))
        print(ds, k, "train", len(d.train_x), "val", len(d.val), flush=True)
