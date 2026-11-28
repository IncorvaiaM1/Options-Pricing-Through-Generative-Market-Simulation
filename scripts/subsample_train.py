"""Make a smaller-training-set copy of a synthetic Track A export, keeping EVERYTHING else identical.

bench.trackA export draws train, val and eval contexts from one random stream, so exporting with a different
--n_train also changes the evaluation contexts (and the true prices). For a data-size sweep we instead keep one
export and take the first n training windows (they are independent simulations, so any n of them is a valid
sample). Validation set, evaluation contexts, truth and hedge paths are copied unchanged.

    python scripts/subsample_train.py --src bench_data/A128 --out bench_data/A128_n20k --n_train 20000
"""
import argparse
import json
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, required=True)
    a = ap.parse_args()
    tr = np.load(os.path.join(a.src, "train.npy"), mmap_mode="r")
    if a.n_train > tr.shape[0]:
        raise SystemExit(f"{a.src} has only {tr.shape[0]} training windows")
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.src):
        if f not in ("train.npy", "config.json") and os.path.isfile(os.path.join(a.src, f)):
            shutil.copy2(os.path.join(a.src, f), os.path.join(a.out, f))
    sub = np.asarray(tr[:a.n_train])
    np.save(os.path.join(a.out, "train.npy"), sub)
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg.update(n_train=int(a.n_train), scale=float(sub.std()), subsampled_from=os.path.normpath(a.src))
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(f"{a.out}: first {a.n_train} of {tr.shape[0]} training windows; val, eval contexts and truth unchanged")


if __name__ == "__main__":
    main()
