"""
Step 1: sample 350 images from the Stanford Dogs dataset.
The 12 images listed in Table I of the paper are always included, so you can
compare your numbers with the paper image by image.

Usage:
    python sample_dogs.py --images_root ./Images --out_dir ./data/orig --n 350 --seed 0
"""
import argparse
import random
import shutil
from pathlib import Path

# The 12 images from Table I (synset_imageid)
PAPER_12 = [
    "n02107683_5155",   # Bernese mountain dog
    "n02113186_11371",  # Cardigan
    "n02085620_2188",   # Chihuahua
    "n02100735_8454",   # English setter
    "n02108915_4991",   # French bulldog
    "n02106662_22764",  # German shepherd
    "n02111500_4851",   # Great Pyrenees
    "n02099712_4759",   # Labrador retriever
    "n02098105_1139",   # Soft-coated wheaten terrier
    "n02098413_387",    # Lhasa
    "n02105641_8556",   # Old English sheepdog
    "n02097130_1193",   # Giant schnauzer
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True,
                    help="Stanford Dogs 'Images' folder (contains n0xxxxxxx-Breed subfolders)")
    ap.add_argument("--out_dir", default="./data/orig")
    ap.add_argument("--n", type=int, default=350)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    all_imgs = sorted(Path(args.images_root).glob("*/*.jpg"))
    by_id = {p.stem: p for p in all_imgs}
    print(f"found {len(all_imgs)} images")

    chosen = [by_id[i] for i in PAPER_12 if i in by_id]
    missing = [i for i in PAPER_12 if i not in by_id]
    if missing:
        print("warning: paper images not found:", missing)

    rest = [p for p in all_imgs if p.stem not in PAPER_12]
    random.Random(args.seed).shuffle(rest)
    chosen += rest[: args.n - len(chosen)]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in chosen:
        breed = p.parent.name.split("-", 1)[1]          # e.g. Bernese_mountain_dog
        name = f"{breed}_{p.stem}".upper() + ".jpg"      # same naming style as Table I
        shutil.copy(p, out / name)
    print(f"copied {len(chosen)} images to {out}")


if __name__ == "__main__":
    main()
