"""Reuse the cached baseline image pairs or reconstruct them with the original sources."""
import argparse
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from bpa_project.data import build_manifest, image_files
from baseline.sample_dogs import PAPER_12

DATA_URL = "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
GAN_REPO = "https://github.com/Yijunmaverick/CartoonGAN-Test-Pytorch-Torch.git"
WEIGHT_URL = "https://github.com/maciej3031/comixify/raw/master/CartoonGAN/pretrained_model/Hayao_net_G_float.pth"

def call(*args, cwd=None):
    print(">>", *map(str,args), flush=True)
    subprocess.run(list(map(str,args)), cwd=cwd, check=True)

def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp=target.with_suffix(target.suffix+".part")
    try:
        urllib.request.urlretrieve(url, temp)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)

def validate(root):
    # Validate the same strict pairing and Table I IDs used in the final study.
    with tempfile.TemporaryDirectory() as tmp:
        rows=build_manifest(root, Path(tmp)/"validation.csv", seed=0)
    print(f"Validated {len(rows)} paired images including all {len(PAPER_12)} Table I images.")

def prepare(root, external, images_root=None, allow_build=False, gpu="auto"):
    root=Path(root).resolve()
    external=Path(external).resolve()
    orig=root/"orig"; hayao=root/"hayao"
    # Never silently overwrite partial or mismatched data.
    if orig.is_dir() and hayao.is_dir() and image_files(orig) and image_files(hayao):
        validate(root)
        return
    if not allow_build:
        raise ValueError("No complete cached pair set. Supply the original data or explicitly use --build.")
    if not orig.exists() or not image_files(orig):
        if images_root:
            source=Path(images_root).resolve()
        else:
            source=external/"Images"
            if not source.is_dir():
                archive=external/"images.tar"
                if not archive.exists():
                    download(DATA_URL,archive)
                with tarfile.open(archive) as tar:
                    tar.extractall(external,filter="data")
        if not source.is_dir():
            raise FileNotFoundError(f"Stanford Dogs Images directory not found: {source}")
        call(sys.executable,"-m","baseline.sample_dogs","--images_root",source,"--out_dir",orig,"--n",350,"--seed",0)
    if len(image_files(orig))!=350:
        raise ValueError("Original dataset is incomplete; restore the original 350 images before continuing.")
    if not hayao.exists() or not image_files(hayao):
        repo=external/"CartoonGAN"
        if not repo.is_dir():
            external.mkdir(parents=True,exist_ok=True)
            call("git","clone",GAN_REPO,repo)
        weights=repo/"pretrained_model"/"Hayao_net_G_float.pth"
        if not weights.is_file():
            download(WEIGHT_URL,weights)
        if gpu=="auto":
            import torch
            gpu="0" if torch.cuda.is_available() else "-1"
        call(sys.executable,"test.py","--input_dir",orig,"--style","Hayao","--output_dir",hayao,"--gpu",gpu,cwd=repo)
    validate(root)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default="data")
    p.add_argument("--external",default="external")
    p.add_argument("--images-root")
    p.add_argument("--build",action="store_true",help="download/sample data and run the original CartoonGAN if needed")
    p.add_argument("--gpu",default="auto",help="CUDA device index, -1 for CPU, or auto")
    a=p.parse_args()
    prepare(a.data_root,a.external,a.images_root,a.build,a.gpu)

if __name__=="__main__":
    main()
