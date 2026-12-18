"""Fetch pinned upstream implementations and published CVPR weights outside Git."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

SOURCES = {
    "SLiM": ("Band-127/SLiM", "8b34762c836e80f142d013d7e83e63d05efca1e3"),
    "TraqPoint": ("xiaomi-research/traqpoint", "e94a47718f23d18962ba7dca01e14d149b22c028"),
    "JamMa": ("leoluxxx/JamMa", "24acce206cdd09f60465459d7112c83f09c75f15"),
    "CRFT": ("NEU-Liuxuecong/CRFT", "8337f8a86cb7937d069346a25d655a260784c316"),
}
DINO = ("facebookresearch/dinov3", "ffb4bb89c6558ca3244655c25a3955d01788b732")
HF = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
JAM = "https://github.com/leoluxxx/JamMa/releases/download/v0.1"
WEIGHTS = {
    "TraqPoint": [(f"{HF}/lihao20888/traqpoint/resolve/ce86f7baf8e7bb7e2386f75f40d9351cb5b9ae47/traqpoint_best.pth",
                    "48ac1a3c07f13b2be27babbde9ee0489208287d92139576667e4d4b443134b4b")],
    "JamMa": [(f"{JAM}/convnextv2_nano_pretrain.ckpt",
               "44baabb9ede17c7a6f1044c3ccf4771ed46bf891f320b0ba8e36bcb884298a2f"),
              (f"{JAM}/jamma.ckpt", "11453f08f451199bd26ed94c472f39f7ad40d9ee4ae2c1a19440fdcb2676fcdd")],
    "CRFT": [("https://github.com/NEU-Liuxuecong/CRFT/releases/download/V1.1/CRFT_OSdataset.ckpt",
              "cdb67c523c1c50feb1f975f91d08bef262d340cb581c41604d6279a46dde9c0b")],
}


def download(url, file):
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "25",
                    "--max-time", "1200", "-o", str(file), url], check=True)


def source(root, repo, commit):
    marker = root / ".upstream-revision"
    if marker.exists() and marker.read_text().strip() == commit:
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        archive = Path(tmp) / "source.zip"
        download(f"https://codeload.github.com/{repo}/zip/{commit}", archive)
        stage = Path(tmp) / "source"
        with ZipFile(archive) as z:
            if z.comment.decode("ascii") != commit:
                raise ValueError(f"Unexpected source revision for {repo}")
            for info in z.infolist():
                rel = Path(*Path(info.filename).parts[1:])
                if info.is_dir() or "build" in rel.parts:
                    continue
                if rel.suffix.lower() not in {".py", ".yaml", ".yml", ".json", ".ckpt", ".txt", ".md"} and not rel.name.startswith("LICENSE"):
                    continue
                dest = stage / rel
                dest.resolve().relative_to(stage.resolve())
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        (stage / ".upstream-revision").write_text(commit + "\n")
        stage.rename(root)


def weight(dest, url, sha256):
    path = dest / url.split("/")[-1]
    tmp = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        download(url, tmp)
    digest = hashlib.sha256()
    with (path if path.exists() else tmp).open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"Wrong SHA-256 for {path}")
    if not path.exists():
        tmp.rename(path)


def prepare(base, method):
    root = base / "cvpr" / method
    source(root, *SOURCES[method])
    if method == "TraqPoint":
        source(root / "third_party" / "facebookresearch_dinov3_main", *DINO)
    if method == "SLiM":
        data = (root / "ckpt" / "megadepth_19epochs.ckpt").read_bytes()
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data)
        if digest.hexdigest() != "4d2c007ee0b34843e290e02b2aaee110913b27fc":
            raise ValueError("Wrong SLiM checkpoint Git blob")
    for url, sha256 in WEIGHTS.get(method, []):
        weight(root, url, sha256)
    print(f"{method} verified {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--methods", choices=SOURCES, nargs="+", default=list(SOURCES))
    args = parser.parse_args()
    errors = []
    for name in args.methods:
        try:
            prepare(args.base, name)
        except Exception as exc:
            print(name, exc, flush=True)
            errors.append(name)
    if errors:
        raise SystemExit(f"Failed downloads: {errors}")
