"""Dataset discovery, validation, label parsing, manifest and duplicate analysis.

Designed for the SIBI dataset (LEMLITBANG SIBI R 90.10) with two versions
(V02 and RAW), nested folders with identical names, class sub-folders for
training/validation, and a flat test folder labelled by file name.

This module does not depend on TensorFlow.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import string
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIBI_CLASSES: List[str] = list(string.ascii_uppercase)  # A..Z (26 classes)
SPLIT_ALIASES = {
    "training": "train", "train": "train",
    "validation": "val", "valid": "val", "val": "val",
    "test": "test", "testing": "test",
}
VERSION_PATTERNS = {"V02": re.compile(r"V0?2", re.I), "RAW": re.compile(r"RAW", re.I)}

# "A (4).jpg", "B.jpg", "c_12.png", "Z (4) .jpeg" -> letter = first char
TEST_FILENAME_REGEX = re.compile(
    r"^\s*([A-Za-z])(?![A-Za-z])[\s_\-]*(?:\(\s*\d+\s*\))?.*\.(jpe?g|png|bmp|webp)$",
    re.I,
)


# --------------------------------------------------------------------------
# File helpers
# --------------------------------------------------------------------------

def is_image_file(path: Path) -> bool:
    """True for files with an image extension (desktop.ini, Thumbs.db, ... are ignored)."""
    path = Path(path)
    return (
        path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith("._")  # macOS resource forks
    )


def list_non_image_files(root: Path) -> List[Path]:
    """Return every file under `root` that is NOT treated as an image (for reporting)."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and not is_image_file(p))


def parse_label_from_filename(filename: str) -> Optional[str]:
    """Extract the class letter from a flat-test-folder filename.

    Examples
    --------
    >>> parse_label_from_filename("A (4).jpg")
    'A'
    >>> parse_label_from_filename("desktop.ini") is None
    True
    """
    match = TEST_FILENAME_REGEX.match(filename)
    if not match:
        return None
    letter = match.group(1).upper()
    return letter if letter in SIBI_CLASSES else None


def md5_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(image: Image.Image, hash_size: int = 8) -> int:
    """64-bit difference hash used for near-duplicate detection.

    The image is converted to grayscale, resized to (hash_size+1, hash_size) and
    each bit encodes whether a pixel is brighter than its right neighbour.
    Robust to resizing, re-compression and small brightness changes.
    """
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    px = np.asarray(gray, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


# --------------------------------------------------------------------------
# Dataset discovery
# --------------------------------------------------------------------------

def _split_dirs_in(folder: Path) -> Dict[str, Path]:
    """Return {'train': path, 'val': path, 'test': path} for direct children of `folder`."""
    found = {}
    if not folder.is_dir():
        return found
    for child in folder.iterdir():
        if child.is_dir():
            key = SPLIT_ALIASES.get(child.name.lower())
            if key and key not in found:
                found[key] = child
    return found


def find_dataset_versions(search_root: Path, max_depth: int = 6) -> Dict[str, Dict[str, Path]]:
    """Locate the V02 and RAW dataset roots under `search_root`.

    A "dataset root" is the deepest folder that directly contains a
    training/ (or train/) folder. Nested folders with identical names
    (e.g. X/X/training) are handled because the search walks the full tree.

    Returns
    -------
    {"V02": {"root": Path, "train": Path, "val": Path, "test": Path}, "RAW": {...}}
    Only versions that were actually found are included.
    """
    search_root = Path(search_root)
    if not search_root.exists():
        raise FileNotFoundError(f"Search root does not exist: {search_root}")

    candidates: List[Tuple[Path, Dict[str, Path]]] = []
    base_depth = len(search_root.parts)
    for dirpath, dirnames, _ in os.walk(search_root):
        current = Path(dirpath)
        depth = len(current.parts) - base_depth
        if depth > max_depth:
            dirnames[:] = []
            continue
        # skip hidden / system folders
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__MACOSX"]
        splits = _split_dirs_in(current)
        if "train" in splits:
            candidates.append((current, splits))
            dirnames[:] = []  # do not descend into a dataset root

    versions: Dict[str, Dict[str, Path]] = {}
    for root, splits in candidates:
        path_text = str(root)
        for version, pattern in VERSION_PATTERNS.items():
            if pattern.search(path_text) and version not in versions:
                versions[version] = {"root": root, **splits}
                break
    return versions


def find_zip_file(search_root: Path, name_hint: str = "archive") -> Optional[Path]:
    """Find a dataset ZIP under `search_root` (largest .zip whose name contains `name_hint`)."""
    search_root = Path(search_root)
    if not search_root.exists():
        return None
    zips = [p for p in search_root.glob("**/*.zip") if name_hint.lower() in p.name.lower()]
    if not zips:
        return None
    return max(zips, key=lambda p: p.stat().st_size)


def free_disk_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def extract_zip_if_needed(zip_path: Path, target_dir: Path, safety_factor: float = 1.3) -> Path:
    """Extract `zip_path` into `target_dir` unless it was already extracted.

    Checks the uncompressed size against free disk space first.
    A marker file `.extracted_ok` prevents repeated extraction.
    """
    zip_path, target_dir = Path(zip_path), Path(target_dir)
    marker = target_dir / ".extracted_ok"
    if marker.exists():
        print(f"[skip] Already extracted: {target_dir}")
        return target_dir

    with zipfile.ZipFile(zip_path) as zf:
        total = sum(info.file_size for info in zf.infolist())
        free = free_disk_bytes(target_dir)
        print(f"ZIP uncompressed size: {total / 1e9:.2f} GB | free disk: {free / 1e9:.2f} GB")
        if total * safety_factor > free:
            raise OSError(
                "Not enough disk space to extract the dataset "
                f"(need ~{total * safety_factor / 1e9:.2f} GB, have {free / 1e9:.2f} GB)."
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        members = zf.infolist()
        for i, info in enumerate(members, 1):
            zf.extract(info, target_dir)
            if i % 2000 == 0 or i == len(members):
                print(f"  extracted {i}/{len(members)} entries")
    marker.write_text("ok")
    return target_dir


# --------------------------------------------------------------------------
# Image listing and manifest
# --------------------------------------------------------------------------

def list_split_images(split_dir: Path, split: str) -> List[Tuple[Path, Optional[str], str]]:
    """List images in one split folder.

    Returns (path, label, label_source) tuples.
    * If the folder has class sub-folders -> label from folder name.
    * Otherwise (flat test folder)        -> label parsed from file name.
    Files whose label cannot be determined get label=None (reported, not dropped).
    """
    split_dir = Path(split_dir)
    items: List[Tuple[Path, Optional[str], str]] = []
    class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
    if class_dirs:
        for d in sorted(class_dirs):
            label = d.name.strip().upper()
            label = label if label in SIBI_CLASSES else None
            for p in sorted(d.rglob("*")):
                if is_image_file(p):
                    items.append((p, label, "folder"))
    # loose files directly in the split folder (flat test layout)
    for p in sorted(split_dir.iterdir()):
        if is_image_file(p):
            items.append((p, parse_label_from_filename(p.name), "filename"))
    return items


def inspect_image(path: Path) -> Dict[str, object]:
    """Read lightweight metadata. Corrupted files are reported via `is_valid=False`."""
    info: Dict[str, object] = {
        "width": np.nan, "height": np.nan, "mode": None, "format": None,
        "channels": np.nan, "is_valid": False, "error": None,
    }
    try:
        with Image.open(path) as im:
            info.update(width=im.width, height=im.height, mode=im.mode, format=im.format,
                        channels=len(im.getbands()))
            im.verify()  # detects truncated / corrupted files
        info["is_valid"] = True
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def build_manifest(versions: Dict[str, Dict[str, Path]], with_hashes: bool = True,
                   progress_every: int = 2000) -> pd.DataFrame:
    """Create a manifest of every image in every discovered version/split.

    Columns: filepath, filename, label, label_source, version, split, width,
    height, mode, format, channels, is_valid, error, file_bytes, md5, dhash.
    """
    rows = []
    for version, paths in versions.items():
        for split in ("train", "val", "test"):
            if split not in paths:
                continue
            for p, label, source in list_split_images(paths[split], split):
                rows.append({"filepath": str(p), "filename": p.name, "label": label,
                             "label_source": source, "version": version, "split": split})
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    meta, md5s, dhashes, sizes = [], [], [], []
    for i, path in enumerate(df["filepath"], 1):
        info = inspect_image(Path(path))
        meta.append(info)
        sizes.append(os.path.getsize(path))
        if with_hashes:
            md5s.append(md5_of_file(Path(path)))
            dh = None
            if info["is_valid"]:
                try:
                    with Image.open(path) as im:
                        dh = dhash(im)
                except OSError:
                    dh = None
            dhashes.append(dh)
        if progress_every and i % progress_every == 0:
            print(f"  scanned {i}/{len(df)} images")
    df = pd.concat([df, pd.DataFrame(meta)], axis=1)
    df["file_bytes"] = sizes
    if with_hashes:
        df["md5"] = md5s
        df["dhash"] = pd.array(dhashes, dtype="UInt64")
    return df


# --------------------------------------------------------------------------
# Duplicate / near-duplicate analysis
# --------------------------------------------------------------------------

def find_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Groups of byte-identical files (same MD5). Returns rows that belong to a group of size > 1."""
    counts = df.groupby("md5")["filepath"].transform("count")
    dup = df[counts > 1].copy()
    dup["dup_group"] = dup.groupby("md5").ngroup()
    return dup.sort_values(["dup_group", "version", "split"])


def _popcount64(x: np.ndarray) -> np.ndarray:
    """Number of set bits for each element of a uint64 array."""
    return np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(axis=1)


def find_near_duplicate_pairs(df: pd.DataFrame, max_distance: int = 4,
                              bands: int = 8, max_bucket: int = 20000) -> pd.DataFrame:
    """Find near-duplicate image pairs using dHash + LSH banding.

    With 64-bit hashes split into `bands` bands, any pair with Hamming distance
    < bands must share at least one identical band (pigeonhole principle), so
    candidate generation is exact for max_distance < bands and avoids comparing
    every pair of images. Distances inside a bucket are computed with NumPy.

    Returns a DataFrame of pairs (index_a, index_b, distance) using df.index.
    """
    if max_distance >= bands:
        raise ValueError("max_distance must be smaller than the number of bands")
    valid = df["dhash"].notna()
    idx_all = np.asarray(df.index[valid], dtype=np.int64)
    h_all = np.asarray([int(h) for h in df.loc[valid, "dhash"]], dtype=np.uint64)
    bits_per_band = 64 // bands
    mask = np.uint64((1 << bits_per_band) - 1)

    found: Dict[Tuple[int, int], int] = {}
    skipped = 0
    for b in range(bands):
        keys = (h_all >> np.uint64(b * bits_per_band)) & mask
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        boundaries = np.flatnonzero(np.diff(sorted_keys)) + 1
        for group in np.split(order, boundaries):
            if len(group) < 2:
                continue
            if len(group) > max_bucket:
                skipped += 1
                continue
            hashes, ids = h_all[group], idx_all[group]
            for i in range(len(group) - 1):
                dist = _popcount64(np.bitwise_xor(hashes[i + 1:], hashes[i]))
                for j in np.flatnonzero(dist <= max_distance):
                    a, c = int(ids[i]), int(ids[i + 1 + j])
                    found[(min(a, c), max(a, c))] = int(dist[j])
    if skipped:
        print(f"[near-duplicates] skipped {skipped} oversized hash buckets (>{max_bucket})")
    rows = [(a, c, d) for (a, c), d in found.items()]
    return pd.DataFrame(rows, columns=["index_a", "index_b", "distance"])


def describe_pairs(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Attach version/split/label of both members of each pair and a relation tag."""
    if pairs.empty:
        cols = ["index_a", "index_b", "distance"] + [f"{c}_{s}" for s in "ab" for c in
                ["version", "split", "label", "filepath"]] + ["relation", "label_conflict"]
        return pd.DataFrame(columns=cols)
    cols = ["version", "split", "label", "filepath"]
    a = df.loc[pairs["index_a"], cols].reset_index(drop=True).add_suffix("_a")
    b = df.loc[pairs["index_b"], cols].reset_index(drop=True).add_suffix("_b")
    out = pd.concat([pairs.reset_index(drop=True), a, b], axis=1)

    def relation(r):
        if r.version_a != r.version_b:
            return "cross_version"
        if r.split_a != r.split_b:
            return f"cross_split:{'-'.join(sorted([r.split_a, r.split_b]))}"
        return "same_split"

    out["relation"] = out.apply(relation, axis=1)
    out["label_conflict"] = out["label_a"] != out["label_b"]
    return out


def near_duplicate_groups(n_index: Iterable[int], pairs: pd.DataFrame) -> Dict[int, int]:
    """Union-find over near-duplicate pairs -> {df_index: group_id}. Singletons get their own id."""
    parent: Dict[int, int] = {i: i for i in n_index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs.get("index_a", []), pairs.get("index_b", [])):
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    roots = {}
    return {i: roots.setdefault(find(i), len(roots)) for i in parent}


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: rows = class A..Z, columns = (version, split)."""
    table = (df.dropna(subset=["label"])
               .pivot_table(index="label", columns=["version", "split"],
                            values="filepath", aggfunc="count", fill_value=0))
    return table.reindex(SIBI_CLASSES, fill_value=0)


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (version, split) with counts and resolution statistics."""
    rows = []
    for (version, split), g in df.groupby(["version", "split"]):
        valid = g[g["is_valid"]]
        rows.append({
            "version": version,
            "split": split,
            "images": len(g),
            "valid_images": int(g["is_valid"].sum()),
            "corrupted_images": int((~g["is_valid"]).sum()),
            "unlabelled_images": int(g["label"].isna().sum()),
            "classes_present": int(g["label"].nunique()),
            "missing_classes": ",".join(sorted(set(SIBI_CLASSES) - set(g["label"].dropna()))) or "-",
            "min_width": valid["width"].min(), "max_width": valid["width"].max(),
            "min_height": valid["height"].min(), "max_height": valid["height"].max(),
            "median_width": valid["width"].median(), "median_height": valid["height"].median(),
            "formats": ",".join(sorted(valid["format"].dropna().unique())),
            "modes": ",".join(sorted(valid["mode"].dropna().unique())),
            "total_mb": round(g["file_bytes"].sum() / 1e6, 2),
        })
    return pd.DataFrame(rows)


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
