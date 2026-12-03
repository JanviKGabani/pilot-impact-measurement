"""
Download the public datasets for Part 2, verify them, and explain how to get them by hand if needed.

Every file is checked against a SHA-256 hash recorded when the project was built, so a changed or
corrupted copy is rejected instead of silently producing different results.
"""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

from . import config as C

DATASETS = {
    "cookie_cats": {
        "filename": "cookie_cats.csv",
        "sha256": "5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd",
        # Two independent GitHub copies of the DataCamp project file (identical bytes).
        "mirrors": [
            "https://raw.githubusercontent.com/robguilarr/ab_testing_cookie_cats/main/datasets/cookie_cats.csv",
            "https://raw.githubusercontent.com/veeralakrishna/DataCamp-Project-Solutions-Python/master/"
            "Mobile%20Games%20A/B%20Testing%20with%20Cookie%20Cats/datasets/cookie_cats.csv",
        ],
        "manual": "Download cookie_cats.csv from Kaggle (https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing, "
                  "free account needed) or from either GitHub link above, and save it as "
                  "data/public/cookie_cats/cookie_cats.csv",
    },
    "card_krueger": {
        # Official archive from David Card's data page (https://davidcard.berkeley.edu/data_sets.html).
        "filename": "njmin.zip",
        "sha256": "41a29aec6b489658b20030d044a2b20a5f5a04b871cde41df057afd6013ba587",
        "mirrors": ["https://davidcard.berkeley.edu/data_sets/njmin.zip"],
        "extract": ["public.dat", "codebook"],
        "manual": "Download njmin.zip from https://davidcard.berkeley.edu/data_sets.html "
                  "(link 'Minimum wage study: New Jersey-Pennsylvania') and save it as "
                  "data/public/card_krueger/njmin.zip",
    },
    "prop99": {
        # State panel used by Abadie, Diamond & Hainmueller (2010), as shipped with their Synth software
        # and redistributed with the SyntheticControlMethods Python package (39 states, 1970-2000).
        "filename": "smoking_data.csv",
        "sha256": "d1b537fc9b69bee16ddee19b92869fd1632afa17f3b0744ae72ba2506da7b582",
        "mirrors": ["https://raw.githubusercontent.com/OscarEngelbrektson/SyntheticControlMethods/master/"
                    "examples/datasets/smoking_data.csv"],
        "manual": "Download smoking_data.csv from https://github.com/OscarEngelbrektson/SyntheticControlMethods "
                  "(examples/datasets/) and save it as data/public/prop99/smoking_data.csv",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str) -> Path:
    """Return the local path of a verified dataset, downloading it if needed."""
    spec = DATASETS[name]
    folder = C.PUBLIC_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / spec["filename"]

    if path.exists() and sha256(path) == spec["sha256"]:
        return path

    errors = []
    for url in spec["mirrors"]:
        tmp = path.with_suffix(".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pilot-impact-measurement"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if sha256(tmp) != spec["sha256"]:
                errors.append(f"{url}: checksum mismatch")
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(path)
            print(f"Downloaded {spec['filename']} from {url}")
            return path
        except Exception as e:  # network error, 404, ...
            errors.append(f"{url}: {e}")
            tmp.unlink(missing_ok=True)

    if path.exists():
        errors.append(f"existing {path} has the wrong checksum")
    raise RuntimeError(f"Could not get dataset '{name}'.\n  " + "\n  ".join(errors) + f"\nManual fix: {spec['manual']}")


def fetch_member(name: str, member: str) -> Path:
    """For a zipped dataset: verify the archive, then extract one listed file (by its base name only,
    so a crafted archive path cannot write outside the dataset folder)."""
    import zipfile

    spec = DATASETS[name]
    if member not in spec.get("extract", []):
        raise ValueError(f"{member} is not a listed file of {name}")
    archive = fetch(name)
    out = archive.parent / member
    if not out.exists():
        with zipfile.ZipFile(archive) as z:
            info = next(i for i in z.infolist() if Path(i.filename).name == member)
            out.write_bytes(z.read(info))
    return out
