"""Generate a train/validation/test partition from the BreakHis dataset.

The BreakHis dataset is a collection of images of breast cancer tissue (biopsy) samples.
It consists of 7909 tiles extracted from whole slide images from 82 patients. The tile images
have been manually annotated for binary classification (benign vs malignant) or multiclass
classification. The extracted images tiles exist in multiple resolutions: 40X, 100X, 200X and 400X.

Multiple repositories exist for the BreakHis dataset. We use the images from Mendeley Data. In this
repository, the image sizes have been scaled to 224x224 pixels in preparation for use with computer
vision AI algorithms.

The Mendeley Data repository is available at: https://data.mendeley.com/datasets/jxwvdwhpc2/1
"""

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from swin.libs import constants as ct

MAX_PATIENTS = 81  # 82 in the literature, but patient 14-13412 appears under two subtypes (DC, LC)
DEFAULT_PATIENTS = 81
DEFAULT_IMAGES = 10
MAX_IMAGES = 30
DEFAULT_VAL_PERCENTAGE = 25
DEFAULT_MAG = "40X"
MAGNIFICATIONS = ["40X", "100X", "200X", "400X"]
CLASSES = ["benign", "malignant"]

# Image names look like: SOB_B_A-14-22549AB-40-001.png
#   <biopsy>_<class>_<subtype>-<year>-<id>-<magnification>-<seq_number>.png
# Separators are matched loosely ('_' or '-') to accept both naming variants.
NAME_PATTERN = re.compile(
    r"^(?P<biopsy>[A-Za-z]+)[_-](?P<cls>[A-Za-z]+)[_-](?P<subtype>[A-Za-z]+)[_-]"
    r"(?P<year>\d+)[_-](?P<id>[A-Za-z0-9]+)[_-](?P<mag>\d+)[_-](?P<seq>\d+)\.png$",
    re.IGNORECASE,
)


def parse_arguments():
    """ Parse the command line arguments."""
    desc = ("Generate a train/validation/test partition from the BreakHis dataset for binary classification "
            "(benign vs malignant) using 40X images. Use patient stratification "
            "to avoid data leakage.")
    parser = argparse.ArgumentParser(description=desc)
    required = parser.add_argument_group("required arguments")
    optional = parser.add_argument_group("optional arguments")

    optional.add_argument("-np", "--number_patients", required=False, type=int, default=DEFAULT_PATIENTS,
                          help=f"Number of patients to include. Default: {DEFAULT_PATIENTS}. "
                               f"Maximum number of patients is {MAX_PATIENTS}.")

    optional.add_argument("-ni", "--number_images", required=False, type=int, default=DEFAULT_IMAGES,
                          help=f"Number of image tiles per patient to include. Default: {DEFAULT_IMAGES}. "
                               f"Maximum number of image tiles per patient is {MAX_IMAGES}.")

    optional.add_argument("-m", "--magnification", required=False, type=str, default=DEFAULT_MAG,
                          choices=MAGNIFICATIONS,
                          help=f"Magnification of the tile images. Default: {DEFAULT_MAG}. ")

    optional.add_argument("-val", "--val_percentage", required=False, type=int,
                          default=DEFAULT_VAL_PERCENTAGE,
                          help="Percentage of data separated for validation. An integer between 0 and 100. "
                               f"Default: {DEFAULT_VAL_PERCENTAGE}.")

    optional.add_argument("-s", "--seed", required=False, type=int, default=None,
                          help="Seed for the random number generator (for reproducible partitions). "
                               "Default: None (non-reproducible).")

    required.add_argument("-idir", "--input_dir", required=True, type=Path,
                          help="Path to the directory called 'classificacao_binaria' from the "
                               "raw BreakHis dataset (Mendeley Data source).")

    required.add_argument("-odir", "--output_dir", required=True, type=Path,
                          help="Path to an output directory that will contain the dataset. ")

    args = parser.parse_args()

    if args.number_patients < 1 or args.number_patients > MAX_PATIENTS:
        raise ValueError(f"Number of patients must be between 1 and {MAX_PATIENTS}")

    if args.number_images < 1 or args.number_images > MAX_IMAGES:
        raise ValueError(f"Number of image tiles per patient must be between 1 and {MAX_IMAGES}")

    if args.val_percentage < 0 or args.val_percentage > 100:
        raise ValueError(f"Percentage of data separated for validation is between 0 and 100")

    if not args.input_dir.is_dir():
        raise NotADirectoryError("Input directory does not exist")

    return args

def collect_patients(mag_dir: Path) -> dict[str, dict]:
    """Group the images of a magnification folder by patient (<year>_<id>).

    Returns a dictionary {patient_id: {"cls": class_name, "images": [Path, ...]}}.
    """
    patients: dict[str, dict] = {}
    for cls in CLASSES:
        cls_dir = mag_dir / cls
        if not cls_dir.is_dir():
            raise NotADirectoryError(f"Missing class directory: {cls_dir}")
        for img in sorted(cls_dir.glob("*.png")):
            match = NAME_PATTERN.match(img.name)
            if match is None:
                print(f"WARNING: skipping file with unexpected name: {img.name}")
                continue
            pid = f"{match['year']}_{match['id']}"
            entry = patients.setdefault(pid, {"cls": cls, "images": []})
            if entry["cls"] != cls:
                raise ValueError(f"Patient {pid} has images in both {entry['cls']} and {cls}")
            entry["images"].append(img)
    return patients


def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` among classes proportionally to `counts` (largest remainder method),
    never exceeding the count available in each class."""
    available = sum(counts.values())
    quotas = {c: total * n / available for c, n in counts.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    remaining = total - sum(alloc.values())
    for c in sorted(quotas, key=lambda k: quotas[k] - alloc[k], reverse=True):
        if remaining == 0:
            break
        if alloc[c] < counts[c]:
            alloc[c] += 1
            remaining -= 1
    return alloc


def split_patients(patients: dict[str, dict], n_patients: int, val_percentage: int,
                   rng: random.Random) -> tuple[list[str], list[str]]:
    """Randomly select n_patients and split them into disjoint TRN and VAL groups.

    Both the selection and the split are stratified by class, so that the benign/malignant
    ratio is preserved and both classes are represented whenever possible.
    """
    by_class: dict[str, list[str]] = defaultdict(list)
    for pid in sorted(patients):
        by_class[patients[pid]["cls"]].append(pid)

    # Random selection of N patients (stratified by class)
    n_sel = allocate({c: len(p) for c, p in by_class.items()}, n_patients)
    selected = {c: rng.sample(by_class[c], n_sel[c]) for c in by_class}

    # Random split of the selected patients into VAL and TRN (stratified by class)
    n_val_total = round(n_patients * val_percentage / 100)
    n_val = allocate({c: len(p) for c, p in selected.items()}, n_val_total)
    trn, val = [], []
    for c, pids in selected.items():
        rng.shuffle(pids)
        val.extend(pids[:n_val[c]])
        trn.extend(pids[n_val[c]:])
    assert not set(trn) & set(val), "Data leakage: patient in both TRN and VAL"
    return sorted(trn), sorted(val)


def copy_images(patients: dict[str, dict], pids: list[str], subset_dir: Path,
                n_images: int, rng: random.Random) -> dict[str, int]:
    """Copy up to n_images randomly chosen images of each patient into subset_dir/<class>.
    Returns the number of images copied per class."""
    copied = {c: 0 for c in CLASSES}
    for pid in pids:
        cls, images = patients[pid]["cls"], patients[pid]["images"]
        if len(images) < n_images:
            print(f"WARNING: patient {pid} ({cls}) has only {len(images)} images "
                  f"(requested {n_images}). Copying all of them.")
        chosen = rng.sample(images, min(n_images, len(images)))
        for img in chosen:
            shutil.copy2(img, subset_dir / cls / img.name)
        copied[cls] += len(chosen)
    return copied


def main():
    args = parse_arguments()
    rng = random.Random(args.seed)

    mag_dir = args.input_dir / args.magnification
    if not mag_dir.is_dir():
        raise NotADirectoryError(f"Magnification directory does not exist: {mag_dir}")

    patients = collect_patients(mag_dir)
    if args.number_patients > len(patients):
        raise ValueError(f"Requested {args.number_patients} patients, but only {len(patients)} "
                         f"patients are available in {mag_dir}")

    # Refuse to mix a new partition with an old one
    subsets = {ct.TRAIN_DIR_NAME: None, ct.VALID_DIR_NAME: None}
    for name in subsets:
        subset_dir = args.output_dir / name
        if subset_dir.exists() and any(subset_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {subset_dir}")

    trn, val = split_patients(patients, args.number_patients, args.val_percentage, rng)
    subsets[ct.TRAIN_DIR_NAME], subsets[ct.VALID_DIR_NAME] = trn, val

    for name, pids in subsets.items():
        subset_dir = args.output_dir / name
        for cls in CLASSES:
            (subset_dir / cls).mkdir(parents=True, exist_ok=True)
        copied = copy_images(patients, pids, subset_dir, args.number_images, rng)
        n_by_cls = {c: sum(patients[p]["cls"] == c for p in pids) for c in CLASSES}
        print(f"{name}: {len(pids)} patients "
              f"({', '.join(f'{c}: {n_by_cls[c]}' for c in CLASSES)}), "
              f"{sum(copied.values())} images "
              f"({', '.join(f'{c}: {copied[c]}' for c in CLASSES)})")
        print(f"  patients: {', '.join(pids)}")


if __name__ == "__main__":
    main()
