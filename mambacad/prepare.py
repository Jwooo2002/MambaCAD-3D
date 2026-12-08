"""Create vessel-aligned HU patches from the original scans and reference centerlines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import SimpleITK as sitk

from .preprocessing.centerlines import read_centerlines
from .preprocessing.sampling import cubic_patches, physical_to_indices
from .protocol import patch_path


def lumen_fraction(points, image, mask):
    sample = points[::max(1, len(points) // 20000)]
    xyz = np.rint(physical_to_indices(sample, image.GetOrigin(), image.GetSpacing(),
                                      image.GetDirection())).astype(np.int64)
    inside = ((xyz >= 0) & (xyz < image.GetSize())).all(1)
    x, y, z = xyz[inside].T
    return np.count_nonzero(mask[z, y, x] > 0) / len(xyz)


def prepare_case(case, *, raw, output):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    group = raw / case.split("_")[0]
    image = sitk.ReadImage(str(group / "CTCA" / f"{case}.nrrd"))
    mask_image = sitk.ReadImage(str(group / "Annotations" / f"{case}.nrrd"))
    if image.GetSize() != mask_image.GetSize() or not all(np.allclose(a, b, rtol=0, atol=1e-4)
            for a, b in [(image.GetOrigin(), mask_image.GetOrigin()), (image.GetSpacing(), mask_image.GetSpacing()),
                         (image.GetDirection(), mask_image.GetDirection())]):
        raise ValueError(f"CT and lumen mask have different geometry for {case}")
    mask = sitk.GetArrayViewFromImage(mask_image)
    points, paths = read_centerlines(group / "Centerlines" / f"{case}.vtp", image.GetOrigin(), image.GetDirection())
    if lumen_fraction(points, image, mask) < 0.85:
        raise ValueError(f"Centerline and lumen coordinates disagree for {case}")
    del mask, mask_image
    array = cubic_patches(sitk.GetArrayFromImage(image).astype(np.float32), paths,
                          image.GetOrigin(), image.GetSpacing(), image.GetDirection())
    target = patch_path(output, case)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        try:
            np.save(tmp, array, allow_pickle=False)
            tmp.flush()
            Path(tmp.name).replace(target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return case, len(array)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="ASOCA root containing Normal/ and Diseased/")
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--cases", nargs="+", help="Process selected dataset IDs")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    asoca_cases = [f"{group}_{i}" for group in ("Normal", "Diseased") for i in range(1, 21)]
    cases = args.cases or asoca_cases
    if len(cases) != len(set(cases)) or not set(cases).issubset(asoca_cases):
        parser.error("Supply unique ASOCA case IDs")
    run = partial(prepare_case, raw=args.raw, output=args.output)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for case, count in pool.map(run, cases):
            print(f"{case}  {count} patches", flush=True)


if __name__ == "__main__":
    main()
