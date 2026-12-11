"""Evaluate normals at matching point rows; no alignment or sign correction."""
import argparse
import json

import numpy as np

from green_reciprocity.io import unit_normals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prediction", help="Prediction NPZ with points, normals, valid")
    p.add_argument("reference", help="Reference NPZ with points and normals at identical rows")
    a = p.parse_args()
    with np.load(a.prediction, allow_pickle=False) as pred, np.load(a.reference, allow_pickle=False) as ref:
        if not np.array_equal(pred["points"], ref["points"]):
            p.error("Point rows must match exactly; reference normals must use the input correspondence")
        prediction, reference = pred["normals"], ref["normals"]
        if prediction.shape != pred["points"].shape or reference.shape != prediction.shape:
            p.error("Normals must match the N x 3 point array")
        n, valid = unit_normals(prediction)
        gt, gt_valid = unit_normals(reference)
        if not gt_valid.all():
            p.error("Reference normals must be finite and nonzero")
        if "valid" in pred:
            if pred["valid"].shape != (len(n),):
                p.error("Invalid prediction mask shape")
            valid &= pred["valid"].astype(bool)
    dots = np.clip(np.einsum("ij,ij->i", n, gt), -1, 1)
    angle = np.full(len(n), 180.0)
    angle[valid] = np.degrees(np.arccos(dots[valid]))
    print(json.dumps({"n": len(n), "invalid": int((~valid).sum()),
                      "pco_percent": float(100 * np.mean(valid & (dots > 0))),
                      "mean_signed_angle_degrees": float(angle.mean())}, indent=2))


if __name__ == "__main__":
    main()
