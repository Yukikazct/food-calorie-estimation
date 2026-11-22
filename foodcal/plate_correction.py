"""Regularized corrections to a frozen plate estimate in grams."""
import numpy as np


def inputs(grams, descriptors, kind):
    if kind not in ("geometry", "depth"):
        raise ValueError("Unknown portion correction")
    columns = descriptors[:, :2] if kind == "geometry" else descriptors
    return np.column_stack((np.log1p(grams), columns)).astype(np.float64)


def apply(grams, descriptors, correction):
    if correction is None:
        return grams
    x = inputs(grams, descriptors, correction["kind"])
    z = np.clip((x - correction["center"]) / correction["scale"], -4, 4)
    corrected = grams + correction["offset"] + z @ correction["coefficients"]
    return np.clip(corrected, 1, 5000)


def fit(grams, descriptors, actual, kind, penalty):
    x = inputs(grams, descriptors, kind)
    center = x.mean(0)
    scale = x.std(0).clip(1e-4)
    z = np.clip((x - center) / scale, -4, 4)
    residual = actual - grams
    offset = float(residual.mean())
    matrix = z.T @ z + penalty * np.eye(z.shape[1])
    beta = np.linalg.solve(matrix, z.T @ (residual - offset))
    return {"kind": kind, "center": center.tolist(), "scale": scale.tolist(),
            "offset": offset, "coefficients": beta.tolist()}
