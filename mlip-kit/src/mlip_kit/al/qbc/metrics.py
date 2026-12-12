"""Force-only statistics for cached heterogeneous committee predictions."""

import numpy as np


def inverse_rmse_weights(force_rmse):
    """Return relative inverse force RMSE weights in model order."""
    errors = np.asarray(force_rmse, dtype=float)
    if errors.ndim != 1 or not errors.size or not np.isfinite(errors).all() or np.any(errors <= 0):
        raise ValueError("Force RMSE values must be finite and positive")
    return errors.min() / errors


def _liu_scores(forces, equal_norm_sq, weights):
    normalized = np.asarray(weights, dtype=float)
    if (normalized.shape != (len(forces),) or not np.isfinite(normalized).all()
            or np.any(normalized <= 0)):
        raise ValueError("Supply one finite positive weight per model")
    normalized = normalized / normalized.max()
    normalized /= normalized.sum()
    equal_maxima = equal_norm_sq.max(axis=1)
    weighted_delta = forces - np.einsum("m,mac->ac", normalized, forces)
    weighted_maxima = np.square(weighted_delta).sum(axis=2).max(axis=1)
    return {
        "liu_u0": float(np.sqrt(equal_maxima.mean())),
        "liu_u1": float(np.sqrt(normalized @ equal_maxima)),
        "liu_u2": float(np.sqrt(normalized @ weighted_maxima)),
    }


def force_statistics(forces, weights=None):
    """Evaluate Liu et al., doi:10.1038/s41524-025-01905-x, Eqs. 1–4."""
    forces = np.asarray(forces, dtype=float)
    if (forces.ndim != 3 or forces.shape[0] < 2 or not forces.shape[1]
            or forces.shape[2] != 3 or not np.isfinite(forces).all()):
        raise ValueError("Expected finite forces with shape (at least 2 models, atoms, 3)")
    equal_delta = forces - forces.mean(axis=0)
    equal_norm_sq = np.square(equal_delta).sum(axis=2)
    atom_rms = np.sqrt(equal_norm_sq.mean(axis=0))
    weights = np.ones(len(forces)) if weights is None else weights
    return {
        "force_component_variance": np.var(forces, axis=0).tolist(),
        "force_atom_rms": atom_rms.tolist(),
        "force_mean": float(atom_rms.mean()),
        "force_rms": float(np.sqrt(np.mean(atom_rms**2))),
        "force_max": float(atom_rms.max()),
        **_liu_scores(forces, equal_norm_sq, weights),
    }
