"""Detect force jumps and compare M3GNet / MACE structure embeddings."""

import math

import numpy as np

MACE_COLLAPSE_THRESHOLDS: dict[str, float] = {
    "initial_relax": 50.0,
    "hull_refresh": 20.0,
}

_TIER_LABELS: dict[str, str] = {
    "initial_relax": "第一档-初始结构弛豫",
    "hull_refresh": "第二档-凸包/模型刷新",
}


class CollapseDetected(RuntimeError):
    """Relaxation stopped after the configured structural difference was exceeded."""

    def __init__(self, evidence):
        super().__init__(f"structure collapse indicator exceeded: {evidence['score']:.6g}")
        self.evidence = evidence


class CollapseMonitor:
    def __init__(
        self,
        initial_atoms,
        encoder,
        *,
        stop_on_extrapolation=True,
        threshold: float = 1.0,
        distance_fn=None,
    ):
        self.initial_atoms = initial_atoms.copy()
        self.encoder = encoder
        self.previous_force = None
        self.initial_embedding = None
        self.stop_on_extrapolation = stop_on_extrapolation
        self.threshold = float(threshold)
        self.distance_fn = distance_fn
        self.failures = []

    def __call__(self, atoms):
        forces = np.asarray(atoms.get_forces(), dtype=float)
        if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
            raise ValueError("collapse monitor requires finite atomic forces")
        maximum = float(np.linalg.norm(forces, axis=1).max())
        previous = self.previous_force
        self.previous_force = maximum
        if previous is None or maximum - previous <= 1.0:
            return
        self._check_embedding(
            atoms,
            {
                "previous_force_ev_per_angstrom": previous,
                "force_ev_per_angstrom": maximum,
                "force_increase_ev_per_angstrom": maximum - previous,
                "trigger": "force_jump",
            },
        )

    def check_final(self, atoms):
        """Check the final frame even when no force jump was observed."""
        return self._check_embedding(atoms, {"trigger": "final"})

    def _check_embedding(self, atoms, evidence):
        if self.distance_fn is not None:
            score = float(self.distance_fn(self.initial_atoms, atoms))
            if not math.isfinite(score):
                raise ValueError("invalid embedding distance for collapse monitor")
        else:
            if self.initial_embedding is None:
                self.initial_embedding = np.asarray(
                    self.encoder(self.initial_atoms), dtype=float
                ).reshape(-1)
            current = np.asarray(self.encoder(atoms), dtype=float).reshape(-1)
            if (
                not current.size
                or current.shape != self.initial_embedding.shape
                or not np.isfinite(current).all()
                or not np.isfinite(self.initial_embedding).all()
            ):
                raise ValueError("invalid embeddings for collapse monitor")
            score = float(np.linalg.norm(current - self.initial_embedding))
        if score > self.threshold:
            failure = {"score": score, "threshold": self.threshold, **evidence}
            self.failures.append(failure)
            if self.stop_on_extrapolation:
                raise CollapseDetected(failure)
        return score


def m3gnet_monitor_factory(model_path, *, stop_on_extrapolation=True):
    """Create per-relaxation monitors with a lazily initialized shared encoder."""
    encoder = None

    def encode(atoms):
        nonlocal encoder
        if encoder is None:
            try:
                from mlip_kit.al.mlip_features import M3GNetMAMLFeaturizer
            except ImportError as exc:
                raise ImportError(
                    "m3gnet_monitor_factory requires `mlip-al` (pip install --no-deps -e e:/Py-Code/lzy_repo)."
                ) from exc
            featurizer = M3GNetMAMLFeaturizer(model_path=model_path)
            encoder = lambda a: featurizer.featurize([a])[0]
        return encoder(atoms)

    return lambda atoms: CollapseMonitor(atoms, encode, stop_on_extrapolation=stop_on_extrapolation)


def compare_m3gnet_features(structure_a, structure_b, model_path):
    """Return the L2 distance between two M3GNet structure embeddings.

    Structures may be ASE Atoms, pymatgen Structures, or paths readable by ASE.
    The explicitly supplied model_path is an M3GNet checkpoint directory.
    This dimensionless descriptor distance is not a stability verdict.
    """
    from ._md_support import _copy_structure

    first = _copy_structure(structure_a)
    second = _copy_structure(structure_b)
    monitor = m3gnet_monitor_factory(model_path, stop_on_extrapolation=False)(first)
    return monitor.check_final(second)


def resolve_mace_collapse_threshold(tier: str = "hull_refresh", threshold: float | None = None) -> tuple[str, float]:
    """Resolve the MACE element_mean (L1+L2) collapse threshold for the given tier."""
    if tier not in MACE_COLLAPSE_THRESHOLDS:
        raise ValueError(f"tier must be one of {sorted(MACE_COLLAPSE_THRESHOLDS)}, got {tier!r}")
    if threshold is None:
        return tier, MACE_COLLAPSE_THRESHOLDS[tier]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
    value = float(threshold)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
    return tier, value


def mace_element_mean_l1_l2(atoms_a, atoms_b, featurizer) -> dict:
    """Compute element-mean concatenated MACE Δ(L1+L2) distance between two structures."""
    from mlip_kit.al.mlip_features.base import _element_means, get_element_order

    order = get_element_order([atoms_a, atoms_b])
    vec_a = _element_means(atoms_a, featurizer.extract_atomic(atoms_a), order).astype(np.float64)
    vec_b = _element_means(atoms_b, featurizer.extract_atomic(atoms_b), order).astype(np.float64)
    diff = vec_b - vec_a
    l1 = float(np.linalg.norm(diff, ord=1))
    l2 = float(np.linalg.norm(diff, ord=2))
    return {
        "score": l1 + l2,
        "l1_distance": l1,
        "l2_distance": l2,
        "elements": list(order),
        "vector_dim": int(vec_a.size),
    }


def assess_structure_collapse(
    initial_structure,
    final_structure,
    *,
    model_path=None,
    featurizer=None,
    calculator=None,
    device: str = "cpu",
    default_dtype: str = "float32",
    head: str | None = None,
    tier: str = "hull_refresh",
    threshold: float | None = None,
) -> dict:
    """Assess whether a relaxed structure has collapsed using MACE element_mean Δ(L1+L2).

    Two calibrated tiers are provided:
    - ``"initial_relax"`` (tier 1, default ``50.0``): initial unrelaxed structure relaxation.
    - ``"hull_refresh"`` (tier 2, default ``20.0``): convex hull / model refresh re-relaxation.
    """
    from mlip_kit.al.mlip_features.base import load_atoms
    from mlip_kit.al.mlip_features.mace import MACEFeaturizer

    resolved_tier, resolved_threshold = resolve_mace_collapse_threshold(tier, threshold)
    tier_label = _TIER_LABELS[resolved_tier]
    if featurizer is None:
        featurizer = MACEFeaturizer(
            model_path=model_path,
            calculator=calculator,
            device=device,
            default_dtype=default_dtype,
            head=head,
        )
    atoms_init = load_atoms(initial_structure)
    atoms_final = load_atoms(final_structure)
    metrics = mace_element_mean_l1_l2(atoms_init, atoms_final, featurizer)
    score = metrics["score"]
    collapsed = score > resolved_threshold
    reason = (
        f"MACE element_mean Δ(L1+L2)={score:.3f} > {resolved_threshold:.1f}"
        f"（{tier_label}阈值），结构变化过大/疑似崩塌"
        if collapsed
        else f"MACE element_mean Δ(L1+L2)={score:.3f} <= {resolved_threshold:.1f}"
        f"（{tier_label}阈值），结构变化正常"
    )
    return {
        "status": "collapsed" if collapsed else "normal",
        "collapsed": collapsed,
        "tier": resolved_tier,
        "tier_label": tier_label,
        "threshold": resolved_threshold,
        "metric": "mace_element_mean_l1_l2",
        "score": score,
        "l1_distance": metrics["l1_distance"],
        "l2_distance": metrics["l2_distance"],
        "margin": resolved_threshold - score,
        "elements": metrics["elements"],
        "vector_dim": metrics["vector_dim"],
        "reason": reason,
    }


def mace_collapse_monitor_factory(
    model_path=None,
    *,
    calculator=None,
    featurizer=None,
    device: str = "cuda",
    default_dtype: str = "float32",
    head: str | None = None,
    tier: str = "hull_refresh",
    threshold: float | None = None,
    stop_on_extrapolation: bool = True,
):
    """Create per-relaxation CollapseMonitors backed by MACE element_mean Δ(L1+L2)."""
    _, resolved_threshold = resolve_mace_collapse_threshold(tier, threshold)
    shared = featurizer

    def get_featurizer():
        nonlocal shared
        if shared is None:
            from mlip_kit.al.mlip_features.mace import MACEFeaturizer

            shared = MACEFeaturizer(
                model_path=model_path,
                calculator=calculator,
                device=device,
                default_dtype=default_dtype,
                head=head,
            )
        return shared

    def make(atoms):
        from mlip_kit.al.mlip_features.base import _element_means, get_element_order

        cached_initial = {}

        def distance(initial_atoms, current_atoms):
            feat = get_featurizer()
            order = get_element_order([initial_atoms, current_atoms])
            if order not in cached_initial:
                cached_initial[order] = _element_means(
                    initial_atoms, feat.extract_atomic(initial_atoms), order
                ).astype(np.float64)
            vec_init = cached_initial[order]
            vec_cur = _element_means(
                current_atoms, feat.extract_atomic(current_atoms), order
            ).astype(np.float64)
            diff = vec_cur - vec_init
            return float(np.linalg.norm(diff, ord=1) + np.linalg.norm(diff, ord=2))

        return CollapseMonitor(
            atoms,
            encoder=None,
            stop_on_extrapolation=stop_on_extrapolation,
            threshold=resolved_threshold,
            distance_fn=distance,
        )

    return make
