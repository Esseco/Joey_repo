"""Unified structure and site feature extraction."""

from mlip_kit.al.physics_features.api import (
    FeatureExtractor,
    FeatureResult,
    extract_features,
    extract_many,
    load_structure,
)
from mlip_kit.al.physics_features.crystalnn import CrystalNNCounter, CrystalNNFingerprints
from mlip_kit.al.physics_features.geometry import GeometryFeatures
from mlip_kit.al.physics_features.geometry_extractor import StructureFeatureExtractor
from mlip_kit.al.physics_features.mlip import MLIPFeatures
from mlip_kit.al.physics_features.registry import (
    FEATURE_SETS,
    FeatureSet,
    available_sets,
    check_dependencies,
    resolve_level,
    resolve_sets,
    select_names,
)

__all__ = [
    "CrystalNNCounter",
    "CrystalNNFingerprints",
    "FEATURE_SETS",
    "FeatureExtractor",
    "FeatureResult",
    "FeatureSet",
    "GeometryFeatures",
    "MLIPFeatures",
    "StructureFeatureExtractor",
    "available_sets",
    "check_dependencies",
    "extract_features",
    "extract_many",
    "load_structure",
    "resolve_level",
    "resolve_sets",
    "select_names",
]
