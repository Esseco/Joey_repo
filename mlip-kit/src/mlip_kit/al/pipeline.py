"""End-to-end active learning pipeline tying generators, featurizers, QBC, weights, and samplers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import write

from .mlip_features.base import BaseFeaturizer, FeatureSet, get_element_order
from .generators.base import BaseGenerator, ensure_atoms_list
from .qbc.committee import CommitteeEvaluator
from .samplers.base import BaseSampler, SelectionResult, nearest_distances
from .samplers.kmeans_pp import KMeansPlusPlusSampler
from .feature_weights.base import WeightFunction, WeightOutput
from .feature_weights.builtin import UniformWeight


@dataclass
class PipelineOutput:
    """Complete output of an active learning selection round."""

    candidates: list[Atoms]
    candidate_ids: list[str]
    features: FeatureSet
    qbc_df: pd.DataFrame | None
    selection: SelectionResult

    @property
    def selected_structures(self) -> list[Atoms]:
        """Return the selected ``Atoms`` objects in selection order."""
        id_to_atoms = dict(zip(self.candidate_ids, self.candidates))
        return [id_to_atoms[sid] for sid in self.selection.selected_ids]

    def export(self, output_dir: str | Path) -> dict[str, Path]:
        """Write ``selected.extxyz``, ``weights_all.csv``, and optional ``qbc.csv``."""
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        selected_path = root / "selected.extxyz"
        weights_path = root / "weights_all.csv"
        write(str(selected_path), self.selected_structures)
        self.selection.save_weights(weights_path)
        out = {"selected": selected_path, "weights_all": weights_path}
        if self.qbc_df is not None:
            qbc_path = root / "qbc.csv"
            self.qbc_df.to_csv(qbc_path)
            out["qbc"] = qbc_path
        return out


@dataclass(frozen=True)
class SamplingBatch:
    """Configure one batch of selection from the remaining candidate pool."""

    sampler: BaseSampler
    min_count: int | None = None
    max_count: int | None = None
    min_weight: float | None = None
    min_reference_distance: float | None = None

    def __post_init__(self) -> None:
        for name, count in (("min_count", self.min_count), ("max_count", self.max_count)):
            if count is not None and (isinstance(count, bool) or not isinstance(count, Integral) or count < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.min_count is not None and self.max_count is not None and self.min_count > self.max_count:
            raise ValueError("min_count cannot exceed max_count")
        thresholds = (("min_weight", self.min_weight), ("min_reference_distance", self.min_reference_distance))
        for name, value in thresholds:
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass
class SamplingBatchOutput:
    """Accepted picks and the reason sampling ended for this batch."""

    selected_ids: list[str]
    selected_structures: list[Atoms]
    stop_reason: str
    trigger_id: str | None = None
    trigger_weight: float | None = None


@dataclass
class BatchedPipelineOutput:
    """Batch results in configuration order and IDs still available after the last batch."""

    batches: list[SamplingBatchOutput]
    remaining_ids: list[str]


def _structure_key(atoms: Atoms) -> bytes:
    """Match stored geometries in atom order, at extxyz coordinate precision."""
    positions = np.round(atoms.positions, decimals=8) + 0.0
    cell = np.round(atoms.cell.array, decimals=8) + 0.0
    digest = sha256()
    for array in (atoms.numbers, positions, cell, atoms.pbc):
        digest.update(array.tobytes())
    return digest.digest()


class ActiveLearningPipeline:
    """Orchestrate candidate generation, MLIP featurization, QBC, weighting, and sampling."""

    def __init__(
        self,
        *,
        featurizer: BaseFeaturizer,
        sampler: BaseSampler | None = None,
        weight_fn: WeightFunction | None = None,
        generator: BaseGenerator | None = None,
        qbc_evaluator: CommitteeEvaluator | None = None,
    ) -> None:
        self.featurizer = featurizer
        self.sampler = sampler
        self.weight_fn = weight_fn or UniformWeight()
        self.generator = generator
        self.qbc_evaluator = qbc_evaluator

    def run(
        self,
        structures: Sequence[Atoms | str | Path],
        *,
        labeled_structures: Sequence[Atoms | str | Path] | None = None,
        pinned_ids: Sequence[str] | None = None,
        n_select: int | None = 10,
        aggregation: str | None = None,
        include_stress: bool = False,
        cache_path: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> PipelineOutput:
        """Run one active-learning round and optionally export artifacts."""
        if self.sampler is None:
            raise ValueError("run requires a sampler on the pipeline")
        candidates, cand_ids = self._candidate_pool(structures)
        lab_atoms = ensure_atoms_list(labeled_structures) if labeled_structures else []
        cand_fs, labeled_fs, qbc_df, weight_out = self._prepare_pool(
            candidates, cand_ids, lab_atoms,
            aggregation=aggregation, include_stress=include_stress, cache_path=cache_path,
        )

        sampler_kwargs = {}
        if isinstance(self.sampler, KMeansPlusPlusSampler) and self.sampler.qbc_thresholds_mev is not None:
            sampler_kwargs["qbc_df"] = qbc_df
        selection = self.sampler.select(
            cand_fs.to_mapping(),
            labeled=labeled_fs.to_mapping() if labeled_fs is not None else None,
            pinned=pinned_ids,
            weights=weight_out,
            n_select=n_select,
            **sampler_kwargs,
        )

        # Merge QBC columns into all_weights_df so one table holds everything.
        if qbc_df is not None:
            for col in qbc_df.columns:
                if col not in selection.all_weights_df.columns:
                    selection.all_weights_df[col] = qbc_df.loc[selection.all_weights_df.index, col]

        result = PipelineOutput(
            candidates=candidates,
            candidate_ids=cand_ids,
            features=cand_fs,
            qbc_df=qbc_df,
            selection=selection,
        )
        if output_dir is not None:
            result.export(output_dir)
        return result

    def run_batched(
        self,
        structures: Sequence[Atoms | str | Path],
        *,
        batches: Sequence[SamplingBatch],
        labeled_structures: Sequence[Atoms | str | Path] | None = None,
        aggregation: str | None = None,
        include_stress: bool = False,
    ) -> BatchedPipelineOutput:
        """Sample successive batches, carrying accepted picks into the reference set."""
        candidates, cand_ids = self._candidate_pool(structures)
        lab_atoms = ensure_atoms_list(labeled_structures) if labeled_structures else []
        labeled_ids = {str(atoms.info["id"]) for atoms in lab_atoms if atoms.info.get("id") is not None}
        seen = {_structure_key(atoms) for atoms in lab_atoms}
        pool: dict[str, Atoms] = {}
        for sid, atoms in zip(cand_ids, candidates):
            key = _structure_key(atoms)
            if (atoms.info.get("id") is not None and sid in labeled_ids) or key in seen:
                continue
            if sid in pool:
                raise ValueError(f"Duplicate candidate ID for distinct structures: {sid!r}")
            pool[sid] = atoms
            seen.add(key)

        if not batches:
            return BatchedPipelineOutput([], list(pool))
        if not pool:
            return BatchedPipelineOutput([
                SamplingBatchOutput([], [], "max_count" if batch.max_count == 0 else "exhausted")
                for batch in batches
            ], [])

        cand_fs, labeled_fs, qbc_df, weights = self._prepare_pool(
            list(pool.values()), list(pool), lab_atoms,
            aggregation=aggregation, include_stress=include_stress, cache_path=None,
        )
        remaining = cand_fs.to_mapping()
        references = labeled_fs.to_mapping() if labeled_fs is not None else {}
        weight_by_id = weights.to_mapping()
        outputs: list[SamplingBatchOutput] = []
        for batch in batches:
            eligible = remaining
            if batch.min_reference_distance and remaining and references:
                distances = nearest_distances(
                    np.stack(list(remaining.values())), np.stack(list(references.values())),
                    batch.sampler.chunk_size,
                )
                eligible = {
                    sid: features for (sid, features), distance in zip(remaining.items(), distances)
                    if distance >= batch.min_reference_distance
                }
            limit = batch.max_count if batch.max_count is not None else len(eligible)
            trigger_id = None

            def stop_before(sid: str, n_accepted: int) -> bool:
                nonlocal trigger_id
                if batch.min_weight is None or n_accepted < (batch.min_count or 0):
                    return False
                if weight_by_id[sid] >= batch.min_weight:
                    return False
                trigger_id = sid
                return True

            selected_ids: list[str] = []
            if eligible and limit:
                sampler_kwargs: dict[str, Any] = {}
                is_kmeans = isinstance(batch.sampler, KMeansPlusPlusSampler)
                if is_kmeans:
                    if batch.sampler.qbc_thresholds_mev is not None:
                        sampler_kwargs["qbc_df"] = qbc_df
                    if batch.min_weight is not None:
                        sampler_kwargs["stop_before"] = stop_before
                selection = batch.sampler.select(
                    eligible, labeled=references, weights=weights, n_select=limit, **sampler_kwargs,
                )
                selected_ids = selection.selected_ids
                if not is_kmeans and batch.min_weight is not None:
                    for index, sid in enumerate(selected_ids):
                        if stop_before(sid, index):
                            selected_ids = selected_ids[:index]
                            break

            for sid in selected_ids:
                references[f"labeled_{len(references):05d}"] = remaining.pop(sid)
            stop_reason = "exhausted"
            if trigger_id is not None:
                stop_reason = "min_weight"
            elif len(selected_ids) == batch.max_count:
                stop_reason = "max_count"
            outputs.append(SamplingBatchOutput(
                selected_ids, [pool[sid] for sid in selected_ids], stop_reason,
                trigger_id, weight_by_id[trigger_id] if trigger_id is not None else None,
            ))

        return BatchedPipelineOutput(outputs, list(remaining))

    def _candidate_pool(
        self, structures: Sequence[Atoms | str | Path],
    ) -> tuple[list[Atoms], list[str]]:
        if self.generator is not None:
            candidates = self.generator.generate(structures)
        else:
            candidates = ensure_atoms_list(structures)

        cand_ids = [
            str(a.info.get("id", f"cand_{i:05d}"))
            for i, a in enumerate(candidates)
        ]
        return candidates, cand_ids

    def _prepare_pool(
        self,
        candidates: list[Atoms],
        cand_ids: list[str],
        lab_atoms: list[Atoms],
        *,
        aggregation: str | None,
        include_stress: bool,
        cache_path: str | Path | None,
    ) -> tuple[FeatureSet, FeatureSet | None, pd.DataFrame | None, WeightOutput]:
        if aggregation is None:
            aggregation = self.featurizer.default_aggregation
        feature_kwargs = {}
        if aggregation == "element_mean":
            feature_kwargs["element_order"] = get_element_order([*candidates, *lab_atoms])
        cand_fs = self.featurizer.featurize(
            candidates,
            ids=cand_ids,
            aggregation=aggregation,
            cache_path=cache_path,
            **feature_kwargs,
        )

        labeled_fs: FeatureSet | None = None
        if lab_atoms:
            lab_ids = [f"labeled_{i:05d}" for i in range(len(lab_atoms))]
            labeled_fs = self.featurizer.featurize(
                lab_atoms, ids=lab_ids, aggregation=aggregation, **feature_kwargs
            )

        qbc_df: pd.DataFrame | None = None
        if self.qbc_evaluator is not None:
            qbc_df = self.qbc_evaluator.evaluate_batch(
                candidates,
                ids=cand_ids,
                include_stress=include_stress,
            )

        weight_out = self.weight_fn(
            cand_fs.features,
            ids=cand_fs.ids,
            labeled_features=labeled_fs.features if labeled_fs is not None else None,
            qbc_df=qbc_df,
            metadata=cand_fs.metadata,
        )

        return cand_fs, labeled_fs, qbc_df, weight_out
