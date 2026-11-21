"""End-to-end active learning pipeline tying generators, featurizers, QBC, weights, and samplers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from ase import Atoms
from ase.io import write

from .mlip_features.base import BaseFeaturizer, FeatureSet
from .generators.base import BaseGenerator, ensure_atoms_list
from .qbc.committee import CommitteeEvaluator
from .samplers.base import BaseSampler, SelectionResult
from .feature_weights.base import WeightFunction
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


class ActiveLearningPipeline:
    """Orchestrate candidate generation, MLIP featurization, QBC, weighting, and sampling."""

    def __init__(
        self,
        *,
        featurizer: BaseFeaturizer,
        sampler: BaseSampler,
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
        aggregation: str = "mean",
        include_stress: bool = False,
        cache_path: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> PipelineOutput:
        """Run one active-learning round and optionally export artifacts."""
        if self.generator is not None:
            candidates = self.generator.generate(structures)
        else:
            candidates = ensure_atoms_list(structures)

        cand_ids = [
            str(a.info.get("id", f"cand_{i:05d}"))
            for i, a in enumerate(candidates)
        ]
        cand_fs = self.featurizer.featurize(
            candidates,
            ids=cand_ids,
            aggregation=aggregation,
            cache_path=cache_path,
        )

        labeled_fs: FeatureSet | None = None
        if labeled_structures:
            lab_atoms = ensure_atoms_list(labeled_structures)
            lab_ids = [f"labeled_{i:05d}" for i in range(len(lab_atoms))]
            labeled_fs = self.featurizer.featurize(lab_atoms, ids=lab_ids, aggregation=aggregation)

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

        selection = self.sampler.select(
            cand_fs.to_mapping(),
            labeled=labeled_fs.to_mapping() if labeled_fs is not None else None,
            pinned=pinned_ids,
            weights=weight_out,
            n_select=n_select,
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
