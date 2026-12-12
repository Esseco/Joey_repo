from functools import wraps

import numpy as np
import pytest
from ase import Atoms

from mlip_kit.md.transport import analyze_diffusion_uncertainty


def test_native_kinisi_msd_and_diffusion_variances(monkeypatch):
    pytest.importorskip("kinisi", minversion="2.1")
    from kinisi.analyze import DiffusionAnalyzer

    rng = np.random.default_rng(17)
    initial = Atoms("Li12O8", positions=rng.uniform(8, 32, size=(20, 3)),
                    cell=[40, 40, 40], pbc=True)
    frames = []
    for displacement in np.cumsum(rng.normal(0, 0.12, size=(181, 12, 3)), axis=0):
        atoms = initial.copy()
        atoms.positions[:12] += displacement
        frames.append(atoms)

    analyzers = []
    from_ase = DiffusionAnalyzer.from_ase

    @wraps(from_ase.__func__)
    def record_analyzer(cls, *args, **kwargs):
        analyzer = from_ase(*args, **kwargs)
        analyzers.append(analyzer)
        return analyzer

    monkeypatch.setattr(DiffusionAnalyzer, "from_ase", classmethod(record_analyzer))
    result = analyze_diffusion_uncertainty(
        frames, species="Li", frame_interval_ps=0.1, fit_start_ps=0.5,
        fit_end_ps=3.0, temperature_K=800, volume_A3=64000,
        n_samples=100, max_lags=12, seed=42,
    )
    assert result.status == "estimated"
    native = analyzers[0]
    assert result.msd_lag_times_ps == pytest.approx(native.dt.to(unit="ps").values)
    assert result.msd_A2 == pytest.approx(native.msd.to(unit="angstrom^2").values)
    assert result.msd_variance_A4 == pytest.approx(native.msd.to(unit="angstrom^2").variances)
    assert all(value > 0 for value in result.msd_variance_A4)
    samples = native.D.to(unit="cm^2/s").values
    assert result.diffusion_variance_cm4_s2 == pytest.approx(np.var(samples), abs=0)
    assert result.diffusion_variance_cm4_s2 > 0
