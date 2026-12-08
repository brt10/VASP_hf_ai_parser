"""Regression and consistency tests for HFparser.py.

Run from the repository root:
    python -m pytest -q

The regression tests run HFparser.py on examples/N_split_interstitial/OUTCAR
and compare every output file with the reference copy in that example's
expected/ and expected_md300/ folders. If you change the output format on
purpose, regenerate the references with examples/N_split_interstitial/run_example.sh.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "HFparser.py"
EXAMPLE = ROOT / "examples" / "N_split_interstitial"
OUTCAR = EXAMPLE / "OUTCAR"
LABELS = ["N1=301", "N2=300", "Ga1=38", "Ga2=110", "Ga3=113", "Ga4=128", "Ga5=92", "Ga6=146"]

sys.path.insert(0, str(ROOT))
import HFparser as H  # noqa: E402


def run(args, cwd):
    """Run HFparser.py with the given arguments in cwd; return its screen output."""
    result = subprocess.run([sys.executable, str(SCRIPT), "-o", str(OUTCAR), *args],
                            cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def compare_with_reference(workdir, reference):
    """Every reference file except screen_output.txt (which holds paths) must match exactly."""
    files = sorted(p.name for p in reference.iterdir() if p.name != "screen_output.txt")
    assert files, f"no reference files in {reference}"
    for name in files:
        produced = workdir / name
        assert produced.exists(), f"{name} was not written"
        assert produced.read_text() == (reference / name).read_text(), f"{name} differs from reference"


def test_full_run_matches_reference(tmp_path):
    run(["-cut", "15", "-axis", "c", "a", "-labels", *LABELS], tmp_path)
    compare_with_reference(tmp_path, EXAMPLE / "expected")


def test_md_run_matches_reference(tmp_path):
    run(["-md", "300", "-iso", "False", "-matrix", "False"], tmp_path)
    compare_with_reference(tmp_path, EXAMPLE / "expected_md300")


@pytest.fixture(scope="module")
def last_step():
    lines = OUTCAR.read_text().splitlines(keepends=True)
    fermi = H.read_blocks(lines, H.FERMI_HEADER)
    dipolar = H.read_blocks(lines, H.DIPOLAR_HEADER)
    return lines, fermi, dipolar


def test_reads_all_ionic_steps(last_step):
    lines, fermi, dipolar = last_step
    assert len(fermi) == len(dipolar) == 7
    species, counts = H.read_species(lines)
    assert list(species) == ["Ga", "N"] and list(counts) == [150, 151]


@pytest.mark.parametrize("ion", [38, 110, 300, 301])
def test_tensor_properties(last_step, ion):
    """Full tensor is symmetric, its trace/3 is A_iso, and K^2 = A_par^2 + A_perp^2."""
    _, fermi, dipolar = last_step
    a_iso = H.isotropic(fermi[-1][ion], True)
    A = H.full_tensor(dipolar[-1][ion], a_iso)
    assert np.allclose(A, A.T)
    assert np.isclose(np.trace(A) / 3, a_iso, atol=0.01)  # OUTCAR dipolar terms are rounded to 0.001 MHz
    for n in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
        a_par, a_perp, k, _ = H.field_couplings(A, n)
        assert np.isclose(k, np.linalg.norm(A @ n))
        assert np.isclose(k ** 2, a_par ** 2 + a_perp ** 2)


def test_known_values(last_step):
    """Spot-check published values (MHz): N2 (ion 300) and Ga1 (ion 38), B || c."""
    _, fermi, dipolar = last_step
    expected = {300: (17.0, 28.0, 34.3, 44.3), 38: (100.0, 124.5, 16.9, 125.7)}
    for ion, (iso, a_par, a_perp, k) in expected.items():
        a_iso = H.isotropic(fermi[-1][ion], True)
        A = H.full_tensor(dipolar[-1][ion], a_iso)
        p, q, kk, _ = H.field_couplings(A, np.array([0.0, 0.0, 1.0]))
        assert np.allclose([a_iso, p, q, kk], [iso, a_par, a_perp, k], atol=0.06)
