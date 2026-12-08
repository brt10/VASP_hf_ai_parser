# HFparser

**HFparser** reads the hyperfine (hf) output of a [VASP](https://www.vasp.at) calculation
(`LHYPERFINE = .TRUE.`) from an `OUTCAR` file and turns it into tables that can be compared
directly with electron paramagnetic resonance (EPR), ENDOR, ODMR and EDMR experiments.

For every nucleus with a significant coupling it gives the full hyperfine tensor, including VASP's
core-polarisation term, its principal values and axes, and the effective couplings for a
magnetic field along chosen crystal directions. Results are written as plain text, CSV and
ready-to-compile LaTeX tables. All couplings are in MHz.

HFparser was written to study paramagnetic point defects in wurtzite GaN, but it works for any
VASP hyperfine calculation.

## Features

- Reads the Fermi-contact, dipolar and diagonalised hyperfine tables for every ionic step.
- Identifies isotopes (for example ⁶⁹Ga, ¹⁴N, ¹H) from the `NGYROMAG` values in the OUTCAR, using a
  built-in table of nuclear gyromagnetic ratios.
- Builds the full tensor **A** = dipolar part + A_iso·**1**, with A_iso = A_tot + A_c
  (VASP's core-polarisation term A_1c, written A_c here), or without A_c (`-core False`).
- Selects nuclei by |A_iso| ≥ cutoff (default 15 MHz).
- Diagonalises **A** and reports principal values and principal-axis angles.
- Computes the field-direction couplings A∥, A⊥ and K = |**A**·**n**| for **B** ∥ c and/or
  **B** ∥ a (`-axis`).
- Writes a one-row-per-nucleus summary table with user-chosen labels (`-labels`).
- Follows one atom's couplings over all ionic or MD steps (`-md`).

## Requirements

- Python ≥ 3.8
- numpy and pandas (`pip install -r requirements.txt`)
- Optional: `pytest` for the tests (`pip install -r requirements-dev.txt`)
- Optional: `pdflatex` (with the `booktabs` and `longtable` packages) to compile the `.tex` tables

## Installation

```bash
git clone https://github.com/<your-account>/HFparser.git
cd HFparser
pip install -r requirements.txt
```

`HFparser.py` is a single self-contained script. You can also copy it into any folder that
holds an OUTCAR.

## Quick start

```bash
python HFparser.py                      # reads ./OUTCAR, cutoff 15 MHz
python HFparser.py -o run1/OUTCAR -cut 10
python HFparser.py -axis                # add B || c and B || a couplings
python HFparser.py -labels N1=301 Ga1=38   # summary table for chosen atoms
python HFparser.py -md 300              # atom 300 at every ionic step
python HFparser.py -h                   # all options
```

Output files are written to the current working directory.

## Command-line options

| Option | Default | Meaning |
|---|---|---|
| `-o PATH` | `./OUTCAR` | OUTCAR to read |
| `-cut MHz` | `15` | Select nuclei with \|A_iso\| ≥ cut (used for every output except `HFisoAll.txt`) |
| `-core True/False` | `True` | Include VASP's core-polarisation term A_c in A_iso and in the tensors |
| `-iso True/False` | `True` | Write `HFisoAll.txt` and `HFisoLarge.txt` |
| `-matrix True/False` | `True` | Write `HFmatrix.txt` |
| `-axis [c] [a]` | off | Write `HFtable_axes.tex`. `-axis` alone gives both c and a |
| `-labels [NAME=ION ...]` | off | Write `HFtable_summary.tex` for the listed OUTCAR ion numbers, in that order. `-labels` alone includes every selected atom, named by ion number |
| `-md ION` | `0` (off) | Write the couplings of atom ION at every ionic/MD step, plus their average |

Unless `-md` is given, only the last ionic step is used.

## Output files

| File | Contents |
|---|---|
| `HFvalues.txt` | VASP's diagonalised total tensor (Axx, Ayy, Azz) for the selected atoms, without A_c. With `-md`, the chosen atom at every step plus the average |
| `HFisoAll.txt` | Full Fermi-contact table for all atoms |
| `HFisoLarge.txt` | A_c, A_tot and A_tot + A_c for the selected atoms |
| `HFmatrix.txt` | Dipolar tensor and isotropic terms for the selected atoms |
| `HFmatrix.csv` | Full tensor, eigenvalues and principal-axis angles (eigenvectors with z ≥ 0) |
| `HFtable.tex` | LaTeX table of principal values and axis angles, with a generated caption |
| `HFtable_axes.tex` | (`-axis`) A_iso and, for each field direction, A∥, A⊥ and \|**A**·**n**\| |
| `HFtable_summary.tex` | (`-labels`) one row per labelled nucleus: A_iso, A_c, principal values A₁–A₃, θ, and A∥, A⊥, K for **B** ∥ c and **B** ∥ a |

The `.tex` files are complete LaTeX documents. The summary table also lists its bare table rows
as comments at the top, ready to paste into a manuscript.

## Definitions

With the electron spin quantised along the field direction **n**, the spin Hamiltonian
H = μ_B **B**·**g**·**S** + Σ (**S**·**A**·**I** − g_n μ_n **B**·**I** + **I**·**Q**·**I**)
gives, for each nucleus:

| Quantity | Definition | Meaning |
|---|---|---|
| A_iso | Tr(**A**)/3 = A_tot + A_c | Isotropic (Fermi-contact) coupling |
| A₁ ≤ A₂ ≤ A₃ | eigenvalues of **A** | Principal values |
| θ | angle between c and the principal axis whose value differs most from A_iso | Orientation of the major axis (for example a p-orbital lobe) |
| A∥ | **n**·**A**·**n** | Secular part, the "A∥c" usually tabulated in the literature |
| A⊥ | (K² − A∥²)^½ | Pseudo-secular part |
| K | \|**A**·**n**\| | Effective coupling: the EPR hyperfine splitting when \|A\| ≫ ν_L |

Neglecting the quadrupole term, the nuclear (ENDOR) frequencies are

ν± = [(A∥/2 ∓ ν_L)² + (A⊥/2)²]^½,

where ν_L is the nuclear Larmor frequency. For ν_L ≫ |A|, first-order formulas use A∥ only. For
|A| ≫ ν_L, as for most Ga and N couplings at X band, the EPR splitting approaches K.

## Example and tests

`examples/N_split_interstitial/` contains an OUTCAR for the neutral (N–N)_N split interstitial
in a 301-atom GaN supercell (Ga₁₅₀N₁₅₁, HSE with 31% exact exchange, seven ionic steps). It also
holds the reference outputs of two runs:

```bash
cd examples/N_split_interstitial
sh run_example.sh            # regenerates expected/ and expected_md300/  (Windows: run_example.bat)
```

- `expected/` comes from
  `python HFparser.py -o OUTCAR -cut 15 -axis c a -labels N1=301 N2=300 Ga1=38 Ga2=110 Ga3=113 Ga4=128 Ga5=92 Ga6=146`.
- `expected_md300/` comes from `python HFparser.py -o OUTCAR -md 300 -iso False -matrix False`.

To check an installation, run from the repository root:

```bash
python -m pytest -q
```

The tests rerun both commands and compare every output file with the references. They also
check tensor symmetry, the trace, K² = A∥² + A⊥², and a few known coupling values.

## Notes and limitations

- **B ∥ a** uses the first lattice vector of the cell as the a direction. This is correct for
  supercells built as n×n×m multiples of the primitive cell. For rotated cells, such as
  (3√3×3√3)R30°, that vector is 30° from a.
- Check VASP's core term for outliers. A_c is normally about 1% of A_tot for Ga. A much larger
  value in a single ionic step is a numerical artifact.
- The output is only as converged as the OUTCAR. Use `-md` to see how the couplings change over
  the ionic steps.
- Isotopes are matched to `NGYROMAG` by value. If a value is not in the built-in table, the
  element symbol is used without a mass number.

## Citation

If you use HFparser in published work, please cite this repository (see `CITATION.cff`).

## License

MIT License. See `LICENSE`.
