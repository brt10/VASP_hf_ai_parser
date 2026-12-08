# Changelog

## 1.0.0 (2026-12-08)

First public release.

- Reads Fermi-contact, dipolar and diagonalised hyperfine tables from a VASP OUTCAR.
- Includes VASP's core-polarisation term A_c in A_iso by default (`-core`).
- Principal values and axes of the full tensor (`HFmatrix.csv`, `HFtable.tex`).
- Field-direction couplings A_par, A_perp and K for B || c and B || a (`-axis`).
- Labelled summary table with A_iso, A_c, A1–A3, theta, A_par, A_perp and K (`-labels`).
- Couplings of one atom over all ionic steps (`-md`).
- Example OUTCAR with reference outputs and pytest regression tests.
