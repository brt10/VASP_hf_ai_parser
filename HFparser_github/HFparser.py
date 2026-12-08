#!/usr/bin/env python3
"""
HFparser.py - extract hyperfine (HF) couplings from a VASP OUTCAR.

Inputs
  OUTCAR          VASP output from a run with LHYPERFINE = .TRUE.  (path set by -o)
                  Nuclear gyromagnetic ratios used to label isotopes (e.g. 69Ga, 14N)
                  are built into this script (GYRO_TABLE), so no other file is needed.

Outputs (written to the working directory, all couplings in MHz)
  HFvalues.txt    diagonalised total HF tensor (Axx, Ayy, Azz) for the selected atoms;
                  with -md N: atom N at every ionic/MD step, plus the average
  HFisoAll.txt    full Fermi-contact table                                    (-iso True)
  HFisoLarge.txt  Fermi-contact terms for the selected atoms                 (-iso True)
  HFmatrix.txt    dipolar tensor + isotropic terms for those atoms            (-matrix True)
  HFmatrix.csv    full tensor, eigenvalues, principal-axis angles
  HFtable.tex     LaTeX table built from the same data as HFmatrix.csv
  HFtable_axes.tex  (-axis) one table with A_iso and, for B || c and B || a:
                    A_par  = n.A.n                      (secular part, "A||c" in the literature)
                    A_perp = sqrt(|A.n|^2 - A_par^2)    (pseudo-secular part)
                    |A.n|                               (full coupling vector length)
  HFtable_summary.tex  (-labels) one row per labelled atom: A_iso, A_c, principal values
                    A1-A3, theta (angle of the major axis from c), and A_par, A_perp,
                    K = |A.n| for B || c and B || a

Unless -md is given, only the last ionic step in the OUTCAR is used.

Tensor and selection: A = dipolar tensor + A_iso on the diagonal, with
A_iso = A_tot + A_1c (default, -core True) or A_iso = A_tot (-core False, no VASP
core-polarisation term A_1c). Atoms are selected with |A_iso| >= cut using the same
choice, for every output except HFisoAll.txt.

Field-direction couplings (spin Hamiltonian H = beta S.g.B + S.A.I + I.Q.I - g_n beta_n I.B):
with the electron spin quantised along the field direction n, a nucleus sees
m_s (A.n) - nu_L n, so its frequencies are
    nu(m_s) = sqrt((m_s A_par - nu_L)^2 + (m_s A_perp)^2)      (Q neglected).
For nu_L >> |A| only A_par matters to first order (first-order EPR/ENDOR formulas);
for |A| >> nu_L the splitting approaches |A.n|.

Usage
  python HFparser.py                       # ./OUTCAR, cutoff 15 MHz
  python HFparser.py -o run1/OUTCAR -cut 5
  python HFparser.py -iso False -matrix False
  python HFparser.py -md 300               # atom 300 over all MD steps
  python HFparser.py -axis                 # also write HFtable_axes.tex (B || c and B || a)
  python HFparser.py -axis c               # same table with the B || c columns only
  python HFparser.py -axis -core False     # leave out the A_1c core term
  python HFparser.py -labels N1=301 N2=300 # also write HFtable_summary.tex for these atoms
  python HFparser.py -labels               # same table for every selected atom (named by ion)

Example (examples/N_split_interstitial; (N-N)_N split interstitial in GaN, HSE alpha = 0.31):
  python HFparser.py -o OUTCAR -cut 15 -axis c a -labels N1=301 N2=300 Ga1=38 Ga2=110 Ga3=113 Ga4=128 Ga5=92 Ga6=146
"""
import argparse
import csv

import numpy as np
import pandas as pd

# Section titles exactly as VASP prints them in the OUTCAR.
FERMI_HEADER = "Fermi contact (isotropic) hyperfine coupling parameter (MHz)"
DIPOLAR_HEADER = "Dipolar hyperfine coupling parameters (MHz)"
TOTAL_HEADER = "Total hyperfine coupling parameters after diagonalization (MHz)"

# Nuclear gyromagnetic ratios (MHz/T): (element symbol, mass number, gamma).
# Taken from GyroTable.csv; deuterium and tritium are listed as H-2 and H-3
# because VASP labels them H. Used to match NGYROMAG to an isotope.
GYRO_TABLE = [
    ("H", 1, 42.577479), ("H", 2, 6.535903), ("H", 3, 45.414838),
    ("He", 3, -32.436045), ("Li", 6, 6.266099), ("Li", 7, 16.548177),
    ("Be", 9, -5.983380), ("B", 10, 4.574734), ("B", 11, 13.661608),
    ("C", 13, 10.707746), ("N", 14, 3.076273), ("N", 15, -4.315255),
    ("O", 17, -5.773483), ("F", 19, 40.069244), ("Ne", 21, -3.362580),
    ("Na", 22, 4.436349), ("Na", 23, 11.268734), ("Mg", 25, -2.607933),
    ("Al", 26, 4.273226), ("Al", 27, 11.100630), ("Si", 29, -8.461871),
    ("P", 31, 17.241162), ("S", 33, 3.268822), ("Cl", 35, 4.175657),
    ("Cl", 36, 4.897135), ("Cl", 37, 3.475903), ("Ar", 39, -3.462835),
    ("K", 39, 1.989344), ("K", 40, -2.473474), ("K", 41, 1.091921),
    ("Ca", 41, -3.472483), ("Ca", 43, -2.868992), ("Sc", 45, 10.353659),
    ("Ti", 47, -2.403068), ("Ti", 49, -2.403730), ("V", 50, 4.248579),
    ("V", 51, 11.208261), ("Cr", 53, -2.410315), ("Mn", 53, 10.961289),
    ("Mn", 55, 10.570707), ("Fe", 57, 1.381824), ("Co", 59, 10.050934),
    ("Co", 60, 5.791646), ("Ni", 61, -3.809518), ("Ni", 63, 7.561612),
    ("Cu", 63, 11.311420), ("Cu", 65, 12.116874), ("Zn", 67, 2.667450),
    ("Ga", 69, 10.239785), ("Ga", 71, 13.010903), ("Ge", 73, -1.487659),
    ("As", 75, 7.309051), ("Se", 77, 8.134222), ("Se", 79, -2.217086),
    ("Br", 79, 10.695006), ("Br", 81, 11.528410), ("Kr", 81, -1.975341),
    ("Kr", 83, -1.644329), ("Kr", 85, -1.703226), ("Rb", 85, 4.125530),
    ("Rb", 87, 13.981310), ("Sr", 87, -1.851714), ("Y", 89, -2.093134),
    ("Zr", 91, -3.970456), ("Nb", 91, 11.032433), ("Nb", 92, 5.586272),
    ("Nb", 93, 10.439565), ("Mo", 95, -2.784381), ("Mo", 97, -2.842922),
    ("Tc", 97, 9.858554), ("Tc", 99, 9.618019), ("Ru", 99, -1.954433),
    ("Ru", 101, -2.189209), ("Rh", 103, -1.345998), ("Pd", 105, -1.957482),
    ("Ag", 107, -1.730634), ("Ag", 109, 1.989649), ("Cd", 111, -9.055641),
    ("Cd", 113, -9.471834), ("In", 113, 9.351736), ("In", 115, 9.371724),
    ("Sn", 115, -13.985934), ("Sn", 117, -15.237564), ("Sn", 119, -15.944941),
    ("Sn", 121, 3.541457), ("Sb", 121, 10.238667), ("Sb", 123, 5.544239),
    ("Sb", 125, 5.727834), ("Te", 123, -11.217408), ("Te", 125, -13.522480),
    ("I", 127, 8.563831), ("I", 129, 5.698433), ("Xe", 129, -11.860161),
    ("Xe", 131, 3.515769), ("Cs", 133, 5.614149), ("Cs", 134, 5.696554),
    ("Cs", 135, 5.941920), ("Cs", 137, 6.179527), ("Ba", 133, 11.767759),
    ("Ba", 135, 4.258997), ("Ba", 137, 4.764121), ("La", 137, 5.871575),
    ("La", 138, 5.653525), ("La", 139, 6.052557), ("Pr", 141, 13.007193),
    ("Nd", 143, -2.319446), ("Nd", 145, -1.428692), ("Pm", 145, 11.586342),
    ("Pm", 147, 5.618940), ("Sm", 147, -1.761908), ("Sm", 149, -1.454173),
    ("Sm", 151, -1.099178), ("Eu", 150, 4.119249), ("Eu", 151, 10.560341),
    ("Eu", 152, -4.917589), ("Eu", 153, 4.663198), ("Eu", 154, -5.081729),
    ("Eu", 155, 4.622341), ("Gd", 155, -1.316676), ("Gd", 157, -1.726771),
    ("Tb", 157, 10.315910), ("Tb", 158, 4.454135), ("Tb", 159, 10.209193),
    ("Dy", 161, -1.460489), ("Dy", 163, 2.045904), ("Ho", 163, 9.190670),
    ("Ho", 165, 9.059997), ("Ho", 166, 3.941970), ("Er", 167, -1.224624),
    ("Tm", 169, -3.521638), ("Tm", 171, -3.506393), ("Yb", 171, 7.505205),
    ("Yb", 173, -2.067247), ("Lu", 173, 4.950330), ("Lu", 174, 15.107980),
    ("Lu", 175, 4.847316), ("Lu", 176, 3.441056), ("Hf", 177, 1.722706),
    ("Hf", 179, -1.082239), ("Ta", 179, 4.978642), ("Ta", 180, 4.077240),
    ("Ta", 181, 5.150695), ("W", 183, 1.789632), ("Re", 185, 9.683742),
    ("Re", 187, 9.784361), ("Os", 187, 0.982095), ("Os", 189, 3.341745),
    ("Ir", 191, 0.763276), ("Ir", 193, 0.828322), ("Pt", 193, 9.162357),
    ("Pt", 195, 9.258402), ("Au", 197, 0.737867), ("Hg", 199, 7.682049),
    ("Hg", 201, -2.835605), ("Tl", 203, 24.636221), ("Tl", 204, 0.343017),
    ("Tl", 205, 24.880144), ("Pb", 205, 2.162987), ("Pb", 207, 9.003807),
    ("Bi", 207, 6.899124), ("Bi", 208, 6.970099), ("Bi", 209, 6.931478),
    ("Po", 209, 10.366727), ("Ac", 227, 6.199709), ("Th", 229, 1.402557),
    ("Pa", 231, 10.112640), ("U", 233, -1.798932), ("U", 235, -0.827596),
    ("Np", 237, 9.634958), ("Pu", 239, 3.079528), ("Pu", 241, -2.067247),
    ("Am", 241, 4.878460), ("Am", 243, 4.634537), ("Cm", 243, 1.219615),
    ("Cm", 245, 1.088942), ("Cm", 247, 0.609807),
]


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def str2bool(text):
    """Parse True/False flags. (argparse's type=bool turns *any* text, even 'False', into True.)"""
    value = text.strip().lower()
    if value in ("true", "t", "yes", "y", "1"):
        return True
    if value in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got {text!r}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract hyperfine couplings from a VASP OUTCAR.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", default="./OUTCAR", help="OUTCAR file location")
    parser.add_argument("-cut", type=float, default=15.0,
                        help="cutoff in MHz: atoms with |A_iso| >= cut are selected for every "
                             "output except HFisoAll.txt (A_iso as set by -core)")
    parser.add_argument("-core", type=str2bool, default=True,
                        help="include VASP's core-polarisation term: A_iso = A_tot + A_1c "
                             "(True) or A_iso = A_tot (False); used for the tensors and the selection")
    parser.add_argument("-iso", type=str2bool, default=True,
                        help="write HFisoAll.txt and HFisoLarge.txt")
    parser.add_argument("-matrix", type=str2bool, default=True,
                        help="write HFmatrix.txt (dipolar matrix elements)")
    parser.add_argument("-axis", nargs="*", choices=["a", "c"], default=None,
                        help="also write HFtable_axes.tex: A_iso plus A_par = n.A.n, A_perp and "
                             "|A.n| for B along c and/or a; '-axis' alone gives both c and a")
    parser.add_argument("-labels", nargs="*", default=None, metavar="NAME=ION",
                        help="also write HFtable_summary.tex (A_iso, A_c, A1-A3, theta, and "
                             "A_par, A_perp, K for B || c and B || a), one row per atom given as "
                             "NAME=ION (OUTCAR ion number), in that order; '-labels' alone "
                             "gives every selected atom, named by ion number")
    parser.add_argument("-md", type=int, default=0,
                        help="atom number: write its HF values for every MD step (0 = off)")
    return parser.parse_args()


# --------------------------------------------------------------------------
# Reading the OUTCAR
# --------------------------------------------------------------------------
def read_blocks(lines, header):
    """Return every table that follows `header`, one table per ionic step.

    A table is a dict {ion number: [column values]}. VASP frames each table with
    dashed lines; data rows are the lines that start with an ion number, and the
    table ends at the first dashed line after the data.
    """
    blocks = []
    i = 0
    while i < len(lines):
        if header in lines[i]:
            table = {}
            i += 1
            while i < len(lines):
                parts = lines[i].split()
                if parts and parts[0].isdigit():
                    table[int(parts[0])] = [float(x) for x in parts[1:]]
                elif table and lines[i].strip().startswith("---"):
                    break
                i += 1
            blocks.append(table)
        i += 1
    if not blocks:
        raise SystemExit(f"'{header}' not found in OUTCAR - was LHYPERFINE = .TRUE.?")
    return blocks


def read_species(lines):
    """Element symbol and atom count of each species, in POSCAR order.

    POTCAR lines look like 'POTCAR:  PAW_PBE N_s 07Sep2000'. The part after '_'
    is the PAW variant, so 'N_s' -> 'N'. VASP prints the POTCAR list more than
    once, so only the first len(counts) entries are kept.
    """
    symbols, counts = [], []
    for line in lines:
        if "POTCAR:" in line:
            symbols.append(line.split()[2].split("_")[0])
        elif "ions per type" in line and not counts:
            counts = [int(x) for x in line.split("=")[1].split()]
    return symbols[:len(counts)], counts


def read_lattice(lines):
    """Direct lattice vectors a, b, c (rows, in Angstrom) from the last
    'direct lattice vectors' block, i.e. the final cell if it was relaxed."""
    start = max(i for i, line in enumerate(lines) if "direct lattice vectors" in line)
    return np.array([[float(x) for x in lines[start + k].split()[:3]] for k in (1, 2, 3)])


def read_gyromag(lines):
    """NGYROMAG values (MHz/T) echoed from the INCAR, one per species."""
    for line in lines:
        if "NGYROMAG" in line:
            return [float(x) for x in line.split("=")[1].split()]
    return []


def match_isotopes(symbols, gyro, rel_tol=0.01):
    """Map each element to the isotope whose tabulated gyromagnetic ratio is
    within rel_tol (1 %) of the NGYROMAG value used in the calculation."""
    isotopes = {}
    for element, g in zip(symbols, gyro):
        matches = [mass for symbol, mass, gamma in GYRO_TABLE
                   if symbol == element and abs(gamma - g) <= rel_tol * abs(g)]
        if matches:
            isotopes[element] = str(matches[0])
            print(f"    {element}: NGYROMAG = {g} MHz/T -> {matches[0]}{element}")
        else:
            print(f"    {element}: NGYROMAG = {g} MHz/T -> no isotope match, using plain '{element}'")
    return isotopes


# --------------------------------------------------------------------------
# Plain-text outputs
# --------------------------------------------------------------------------
def write_md_values(total_blocks, atom, path="HFvalues.txt"):
    """Diagonalised total tensor of one atom at every ionic step, plus the average."""
    steps = [block[atom][:3] for block in total_blocks if atom in block]
    if not steps:
        raise SystemExit(f"atom {atom} not found in the hyperfine tables")
    avg = np.mean(steps, axis=0)
    with open(path, "w") as out:
        out.write(f"HF values (MHz) of atom # {atom}  (no core correction)\n")
        out.write(f"{'Axx':>10}{'Ayy':>10}{'Azz':>10}\n")
        for axx, ayy, azz in steps:
            out.write(f"{axx:10.3f}{ayy:10.3f}{azz:10.3f}\n")
        out.write(f"\nAverages:\n{avg[0]:10.3f}{avg[1]:10.3f}{avg[2]:10.3f}\n")


def write_large_values(total, large_ions, path="HFvalues.txt"):
    """Diagonalised total tensor (as printed by VASP) for the selected atoms."""
    with open(path, "w") as out:
        out.write("HF values (MHz) (no core correction)\n")
        out.write(f"{'Atom':<6}{'Axx':>10}{'Ayy':>10}{'Azz':>10}\n")
        for ion in large_ions:
            axx, ayy, azz = total[ion][:3]
            out.write(f"{ion:<6}{axx:10.3f}{ayy:10.3f}{azz:10.3f}\n")


def write_iso_files(fermi, large_ions):
    """HFisoAll.txt (every atom) and HFisoLarge.txt (atoms with |A_tot + A_1c| >= cut).

    Fermi-contact columns in OUTCAR: A_pw, A_1PS, A_1AE, A_1c, A_tot.
    A_tot does not include the core term A_1c, so A_tot + A_1c is the
    core-corrected isotropic coupling.
    """
    with open("HFisoAll.txt", "w") as out:
        out.write(FERMI_HEADER + "\n")
        out.write(f"{'ion':<6}" + "".join(f"{c:>10}" for c in
                  ("A_pw", "A_1PS", "A_1AE", "A_1c", "A_tot")) + "\n")
        for ion, values in fermi.items():
            out.write(f"{ion:<6}" + "".join(f"{v:10.3f}" for v in values) + "\n")

    with open("HFisoLarge.txt", "w") as out:
        out.write(f"{'Atom':<6}{'A1c':>10}{'Atotal':>10}{'A1c+Atotal':>12}\n")
        for ion in large_ions:
            a_1c, a_tot = fermi[ion][3], fermi[ion][4]
            out.write(f"{ion:<6}{a_1c:10.3f}{a_tot:10.3f}{a_1c + a_tot:12.3f}\n")


def write_matrix_txt(dipolar, fermi, large_ions, path="HFmatrix.txt"):
    """Dipolar tensor elements plus isotropic terms (with and without core correction)."""
    cols = ("Axx", "Ayy", "Azz", "Axy", "Axz", "Ayz", "a_iso", "a_iso+core")
    with open(path, "w") as out:
        out.write("HF large matrix values (MHz): dipolar tensor + isotropic terms\n")
        out.write(f"{'Atom':<6}" + "".join(f"{c:>11}" for c in cols) + "\n")
        for ion in large_ions:
            a_1c, a_tot = fermi[ion][3], fermi[ion][4]
            values = dipolar[ion][:6] + [a_tot, a_tot + a_1c]
            out.write(f"{ion:<6}" + "".join(f"{v:11.2f}" for v in values) + "\n")


# --------------------------------------------------------------------------
# Full tensor, eigen-decomposition, CSV and LaTeX
# --------------------------------------------------------------------------
def full_tensor(dipolar_row, a_iso_corr):
    """Symmetric 3x3 HF tensor = dipolar part + isotropic part on the diagonal."""
    axx, ayy, azz, axy, axz, ayz = dipolar_row[:6]
    return np.array([[axx, axy, axz],
                     [axy, ayy, ayz],
                     [axz, ayz, azz]]) + a_iso_corr * np.eye(3)


def principal_axes(tensor):
    """Eigenvalues (ascending) and the polar angles (theta, phi) in degrees of each
    eigenvector.

    An eigenvector's sign is arbitrary (v and -v are the same principal axis), so
    each one is flipped to point into the upper hemisphere (z >= 0, theta <= 90).
    If z is ~0 the vector lies in the xy-plane; then y >= 0 is enforced instead
    (and x >= 0 if it lies along x), so the angles are reproducible between runs.
    """
    eigvals, eigvecs = np.linalg.eigh(tensor)
    angles = []
    for v in eigvecs.T:
        x, y, z = v
        if z < -1e-8 or (abs(z) <= 1e-8 and (y < -1e-8 or (abs(y) <= 1e-8 and x < 0))):
            x, y, z = -v
        theta = np.degrees(np.arccos(np.clip(z, -1.0, 1.0)))
        phi = np.degrees(np.arctan2(y, x))
        angles.append((theta, phi))
    return eigvals, angles


def isotropic(values, core=True):
    """Isotropic coupling from a Fermi-contact row (A_pw, A_1PS, A_1AE, A_1c, A_tot):
    A_tot + A_1c with the core-polarisation term, A_tot without it."""
    return values[4] + (values[3] if core else 0.0)


def build_records(dipolar, fermi, large_ions, atom_elements, isotopes, core=True):
    """One record per large-coupling atom with everything the CSV and LaTeX need."""
    records = []
    for ion in large_ions:
        element = atom_elements[ion - 1]          # OUTCAR ions are numbered from 1
        a_1c, a_tot = fermi[ion][3], fermi[ion][4]
        tensor = full_tensor(dipolar[ion], isotropic(fermi[ion], core))
        eigvals, angles = principal_axes(tensor)
        records.append({
            "ion": ion,
            "nucleus": isotopes.get(element, "") + element,
            "tensor": tensor,
            "eigvals": eigvals,
            "angles": angles,
            "aiso": a_tot,
            "A1c": a_1c,
        })
    return records


def write_matrix_csv(records, path="HFmatrix.csv"):
    header = ["Atom", "Axx_corr", "Ayy_corr", "Azz_corr", "Axy", "Axz", "Ayz"]
    for k in (1, 2, 3):
        header += [f"Eigenvalue{k}", f"Theta{k}", f"Phi{k}"]
    header += ["aiso", "A1c"]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in records:
            t = r["tensor"]
            row = [r["nucleus"], t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[0, 2], t[1, 2]]
            for value, (theta, phi) in zip(r["eigvals"], r["angles"]):
                row += [value, theta, phi]
            row += [r["aiso"], r["A1c"]]
            writer.writerow([row[0]] + [round(v, 1) for v in row[1:]])


def latex_nucleus(nucleus):
    """'69Ga' -> '\\ensuremath{^{69}\\mathrm{Ga}}' (plain symbol if no mass number)."""
    mass = nucleus.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    element = nucleus[len(mass):]
    if not mass:
        return element
    return rf"\ensuremath{{^{{{mass}}}\mathrm{{{element}}}}}"


def fmt_vector(v):
    """(0, 0, 1)-style text for a unit vector, without '-0'."""
    return "(" + ", ".join(f"{x + 0.0:.3g}" for x in v) + ")"


def caption_context(records, args, symbols, counts, n_steps, lattice):
    """Facts about this run that every table caption repeats."""
    nuclei = list(dict.fromkeys(latex_nucleus(r["nucleus"]) for r in records))
    c_hat = lattice[2] / np.linalg.norm(lattice[2])
    return {
        "n": len(records),
        "nuclei": ", ".join(nuclei),
        "cut": f"{args.cut:g}",
        "core": args.core,
        "cell": "".join(f"{s}$_{{{n}}}$" for s, n in zip(symbols, counts)),
        "step": " (final ionic step)" if n_steps > 1 else "",
        # Say how the Cartesian frame relates to the crystal c axis.
        "frame": (r", with $z \parallel c$" if np.allclose(c_hat, [0, 0, 1], atol=1e-3)
                  else rf", with $c$ along {fmt_vector(c_hat)}"),
    }


def selection_text(ctx):
    """Caption sentence fragment: which nuclei are in the table."""
    which = "core-corrected " if ctx["core"] else ""
    return (rf"for the {ctx['n']} nuclei ({ctx['nuclei']}) with {which}"
            rf"$|A_\mathrm{{iso}}| \geq {ctx['cut']}$~MHz in the {ctx['cell']} "
            rf"supercell{ctx['step']}")


def iso_text(ctx):
    """Caption fragment: what isotropic term the tensor contains."""
    if ctx["core"]:
        return (r"the core-corrected Fermi-contact term "
                r"$A_\mathrm{tot} + A_\mathrm{1c}$")
    return (r"the Fermi-contact term $A_\mathrm{tot}$ without the core-polarization "
            r"term $A_\mathrm{1c}$")


def write_tex_document(path, tabular, caption, label, comment="", longtable=False):
    r"""Stand-alone LaTeX file containing one captioned table.

    Short tables go in a table float (copy \begin{table} ... \end{table} into a
    manuscript). Long tables are passed already built as a longtable, which carries
    its own caption and label and can break across pages.
    """
    with open(path, "w") as tex:
        tex.write("\\documentclass{article}\n"
                  "\\usepackage{booktabs}\n"
                  "\\usepackage{amsmath}\n"
                  + ("\\usepackage{longtable}\n" if longtable else "")
                  + "\\usepackage[margin=1in]{geometry}\n"
                  "\\begin{document}\n\n")
        tex.write(comment)
        if longtable:
            tex.write(tabular)
            tex.write("\n\\end{document}\n")
            return
        tex.write("\\begin{table}[htbp]\n\\centering\n")
        tex.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n")
        tex.write(tabular)
        tex.write("\\end{table}\n\n\\end{document}\n")


def field_couplings(tensor, n):
    """Hyperfine coupling for a magnetic field along the unit vector n.

    With the electron spin quantised along n, the hyperfine term S.A.I reduces to
    m_s (A.n).I, so a nucleus feels the coupling vector A.n. Split it into
      A_par  = n.A.n                       secular part, along the field (the quantity
                                           tabulated as "A||c" in the EPR/ENDOR literature;
                                           equal to the crystal-frame A_zz for n = c)
      A_perp = sqrt(|A.n|^2 - A_par^2)     pseudo-secular part, perpendicular to the field
      |A.n|  = sqrt(A_par^2 + A_perp^2)    full length of the coupling vector
    Nuclear frequencies: nu(m_s) = sqrt((m_s A_par - nu_L)^2 + (m_s A_perp)^2).
    First-order formulas (nu_L +/- A/2, valid for nu_L >> |A|) use A_par only; for
    |A| >> nu_L the splitting approaches |A.n|. Also returns the tilt between A.n and n
    (0-90 deg), tan(tilt) = A_perp/|A_par|.
    """
    vec = tensor @ n
    a_par = n @ vec
    a_tot = np.linalg.norm(vec)
    a_perp = np.sqrt(max(a_tot**2 - a_par**2, 0.0))
    tilt = np.degrees(np.arctan2(a_perp, abs(a_par)))
    return a_par, a_perp, a_tot, tilt


def write_axes_latex(records, axes, lattice, ctx, path="HFtable_axes.tex"):
    """One LaTeX table: nucleus, A_iso, then (A_par, A_perp, |A.n|) for each field direction.

    `axes` lists the lattice directions to include, e.g. ["c", "a"]; each gets a
    group of three columns headed B || c, B || a. n is the lattice vector from the
    OUTCAR, normalised.
    """
    directions = {axis: lattice[{"a": 0, "c": 2}[axis]] for axis in axes}
    directions = {axis: v / np.linalg.norm(v) for axis, v in directions.items()}
    print(f"Writing {path} (with caption): A_iso and coupling for "
          + ", ".join(f"B || {axis} = {fmt_vector(n)}" for axis, n in directions.items())
          + f", {len(records)} atoms ...")

    # Screen summary, one line per atom.
    header = f"    {'Atom':<6}{'nucleus':>8}{'A_iso':>8}"
    for axis in axes:
        header += f"  | B||{axis}: {'A_par':>7}{'A_perp':>7}{'|A.n|':>7}{'tilt':>6}"
    print(header)

    body = []
    for r in records:
        a_iso = np.trace(r["tensor"]) / 3
        screen = f"    {r['ion']:<6}{r['nucleus']:>8}{a_iso:8.1f}"
        cells = [latex_nucleus(r["nucleus"]), f"{a_iso:.1f}"]
        for axis, n in directions.items():
            a_par, a_perp, a_tot, tilt = field_couplings(r["tensor"], n)
            screen += f"  |        {a_par:7.1f}{a_perp:7.1f}{a_tot:7.1f}{tilt:6.1f}"
            cells += [f"{a_par:.1f}", f"{a_perp:.1f}", f"{a_tot:.1f}"]
        print(screen)
        body.append(" & ".join(cells) + r" \\")

    # Build the tabular by hand to get grouped "B || c" / "B || a" headers.
    ncols = 2 + 3 * len(axes)
    group_heads = " & ".join(rf"\multicolumn{{3}}{{c}}{{$\mathbf{{B}} \parallel {axis}$}}"
                             for axis in axes)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 3*k}-{5 + 3*k}}}" for k in range(len(axes)))
    sub_heads = " & ".join(r"$A_\parallel$ & $A_\perp$ & $|\mathbf{A}\cdot\mathbf{n}|$"
                           for _ in axes)
    tabular = (
        rf"\begin{{tabular}}{{l{'c' * (ncols - 1)}}}" "\n"
        r"\toprule" "\n"
        rf" & & {group_heads} \\" "\n"
        f"{rules}\n"
        rf"Nucleus & $A_\mathrm{{iso}}$ & {sub_heads} \\" "\n"
        r"\midrule" "\n"
        + "\n".join(body) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n")

    field_text = " and ".join(rf"${axis}$ [$\mathbf{{n}} = {fmt_vector(n)}$]"
                              for axis, n in directions.items())
    caption = (
        r"Isotropic hyperfine coupling $A_\mathrm{iso} = \mathrm{Tr}(\mathbf{A})/3$ and the "
        rf"coupling for a magnetic field along the {field_text} lattice directions "
        rf"(all in MHz), {selection_text(ctx)}. "
        r"$A_\parallel = \mathbf{n}\cdot\mathbf{A}\cdot\mathbf{n}$ is the secular part "
        r"of the coupling, along the field (the quantity usually tabulated as "
        r"$A_{\parallel c}$ for $\mathbf{n} \parallel c$); "
        r"$A_\perp = (|\mathbf{A}\cdot\mathbf{n}|^2 - A_\parallel^2)^{1/2}$ is the "
        r"pseudo-secular part, perpendicular to the field; and $|\mathbf{A}\cdot\mathbf{n}|$ "
        r"is the full coupling. With nuclear Larmor frequency $\nu_L$, the nuclear "
        r"frequencies are $[(m_S A_\parallel - \nu_L)^2 + (m_S A_\perp)^2]^{1/2}$: "
        r"first-order expressions ($\nu_L \gg |A|$) depend on $A_\parallel$ only, while for "
        r"$|A| \gg \nu_L$ the splitting approaches $|\mathbf{A}\cdot\mathbf{n}|$. "
        rf"The tensor $\mathbf{{A}}$ includes {iso_text(ctx)}.")
    comment = ("% A_par  = n.A.n  : secular part along the field (literature A||c)\n"
               "% A_perp = sqrt(|A.n|^2 - A_par^2) : pseudo-secular part\n"
               "% |A.n|  : full coupling; nu(m_s) = sqrt((m_s A_par - nu_L)^2 + (m_s A_perp)^2)\n"
               + "".join(f"% B || {axis}: n = ({n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f})\n"
                         for axis, n in directions.items()))
    write_tex_document(path, tabular, caption, "tab:hf_axes", comment)
    return path


def parse_labels(pairs, large_ions):
    """['N1=301', ...] -> [(301, 'N1'), ...]; no pairs -> every selected atom by number."""
    if not pairs:
        return [(ion, str(ion)) for ion in large_ions]
    labels = []
    for pair in pairs:
        name, sep, ion = pair.partition("=")
        if not sep or not ion.strip().isdigit():
            raise SystemExit(f"-labels: expected NAME=ION (e.g. N1=301), got {pair!r}")
        labels.append((int(ion), name.strip()))
    return labels


def major_axis_angle(tensor, a_iso, c_hat):
    """Angle (0-90 deg) from c of the principal axis whose value differs most from A_iso.

    That axis is the unique axis of a near-axial tensor (the p-lobe direction). For a
    prolate dipolar part it is the axis of the largest principal value."""
    eigvals, eigvecs = np.linalg.eigh(tensor)
    k = np.argmax(np.abs(eigvals - a_iso))
    return np.degrees(np.arccos(np.clip(abs(eigvecs[:, k] @ c_hat), 0.0, 1.0)))


def write_summary_latex(records, labels, lattice, ctx, path="HFtable_summary.tex"):
    """Table I format: one row per labelled atom.

    Atom, nucleus, A_iso (= A_tot + A_c with -core True), A_c, principal values A1-A3,
    theta = angle of the major axis from c, then A_par, A_perp, K = |A.n| for B || c and
    B || a. Labelled atoms below the cutoff (not in records) are skipped with a note.
    Values are printed with plain 1-decimal formatting (Python rounds exact ties to even)."""
    by_ion = {r["ion"]: r for r in records}
    c_hat = lattice[2] / np.linalg.norm(lattice[2])
    a_hat = lattice[0] / np.linalg.norm(lattice[0])

    def num(x):
        return f"{x + 0.0:.1f}".replace("-", "$-$")

    def nucleus(text):
        mass = text.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        return f"$^{{{mass}}}${text[len(mass):]}" if mass else text[len(mass):]

    print(f"Writing {path} (with caption): summary table for {len(labels)} labelled atom(s) ...")
    print(f"    {'Atom':<6}{'ion':>5}{'nucleus':>8}{'A_iso':>8}{'A_c':>7}{'A1':>8}{'A2':>8}"
          f"{'A3':>8}{'theta':>7} | B||c: A_par A_perp   K | B||a: A_par A_perp   K")
    body = []
    for ion, name in labels:
        r = by_ion.get(ion)
        if r is None:
            print(f"    {name:<6}{ion:>5}  skipped: not among the selected atoms (|A_iso| < cut?)")
            continue
        a_iso = np.trace(r["tensor"]) / 3
        w = r["eigvals"]
        theta = major_axis_angle(r["tensor"], a_iso, c_hat)
        fields = []
        for n in (c_hat, a_hat):
            a_par, a_perp, k, _ = field_couplings(r["tensor"], n)
            fields += [a_par, a_perp, k]
        print(f"    {name:<6}{ion:>5}{r['nucleus']:>8}{a_iso:8.1f}{r['A1c']:7.1f}"
              f"{w[0]:8.1f}{w[1]:8.1f}{w[2]:8.1f}{theta:7.0f} |"
              + "".join(f"{x:7.1f}" for x in fields[:3]) + " |"
              + "".join(f"{x:7.1f}" for x in fields[3:]))
        cells = [name, nucleus(r["nucleus"]), num(a_iso), num(r["A1c"]),
                 num(w[0]), num(w[1]), num(w[2]), f"{theta:.0f}"] + [num(x) for x in fields]
        body.append(" & ".join(cells) + r" \\")

    tabular = (
        r"\begin{tabular}{llrrrrrrrrrrrr}" "\n"
        r"\toprule" "\n"
        r" & & & & \multicolumn{3}{c}{Principal values} & & "
        r"\multicolumn{3}{c}{$\mathbf{B}\parallel c$} & "
        r"\multicolumn{3}{c}{$\mathbf{B}\parallel a$} \\" "\n"
        r"\cmidrule(lr){5-7} \cmidrule(lr){9-11} \cmidrule(lr){12-14}" "\n"
        r"Atom & Nucleus & $A_\mathrm{iso}$ & $A_c$ & $A_1$ & $A_2$ & $A_3$ & "
        r"$\theta$ ($^\circ$) &" "\n"
        r"$A_\parallel$ & $A_\perp$ & $K$ & $A_\parallel$ & $A_\perp$ & $K$ \\" "\n"
        r"\midrule" "\n"
        + "\n".join(body) + "\n"
        r"\bottomrule" "\n"
        r"\end{tabular}" "\n")
    caption = (
        rf"Hyperfine parameters (MHz) {selection_text(ctx)}. "
        rf"$A_\mathrm{{iso}} = \mathrm{{Tr}}(\mathbf{{A}})/3$, where $\mathbf{{A}}$ includes "
        rf"{iso_text(ctx)}; $A_c$ is the core term. $A_1$--$A_3$ are the principal values and "
        r"$\theta$ is the angle of the major axis (the principal axis whose value differs most "
        r"from $A_\mathrm{iso}$) from $c$. For a field along $\mathbf{n}$, "
        r"$A_\parallel = \mathbf{n}\cdot\mathbf{A}\cdot\mathbf{n}$, "
        r"$K = |\mathbf{A}\cdot\mathbf{n}|$ and $A_\perp = (K^2 - A_\parallel^2)^{1/2}$.")
    comment = (f"% B || c: n = {fmt_vector(c_hat)};  B || a: n = {fmt_vector(a_hat)}\n"
               "% Rows only (paste between \\midrule and \\bottomrule):\n"
               + "".join(f"%   {row}\n" for row in body) + "\n")
    write_tex_document(path, "\\small\n\\setlength{\\tabcolsep}{3.8pt}\n" + tabular,
                       caption, "tab:hf_summary", comment)
    return path


def write_latex(records, ctx, path="HFtable.tex"):
    """Three rows per nucleus: principal values A1-A3 with their axis angles."""
    rows = []
    for r in records:
        label = latex_nucleus(r["nucleus"])
        for k, (value, (theta, phi)) in enumerate(zip(r["eigvals"], r["angles"]), start=1):
            rows.append([label if k == 1 else "", rf"$A_{{{k}}}$",
                         f"{value:.1f}", f"{theta:.1f}", f"{phi:.1f}"])

    table = pd.DataFrame(rows, columns=["Nucleus", "Parameter", "A (MHz)",
                                        r"$\theta(^\circ)$", r"$\phi(^\circ)$"])
    caption = (
        r"Principal values $A_1 \leq A_2 \leq A_3$ (MHz) of the hyperfine tensor "
        r"$\mathbf{A}$ and polar angles $\theta$, $\phi$ of the corresponding principal "
        rf"axes in the Cartesian frame of the calculation{ctx['frame']}, "
        rf"{selection_text(ctx)}. $\mathbf{{A}}$ is the sum of the dipolar tensor and "
        rf"{iso_text(ctx)}; each principal "
        r"axis is taken with $z \geq 0$ ($\theta \leq 90^\circ$).")
    # 3 rows per nucleus can outgrow a page at a low cutoff, so use a longtable.
    latex = table.to_latex(index=False, escape=False, column_format="lcccc",
                           longtable=True, caption=caption, label="tab:hf_principal")
    write_tex_document(path, latex, caption, "tab:hf_principal", longtable=True)


# --------------------------------------------------------------------------
def main():
    args = parse_args()
    print("To learn more about features, use HFparser.py -h")

    print(f"Reading {args.o} ...")
    with open(args.o) as f:            # read once instead of once per section
        lines = f.readlines()
    print(f"    {len(lines)} lines read")

    # Each list has one table per ionic step; [-1] is the final structure.
    print("Extracting hyperfine tables (Fermi contact, dipolar, diagonalised total) ...")
    fermi_blocks = read_blocks(lines, FERMI_HEADER)
    dipolar_blocks = read_blocks(lines, DIPOLAR_HEADER)
    total_blocks = read_blocks(lines, TOTAL_HEADER)
    fermi, dipolar, total = fermi_blocks[-1], dipolar_blocks[-1], total_blocks[-1]
    print(f"    {len(total_blocks)} ionic step(s) found, {len(fermi)} atoms each; "
          "using the last step except for -md")

    print("Identifying species and isotopes ...")
    symbols, counts = read_species(lines)
    atom_elements = [s for s, n in zip(symbols, counts) for _ in range(n)]
    print("    " + ", ".join(f"{s} x {n}" for s, n in zip(symbols, counts)))
    isotopes = match_isotopes(symbols, read_gyromag(lines))

    # The one atom selection used by every output except HFisoAll.txt (all atoms)
    # and -md mode (one chosen atom): isotropic coupling (with or without A_1c, -core)
    # |A_tot + A_1c| >= cut (Fermi-contact columns 4 and 3).
    large_ions = [ion for ion, values in fermi.items()
                  if abs(isotropic(values, args.core)) >= args.cut]
    rule = "|A_tot + A_1c|" if args.core else "|A_tot| (no core term A_1c)"
    print(f"Selecting atoms with {rule} >= {args.cut} MHz: "
          f"{len(large_ions)} found "
          f"({', '.join(map(str, large_ions))})")

    outputs = ["HFvalues.txt", "HFmatrix.csv", "HFtable.tex"]
    if args.md:
        print(f"Writing HFvalues.txt: atom {args.md} at every ionic step, plus the average ...")
        write_md_values(total_blocks, args.md)
    else:
        print("Writing HFvalues.txt: diagonalised total tensor for the selected atoms ...")
        write_large_values(total, large_ions)
    if args.iso:
        print("Writing HFisoAll.txt and HFisoLarge.txt: Fermi-contact (isotropic) terms ...")
        write_iso_files(fermi, large_ions)
        outputs += ["HFisoAll.txt", "HFisoLarge.txt"]
    if args.matrix:
        print("Writing HFmatrix.txt: dipolar tensor + isotropic terms ...")
        write_matrix_txt(dipolar, fermi, large_ions)
        outputs.append("HFmatrix.txt")

    print(f"Building tensors ({'with' if args.core else 'without'} the A_1c core term) "
          "and diagonalising (eigenvectors set to z >= 0) ...")
    records = build_records(dipolar, fermi, large_ions, atom_elements, isotopes, args.core)

    print("Writing HFmatrix.csv: full tensor, eigenvalues and principal-axis angles ...")
    write_matrix_csv(records)
    lattice = read_lattice(lines)
    ctx = caption_context(records, args, symbols, counts, len(total_blocks), lattice)
    print("Writing HFtable.tex: LaTeX table with caption ...")
    write_latex(records, ctx)
    if args.axis is not None:
        # '-axis' alone -> both directions; B || c columns always come first.
        axes = [a for a in ("c", "a") if a in (args.axis or ["c", "a"])]
        outputs.append(write_axes_latex(records, axes, lattice, ctx))
    if args.labels is not None:
        labels = parse_labels(args.labels, large_ions)
        outputs.append(write_summary_latex(records, labels, lattice, ctx))
    print("Done. Output files:", ", ".join(outputs))


if __name__ == "__main__":
    main()
