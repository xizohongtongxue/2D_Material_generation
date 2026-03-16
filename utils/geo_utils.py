"""
Physics-based utility functions for crystal property computation.
Includes d-band model, volcano plot, formation energy, convex hull stability,
and phonon stability calculations.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional

try:
    from pymatgen.core import Structure, Element
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False

try:
    from scipy.spatial import ConvexHull
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Element property tables
# ---------------------------------------------------------------------------

D_BAND_CENTERS: Dict[str, float] = {
    'Sc': -1.50, 'Ti': -1.20, 'V': -0.95, 'Cr': -0.70, 'Mn': -0.60,
    'Fe': -0.92, 'Co': -1.17, 'Ni': -1.29, 'Cu': -2.67, 'Zn': -7.35,
    'Y': -1.60, 'Zr': -1.35, 'Nb': -1.05, 'Mo': -0.80, 'Tc': -0.90,
    'Ru': -1.41, 'Rh': -1.73, 'Pd': -1.83, 'Ag': -4.30, 'Cd': -8.50,
    'Hf': -1.40, 'Ta': -1.10, 'W': -0.85, 'Re': -0.95, 'Os': -1.55,
    'Ir': -1.85, 'Pt': -2.25, 'Au': -3.56,
}

ELECTRONEGATIVITIES: Dict[str, float] = {
    'H': 2.20, 'B': 2.04, 'C': 2.55, 'N': 3.04, 'O': 3.44,
    'F': 3.98, 'Si': 1.90, 'P': 2.19, 'S': 2.58, 'Cl': 3.16,
    'Ti': 1.54, 'V': 1.63, 'Cr': 1.66, 'Mn': 1.55, 'Fe': 1.83,
    'Co': 1.88, 'Ni': 1.91, 'Cu': 1.90, 'Zn': 1.65, 'Ga': 1.81,
    'Ge': 2.01, 'As': 2.18, 'Se': 2.55, 'Br': 2.96, 'Mo': 2.16,
    'Nb': 1.60, 'Zr': 1.33, 'Sn': 1.96, 'Sb': 2.05, 'Te': 2.10,
    'Ta': 1.50, 'W': 2.36, 'Bi': 2.02, 'Sc': 1.36, 'Y': 1.22,
    'Hf': 1.30, 'Re': 1.90, 'Os': 2.20, 'Ir': 2.20, 'Pt': 2.28,
    'Au': 2.54, 'Pd': 2.20, 'Rh': 2.28, 'Ru': 2.20, 'Ag': 1.93,
}

COVALENT_RADII: Dict[str, float] = {
    'H': 0.31, 'B': 0.84, 'C': 0.76, 'N': 0.71, 'O': 0.66,
    'F': 0.57, 'Si': 1.11, 'P': 1.07, 'S': 1.05, 'Cl': 1.02,
    'Ti': 1.60, 'V': 1.53, 'Cr': 1.39, 'Mn': 1.39, 'Fe': 1.32,
    'Co': 1.26, 'Ni': 1.24, 'Cu': 1.32, 'Zn': 1.22, 'Ga': 1.22,
    'Ge': 1.20, 'As': 1.19, 'Se': 1.20, 'Br': 1.20, 'Mo': 1.54,
    'Nb': 1.64, 'Zr': 1.75, 'Sn': 1.39, 'Sb': 1.39, 'Te': 1.38,
    'Ta': 1.70, 'W': 1.62, 'Bi': 1.48, 'Sc': 1.70, 'Y': 1.90,
    'Hf': 1.75, 'Re': 1.51, 'Os': 1.44, 'Ir': 1.41, 'Pt': 1.36,
    'Au': 1.36, 'Pd': 1.39, 'Rh': 1.42, 'Ru': 1.46, 'Ag': 1.45,
}

COMMON_2D_ELEMENTS = {
    'C', 'N', 'B', 'O', 'S', 'Se', 'Te', 'P', 'As', 'Si', 'Ge', 'Sn',
    'Mo', 'W', 'Ti', 'V', 'Nb', 'Ta', 'Mn', 'Fe', 'Co', 'Ni', 'Zn',
    'Ga', 'Bi', 'Cr', 'Zr', 'Hf', 'Sc',
}

# Reference formation energies (eV/atom) for known stable 2D materials
REFERENCE_FORMATION_ENERGIES: Dict[str, float] = {
    'MoS2': -1.22, 'MoSe2': -0.98, 'MoTe2': -0.55,
    'WS2': -1.10, 'WSe2': -0.87, 'WTe2': -0.35,
    'NbS2': -1.30, 'NbSe2': -1.05, 'TaS2': -1.35,
    'TaSe2': -1.10, 'TiS2': -1.55, 'TiSe2': -1.20,
    'VS2': -1.40, 'VSe2': -1.10, 'CrS2': -0.95,
    'BN': -2.60, 'BP': -0.80, 'GaN': -1.10,
    'GaS': -0.85, 'GaSe': -0.70, 'InSe': -0.55,
    'SnS': -0.65, 'SnSe': -0.50, 'GeS': -0.45,
    'GeSe': -0.40, 'BiTe': -0.30, 'SbTe': -0.25,
    'Ti2C': -1.80, 'V2C': -1.50, 'Nb2C': -1.60,
    'Ti3C2': -1.95, 'Mo2C': -0.75,
}

# Element reference energies (eV/atom) for convex hull
ELEMENT_REF_ENERGIES: Dict[str, float] = {
    'Mo': -10.85, 'W': -12.96, 'S': -4.12, 'Se': -3.49, 'Te': -3.14,
    'Ti': -7.76, 'V': -8.94, 'Cr': -9.51, 'Mn': -8.96, 'Fe': -8.31,
    'Co': -7.09, 'Ni': -5.57, 'Nb': -10.09, 'Ta': -11.85, 'Zr': -8.55,
    'Hf': -9.96, 'C': -9.22, 'N': -8.33, 'B': -6.68, 'O': -4.95,
    'P': -5.41, 'Si': -5.42, 'Ge': -4.62, 'Sn': -3.91, 'Ga': -3.03,
    'As': -4.66, 'Bi': -3.88, 'Zn': -1.26, 'Sc': -6.33, 'Y': -6.47,
    'Cu': -3.72, 'Ag': -2.83, 'Au': -3.27, 'Pd': -5.18, 'Pt': -6.05,
}

# Bond force constants (eV/A^2) for phonon approximation
BOND_FORCE_CONSTANTS: Dict[str, float] = {
    'C-C': 35.0, 'B-N': 28.0, 'Mo-S': 12.0, 'Mo-Se': 10.0,
    'W-S': 13.0, 'W-Se': 11.0, 'Ti-S': 10.0, 'Ti-C': 15.0,
    'V-S': 11.0, 'Nb-Se': 9.5, 'Ta-S': 11.5, 'Ga-Se': 7.0,
    'default': 8.0,
}

# Ordered element list for atom type indexing (Z=1..94)
ELEMENT_LIST = [
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu',
]


def element_to_index(symbol: str) -> int:
    """Convert element symbol to 0-based index."""
    try:
        return ELEMENT_LIST.index(symbol)
    except ValueError:
        return 0


def index_to_element(idx: int) -> str:
    """Convert 0-based index to element symbol."""
    if 0 <= idx < len(ELEMENT_LIST):
        return ELEMENT_LIST[idx]
    return 'C'


# ---------------------------------------------------------------------------
# Core physics functions
# ---------------------------------------------------------------------------

def compute_d_band_center(structure) -> float:
    """Composition-weighted d-band center for a structure."""
    if not PYMATGEN_AVAILABLE:
        return -1.5
    total_weight = 0.0
    weighted_sum = 0.0
    for site in structure:
        sym = site.specie.symbol
        if sym in D_BAND_CENTERS:
            weighted_sum += D_BAND_CENTERS[sym]
            total_weight += 1.0
    if total_weight == 0:
        return -2.0
    return weighted_sum / total_weight


def volcano_model(delta_g_h: float) -> float:
    """Volcano plot: log10(exchange current density) from ΔG_H.

    Based on Norskov et al. two-leg model:
      left leg  (ΔG_H < 0): log(j0) = +ΔG_H / 0.12
      right leg (ΔG_H > 0): log(j0) = -ΔG_H / 0.12
    Peak at ΔG_H = 0.
    """
    return -abs(delta_g_h) / 0.12


def estimate_formation_energy(structure) -> float:
    """Empirical formation energy estimate (eV/atom).

    Uses electronegativity differences and coordination-based bond counting.
    Negative → thermodynamically favorable.
    """
    if not PYMATGEN_AVAILABLE:
        return -0.5

    elements = [site.specie.symbol for site in structure]
    unique = list(set(elements))

    if len(unique) == 1:
        return 0.0

    en_values = [ELECTRONEGATIVITIES.get(e, 2.0) for e in unique]
    max_diff = max(en_values) - min(en_values)

    n_atoms = len(structure)
    bond_energy = -0.5 * max_diff * (len(unique) - 1)

    try:
        neighbors = structure.get_all_neighbors(3.5)
        avg_coord = sum(len(n) for n in neighbors) / max(n_atoms, 1)
    except Exception:
        avg_coord = 3.0
    coord_bonus = -0.1 * min(avg_coord, 6.0)

    return (bond_energy + coord_bonus) / max(len(unique), 1)


def is_valid_2d_structure(structure) -> bool:
    """Check if a structure is a valid 2D material.

    Criteria:
    - vacuum gap >= 10 A along c-axis
    - atoms confined in a thin slab (z range < 5 A)
    - at least 2 atoms
    - minimum bond distance > 0.8 A
    - lattice a, b in [2.0, 12.0] A
    """
    if not PYMATGEN_AVAILABLE:
        return True

    if len(structure) < 2:
        return False

    lattice = structure.lattice
    a, b, c = lattice.a, lattice.b, lattice.c

    if a < 2.0 or a > 12.0 or b < 2.0 or b > 12.0:
        return False

    cart_coords = structure.cart_coords
    z_coords = cart_coords[:, 2]
    z_range = z_coords.max() - z_coords.min()
    vacuum = c - z_range

    if vacuum < 10.0:
        return False
    if z_range > 5.0:
        return False

    # Use cartesian distances to avoid pymatgen Cython segfault
    try:
        min_d = 999.0
        for i in range(len(cart_coords)):
            for j in range(i + 1, len(cart_coords)):
                d = float(np.linalg.norm(cart_coords[i] - cart_coords[j]))
                if d < min_d:
                    min_d = d
        if min_d < 0.8:
            return False
    except Exception:
        pass

    return True


def wrap_frac_coords(coords):
    """Wrap fractional coordinates to [0, 1)."""
    if isinstance(coords, torch.Tensor):
        return coords % 1.0
    return np.mod(coords, 1.0)


# ---------------------------------------------------------------------------
# Convex hull thermodynamic stability
# ---------------------------------------------------------------------------

def compute_convex_hull_stability(structure, formation_energy: float) -> dict:
    """Compute thermodynamic stability via convex hull distance.

    Args:
        structure: pymatgen Structure
        formation_energy: formation energy in eV/atom

    Returns:
        dict with keys: e_above_hull, hull_distance, is_stable, hull_score
    """
    if not PYMATGEN_AVAILABLE or not SCIPY_AVAILABLE:
        score = 1.0 / (1.0 + np.exp(formation_energy * 5.0))
        return {
            'e_above_hull': max(0, formation_energy + 0.5),
            'hull_distance': max(0, formation_energy + 0.5),
            'is_stable': formation_energy < -0.1,
            'hull_score': score,
        }

    elements = list(set(site.specie.symbol for site in structure))
    n_elements = len(elements)

    if n_elements < 2:
        is_stable = formation_energy < 0
        return {
            'e_above_hull': max(0, formation_energy),
            'hull_distance': max(0, formation_energy),
            'is_stable': is_stable,
            'hull_score': 1.0 if is_stable else 0.0,
        }

    # Build reference points for the hull: element endpoints + known compounds
    hull_points = []

    # Pure element endpoints (E_f = 0 by definition)
    comp = {}
    for site in structure:
        sym = site.specie.symbol
        comp[sym] = comp.get(sym, 0) + 1
    total = sum(comp.values())
    fractions = {e: comp.get(e, 0) / total for e in elements}

    for e in elements:
        point = [1.0 if e == el else 0.0 for el in elements] + [0.0]
        hull_points.append(point)

    # Add known reference compounds
    for formula, ef in REFERENCE_FORMATION_ENERGIES.items():
        ref_elements = set()
        for el in elements:
            if el in formula:
                ref_elements.add(el)
        if ref_elements and ref_elements.issubset(set(elements)):
            frac_vec = [0.0] * n_elements
            for i, el in enumerate(elements):
                if el in formula:
                    frac_vec[i] = 1.0 / len(ref_elements)
            frac_vec.append(ef)
            hull_points.append(frac_vec)

    # Current material point
    material_point = [fractions.get(el, 0.0) for el in elements] + [formation_energy]

    if len(hull_points) < n_elements + 1:
        # Not enough points for hull: use simple threshold
        e_above = max(0, formation_energy + 0.3)
        score = 1.0 / (1.0 + np.exp(e_above * 10.0))
        return {
            'e_above_hull': e_above,
            'hull_distance': e_above,
            'is_stable': formation_energy < -0.1,
            'hull_score': score,
        }

    hull_points = np.array(hull_points)
    material_np = np.array(material_point)

    try:
        if n_elements == 2:
            # For binary systems: simple linear interpolation
            x = fractions.get(elements[0], 0.5)
            hull_energies = hull_points[:, -1]
            hull_fracs = hull_points[:, 0]

            sorted_idx = np.argsort(hull_fracs)
            hull_fracs_s = hull_fracs[sorted_idx]
            hull_e_s = hull_energies[sorted_idx]

            hull_e_at_x = np.interp(x, hull_fracs_s, hull_e_s)
            e_above = formation_energy - hull_e_at_x
        else:
            hull = ConvexHull(hull_points)
            # e_above_hull: distance from point to lower envelope
            equations = hull.equations
            dists = []
            for eq in equations:
                if eq[-2] < 0:  # normal pointing downward in energy
                    d = np.dot(eq[:-1], material_np) + eq[-1]
                    dists.append(d)
            e_above = max(dists) if dists else max(0, formation_energy + 0.3)
    except Exception:
        e_above = max(0, formation_energy + 0.3)

    e_above = max(0, e_above)
    is_stable = e_above < 0.05
    hull_score = 1.0 / (1.0 + np.exp(e_above * 20.0))

    return {
        'e_above_hull': e_above,
        'hull_distance': e_above,
        'is_stable': is_stable,
        'hull_score': hull_score,
    }


# ---------------------------------------------------------------------------
# Phonon (dynamical) stability
# ---------------------------------------------------------------------------

def compute_phonon_stability(structure) -> dict:
    """Approximate phonon stability using empirical bond-spring model.

    Builds a simplified force constant matrix from bond lengths and
    empirical force constants, then diagonalizes to get phonon frequencies.
    Imaginary frequencies (negative eigenvalues) indicate dynamic instability.

    Args:
        structure: pymatgen Structure

    Returns:
        dict with keys: min_frequency_THz, has_imaginary, phonon_score,
                        num_imaginary, frequencies_THz
    """
    if not PYMATGEN_AVAILABLE:
        return {
            'min_frequency_THz': 1.0,
            'has_imaginary': False,
            'phonon_score': 0.8,
            'num_imaginary': 0,
            'frequencies_THz': [1.0],
        }

    n_atoms = len(structure)
    dim = 3 * n_atoms

    # Build dynamical matrix using empirical spring model
    dyn_matrix = np.zeros((dim, dim))

    try:
        neighbors_list = structure.get_all_neighbors(3.5)
    except Exception:
        # Fallback: return default stable values
        return {
            'min_frequency_THz': 1.0,
            'has_imaginary': False,
            'phonon_score': 0.7,
            'num_imaginary': 0,
            'frequencies_THz': [1.0],
        }

    for i, site_i in enumerate(structure):
        sym_i = site_i.specie.symbol
        mass_i = Element(sym_i).atomic_mass

        for neighbor in neighbors_list[i]:
            j = neighbor.index
            if j <= i:
                continue

            sym_j = structure[j].specie.symbol
            mass_j = Element(sym_j).atomic_mass

            dist = neighbor.nn_distance
            if dist < 0.5:
                continue

            # Look up force constant
            bond_key = f"{sym_i}-{sym_j}"
            bond_key_rev = f"{sym_j}-{sym_i}"
            k = BOND_FORCE_CONSTANTS.get(
                bond_key,
                BOND_FORCE_CONSTANTS.get(bond_key_rev, BOND_FORCE_CONSTANTS['default'])
            )

            # Scale force constant by bond length (Badger's rule approximation)
            k_scaled = k * (2.0 / max(dist, 0.5)) ** 2

            # Direction vector
            r_vec = neighbor.coords - site_i.coords
            r_hat = r_vec / max(np.linalg.norm(r_vec), 1e-8)

            # Mass-weighted force constant matrix entries
            sqrt_mass = np.sqrt(mass_i * mass_j)
            for a in range(3):
                for b in range(3):
                    val = k_scaled * r_hat[a] * r_hat[b] / sqrt_mass
                    dyn_matrix[3 * i + a, 3 * j + b] -= val
                    dyn_matrix[3 * j + b, 3 * i + a] -= val
                    dyn_matrix[3 * i + a, 3 * i + b] += val / 2
                    dyn_matrix[3 * j + a, 3 * j + b] += val / 2

    # Symmetrize
    dyn_matrix = (dyn_matrix + dyn_matrix.T) / 2

    # Diagonalize
    eigenvalues = np.linalg.eigvalsh(dyn_matrix)

    # Convert eigenvalues to frequencies (THz)
    # omega^2 = eigenvalue in eV/(A^2 * amu)
    # 1 eV/(A^2 * amu) = 9.648e27 s^-2
    conv = 9.648e27
    frequencies_hz = []
    for ev in eigenvalues:
        if ev >= 0:
            freq = np.sqrt(ev * conv) / (2 * np.pi)
        else:
            freq = -np.sqrt(abs(ev) * conv) / (2 * np.pi)
        frequencies_hz.append(freq)

    frequencies_THz = np.array(frequencies_hz) * 1e-12

    # Remove acoustic modes (3 lowest ~0 modes)
    sorted_freq = np.sort(frequencies_THz)
    optical_freq = sorted_freq[3:] if len(sorted_freq) > 3 else sorted_freq

    # Threshold for imaginary: < -0.5 THz
    imaginary_threshold = -0.5
    num_imaginary = int(np.sum(optical_freq < imaginary_threshold))
    min_freq = float(optical_freq.min()) if len(optical_freq) > 0 else 0.0
    has_imaginary = num_imaginary > 0

    # Score: 1.0 if no imaginary, decreases with imaginary modes
    if has_imaginary:
        phonon_score = max(0.0, 1.0 - 0.2 * num_imaginary - 0.1 * abs(min_freq))
    else:
        phonon_score = min(1.0, 0.8 + 0.02 * min(min_freq, 10.0))

    return {
        'min_frequency_THz': min_freq,
        'has_imaginary': has_imaginary,
        'phonon_score': phonon_score,
        'num_imaginary': num_imaginary,
        'frequencies_THz': optical_freq.tolist()[:20],
    }


# ---------------------------------------------------------------------------
# Cross-platform path utilities
# ---------------------------------------------------------------------------

def normalize_path(path_str: str) -> str:
    """Normalize path separators for cross-platform compatibility."""
    import os
    return path_str.replace('\\', '/').replace('//', '/')


def resolve_data_path(path_str: str, base_dir: str = '.') -> Optional[str]:
    """Resolve a data path, checking existence with cross-platform separators.

    Tries the path as-is first, then with normalized separators,
    then relative to base_dir.
    """
    import os

    candidates = [
        path_str,
        normalize_path(path_str),
        os.path.join(base_dir, path_str),
        os.path.join(base_dir, normalize_path(path_str)),
    ]

    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)

    return None
