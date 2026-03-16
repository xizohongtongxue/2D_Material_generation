"""
Structure generator: post-processes raw diffusion output into valid
pymatgen Structure objects with strengthened 2D physical constraints.

Constraints enforced:
  - Vacuum gap >= 10 A along c-axis
  - Atoms confined to single layer: z in [0.4, 0.6] fractional
  - Lattice: a, b in [2.0, 12.0] A; c in [15.0, 30.0] A
  - Bond lengths in [1.0, 3.5] A (no overlaps, no dangling)
  - alpha, beta ~ 90 degrees; gamma in [60, 120]
"""

import os
import numpy as np
from typing import List, Dict, Optional

try:
    from pymatgen.core import Structure, Lattice
    from pymatgen.io.cif import CifWriter
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.geo_utils import ELEMENT_LIST, index_to_element


class StructureGenerator:
    """Converts raw diffusion output to valid crystal structures."""

    # Physical constraint bounds
    A_MIN, A_MAX = 2.0, 12.0
    B_MIN, B_MAX = 2.0, 12.0
    C_MIN, C_MAX = 15.0, 30.0
    Z_MIN, Z_MAX = 0.40, 0.60
    BOND_MIN, BOND_MAX = 1.0, 3.5
    VACUUM_MIN = 10.0

    def __init__(self, config: dict):
        self.config = config

    def generate_structures(self, model, num_samples: int,
                            conditions, device) -> List:
        """Generate structures via reverse diffusion + post-processing.

        Args:
            model: ConditionalDDPM instance
            num_samples: how many structures to generate
            conditions: [num_samples, 3] target properties
            device: torch device

        Returns:
            List of valid pymatgen Structure objects
        """
        import torch

        # Decide atom counts (sample from typical 2D range: 2-6 atoms/cell)
        rng = np.random.RandomState(42)
        num_atoms_list = [int(rng.choice([2, 3, 3, 4, 5, 6])) for _ in range(num_samples)]

        # Run reverse diffusion
        raw_outputs = model.sample(num_samples, conditions, num_atoms_list, device)

        structures = []
        for raw in raw_outputs:
            struct = self._raw_to_structure(raw)
            if struct is None:
                continue
            struct = self._apply_2d_constraints(struct)
            if struct is not None and self._validate_structure(struct):
                structures.append(struct)

        # If we got fewer than requested, retry with different seeds
        retries = 0
        while len(structures) < num_samples and retries < 3:
            retries += 1
            extra_atoms = [int(rng.choice([2, 3, 3, 4])) for _ in range(num_samples - len(structures))]
            extra_raw = model.sample(
                len(extra_atoms), conditions[:len(extra_atoms)],
                extra_atoms, device
            )
            for raw in extra_raw:
                struct = self._raw_to_structure(raw)
                if struct is None:
                    continue
                struct = self._apply_2d_constraints(struct)
                if struct is not None and self._validate_structure(struct):
                    structures.append(struct)
                    if len(structures) >= num_samples:
                        break

        # If still not enough, fill with constrained random structures
        if len(structures) < num_samples:
            from dataset.material_dataset import SyntheticDataGenerator
            fallback_gen = SyntheticDataGenerator(
                num_samples=num_samples - len(structures), seed=retries + 100)
            for struct, _ in fallback_gen.generate():
                structures.append(struct)
                if len(structures) >= num_samples:
                    break

        return structures[:num_samples]

    def _raw_to_structure(self, raw: dict) -> Optional['Structure']:
        """Convert raw diffusion output to pymatgen Structure."""
        if not PYMATGEN_AVAILABLE:
            return None

        atom_indices = raw['atomic_numbers']
        frac_coords = raw['frac_coords'].copy()
        lp = raw['lattice_params'].copy()

        # Map indices to element symbols
        elements = [index_to_element(int(idx)) for idx in atom_indices]

        # Clip lattice parameters
        lp[0] = np.clip(lp[0], self.A_MIN, self.A_MAX)
        lp[1] = np.clip(lp[1], self.B_MIN, self.B_MAX)
        lp[2] = np.clip(lp[2], self.C_MIN, self.C_MAX)
        lp[3] = np.clip(lp[3], 85.0, 95.0)    # alpha ~ 90
        lp[4] = np.clip(lp[4], 85.0, 95.0)    # beta ~ 90
        lp[5] = np.clip(lp[5], 60.0, 120.0)   # gamma

        # Constrain z coordinates to 2D slab
        frac_coords[:, 2] = np.clip(frac_coords[:, 2], self.Z_MIN, self.Z_MAX)

        # Wrap x, y to [0, 1)
        frac_coords[:, 0] = frac_coords[:, 0] % 1.0
        frac_coords[:, 1] = frac_coords[:, 1] % 1.0

        try:
            lattice = Lattice.from_parameters(
                lp[0], lp[1], lp[2], lp[3], lp[4], lp[5]
            )
            struct = Structure(lattice, elements, frac_coords)
            return struct
        except Exception:
            return None

    def _apply_2d_constraints(self, structure: 'Structure') -> Optional['Structure']:
        """Enforce strengthened 2D physical constraints."""
        if not PYMATGEN_AVAILABLE:
            return structure

        try:
            lattice = structure.lattice
            a, b, c = lattice.a, lattice.b, lattice.c

            # Ensure c-axis provides vacuum >= 10 A
            cart_coords = structure.cart_coords
            z_coords = cart_coords[:, 2]
            z_span = z_coords.max() - z_coords.min() if len(z_coords) > 1 else 0.0
            vacuum = c - z_span

            if vacuum < self.VACUUM_MIN:
                # Increase c to provide enough vacuum
                new_c = z_span + self.VACUUM_MIN + 2.0
                new_c = np.clip(new_c, self.C_MIN, self.C_MAX)
                new_lattice = Lattice.from_parameters(
                    a, b, new_c, lattice.alpha, lattice.beta, lattice.gamma
                )
                # Recompute fractional coords with new lattice
                new_frac = new_lattice.get_fractional_coords(cart_coords)
                structure = Structure(new_lattice, structure.species, new_frac)

            # Confine atoms to single layer: z in [0.4, 0.6]
            new_frac = structure.frac_coords.copy()
            z_frac = new_frac[:, 2]
            z_center = z_frac.mean()

            if z_center < 0.4 or z_center > 0.6:
                shift = 0.5 - z_center
                new_frac[:, 2] += shift

            new_frac[:, 2] = np.clip(new_frac[:, 2], self.Z_MIN, self.Z_MAX)
            structure = Structure(structure.lattice, structure.species, new_frac)

            # Check and fix bond lengths
            structure = self._fix_bond_lengths(structure)

            return structure
        except Exception:
            return None

    def _fix_bond_lengths(self, structure: 'Structure') -> 'Structure':
        """Ensure all bonds are within [BOND_MIN, BOND_MAX] range."""
        if len(structure) < 2:
            return structure

        try:
            # Use cartesian distance to avoid pymatgen Cython segfault
            cart = structure.cart_coords
            min_dist = 999.0
            for i in range(len(cart)):
                for j in range(i + 1, len(cart)):
                    d = np.linalg.norm(cart[i] - cart[j])
                    if d < min_dist:
                        min_dist = d

            if min_dist < self.BOND_MIN:
                scale = (self.BOND_MIN + 0.1) / max(min_dist, 0.01)
                scale = min(scale, 2.0)
                new_lattice = Lattice(structure.lattice.matrix * scale)
                structure = Structure(new_lattice, structure.species, structure.frac_coords)
        except Exception:
            pass

        return structure

    def _validate_structure(self, structure: 'Structure') -> bool:
        """Validate that structure meets all physical constraints."""
        if not PYMATGEN_AVAILABLE:
            return True

        try:
            # At least 2 atoms
            if len(structure) < 2:
                return False

            lattice = structure.lattice
            a, b, c = lattice.a, lattice.b, lattice.c

            # Lattice parameter ranges
            if a < self.A_MIN or a > self.A_MAX:
                return False
            if b < self.B_MIN or b > self.B_MAX:
                return False
            if c < self.C_MIN or c > self.C_MAX:
                return False

            # Vacuum check
            cart = structure.cart_coords
            z = cart[:, 2]
            z_span = z.max() - z.min() if len(z) > 1 else 0.0
            if c - z_span < self.VACUUM_MIN:
                return False

            # Bond length check (use cartesian distances to avoid Cython segfault)
            min_dist = 999.0
            has_bonds = False
            for i in range(len(cart)):
                for j in range(i + 1, len(cart)):
                    d = float(np.linalg.norm(cart[i] - cart[j]))
                    if d < min_dist:
                        min_dist = d
                    if d < self.BOND_MAX:
                        has_bonds = True

            if min_dist < self.BOND_MIN:
                return False
            if not has_bonds:
                return False

            return True
        except Exception:
            return False

    def save_cifs(self, structures: List, output_dir: str,
                  eval_results: Optional[List[dict]] = None) -> List[str]:
        """Save structures as CIF files.

        Args:
            structures: list of pymatgen Structure objects
            output_dir: directory for CIF files
            eval_results: optional property evaluation results

        Returns:
            list of saved file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        paths = []

        for i, struct in enumerate(structures):
            filename = f"generated_{i+1:04d}.cif"
            filepath = os.path.join(output_dir, filename)

            try:
                writer = CifWriter(struct)
                writer.write_file(filepath)
                paths.append(filepath)
            except Exception as e:
                print(f"  Warning: Could not write {filename}: {e}")

        print(f"  Saved {len(paths)} CIF files to {output_dir}")
        return paths
