"""
Dataset module: loads crystal structures (real CIF or synthetic),
converts to PyG Data objects, and provides DataLoaders.

Three-level data loading strategy:
  1. Baseline real CIFs + CSV properties
  2. Baseline filtered CIFs (supplementary)
  3. Synthetic 2D crystal fallback
"""

import os
import glob
import random
import warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from torch.utils.data import random_split
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

try:
    from pymatgen.core import Structure, Lattice, Element
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False
    warnings.warn("pymatgen not available; only synthetic data will work")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.geo_utils import (
    ELEMENT_LIST, ELECTRONEGATIVITIES, COVALENT_RADII, COMMON_2D_ELEMENTS,
    element_to_index, normalize_path, resolve_data_path,
    estimate_formation_energy, compute_d_band_center,
)


class CrystalGraphBuilder:
    """Converts a pymatgen Structure into a PyG Data object."""

    def __init__(self, cutoff_radius: float = 5.0, max_atoms: int = 20,
                 num_rbf: int = 64, rbf_cutoff: float = 5.0,
                 num_atom_types: int = 95):
        self.cutoff_radius = cutoff_radius
        self.max_atoms = max_atoms
        self.num_rbf = num_rbf
        self.rbf_cutoff = rbf_cutoff
        self.num_atom_types = num_atom_types
        # RBF centers
        self.rbf_mu = torch.linspace(0, rbf_cutoff, num_rbf)
        self.rbf_gamma = 1.0 / (0.5 * (rbf_cutoff / num_rbf)) ** 2

    def _rbf_expand(self, distances: torch.Tensor) -> torch.Tensor:
        """Gaussian RBF expansion: [E] -> [E, num_rbf]."""
        d = distances.unsqueeze(-1)
        return torch.exp(-self.rbf_gamma * (d - self.rbf_mu) ** 2)

    def _atom_features(self, symbol: str) -> torch.Tensor:
        """One-hot atomic number + extra features -> [num_atom_types]."""
        idx = element_to_index(symbol)
        one_hot = torch.zeros(self.num_atom_types)
        if idx < self.num_atom_types:
            one_hot[idx] = 1.0
        return one_hot

    def build_graph(self, structure: Structure, properties: dict) -> Optional[Data]:
        """Convert Structure + properties to PyG Data."""
        n_atoms = len(structure)
        if n_atoms < 1 or n_atoms > self.max_atoms:
            return None

        # Node features
        node_features = []
        atomic_numbers = []
        for site in structure:
            sym = site.specie.symbol
            feat = self._atom_features(sym)
            node_features.append(feat)
            atomic_numbers.append(element_to_index(sym))

        x = torch.stack(node_features)  # [N, num_atom_types]

        # Edge construction via periodic neighbors
        try:
            all_neighbors = structure.get_all_neighbors(self.cutoff_radius)
        except Exception:
            return None

        src, dst, dists = [], [], []
        for i, neighbors in enumerate(all_neighbors):
            for neighbor in neighbors:
                j = neighbor.index
                d = neighbor.nn_distance
                if d < 0.1:
                    continue
                src.append(i)
                dst.append(j)
                dists.append(d)

        if len(src) == 0:
            # If no edges found, create self-loops
            for i in range(n_atoms):
                src.append(i)
                dst.append(i)
                dists.append(0.1)

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_distances = torch.tensor(dists, dtype=torch.float32)
        edge_attr = self._rbf_expand(edge_distances)

        # Fractional coordinates
        frac_coords = torch.tensor(structure.frac_coords, dtype=torch.float32)

        # Lattice parameters [a, b, c, alpha, beta, gamma]
        lp = structure.lattice
        lattice_params = torch.tensor(
            [lp.a, lp.b, lp.c, lp.alpha, lp.beta, lp.gamma],
            dtype=torch.float32
        )

        # Lattice matrix [3, 3]
        lattice_matrix = torch.tensor(structure.lattice.matrix, dtype=torch.float32)

        # Properties
        delta_g_h = properties.get('delta_g_h', 0.0)
        stability = properties.get('stability', 0.5)
        synthesizability = properties.get('synthesizability', 0.5)

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            frac_coords=frac_coords,
            lattice_params=lattice_params,
            lattice_matrix=lattice_matrix,
            num_atoms=torch.tensor([n_atoms], dtype=torch.long),
            atomic_numbers=torch.tensor(atomic_numbers, dtype=torch.long),
            delta_g_h=torch.tensor([delta_g_h], dtype=torch.float32),
            stability=torch.tensor([stability], dtype=torch.float32),
            synthesizability=torch.tensor([synthesizability], dtype=torch.float32),
        )
        return data


class SyntheticDataGenerator:
    """Generates physically reasonable synthetic 2D crystal structures."""

    # Common 2D material element groups
    METALS = ['Mo', 'W', 'Ti', 'V', 'Nb', 'Ta', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Zr', 'Hf']
    CHALCOGENS = ['S', 'Se', 'Te']
    LIGHT = ['C', 'N', 'B', 'O', 'P', 'Si']

    def __init__(self, num_samples: int = 500, max_atoms: int = 20, seed: int = 42):
        self.num_samples = num_samples
        self.max_atoms = max_atoms
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)

    def generate(self) -> List[Tuple]:
        """Generate list of (Structure, properties_dict)."""
        results = []
        templates = [
            self._tmdc_template,
            self._graphene_like_template,
            self._bn_like_template,
            self._mxene_template,
        ]

        for i in range(self.num_samples):
            template_fn = self.rng.choice(templates)
            try:
                struct, props = template_fn(i)
                if struct is not None and len(struct) >= 2:
                    results.append((struct, props))
            except Exception:
                continue

        return results

    def _tmdc_template(self, idx: int) -> Tuple:
        """TMD-type MX2 structure (e.g. MoS2)."""
        metal = self.rng.choice(self.METALS)
        chalcogen = self.rng.choice(self.CHALCOGENS)

        a = 2.8 + self.np_rng.uniform(0, 0.8)
        c = 18.0 + self.np_rng.uniform(0, 5.0)

        lattice = Lattice.from_parameters(a, a, c, 90, 90, 120)
        species = [metal, chalcogen, chalcogen]
        coords = [
            [1/3, 2/3, 0.50],
            [2/3, 1/3, 0.50 - 1.6/c],
            [2/3, 1/3, 0.50 + 1.6/c],
        ]

        struct = Structure(lattice, species, coords)
        d_band = compute_d_band_center(struct)
        delta_g_h = 0.5 * d_band + 0.3 + self.np_rng.normal(0, 0.15)
        ef = -0.5 - abs(d_band) * 0.3 + self.np_rng.normal(0, 0.2)

        props = {
            'delta_g_h': float(np.clip(delta_g_h, -1.0, 1.0)),
            'stability': float(1.0 / (1.0 + np.exp(ef * 3))),
            'synthesizability': float(0.7 + self.np_rng.uniform(0, 0.3)),
            'formation_energy': float(ef),
        }
        return struct, props

    def _graphene_like_template(self, idx: int) -> Tuple:
        """Graphene-like honeycomb structure."""
        elem = self.rng.choice(['C', 'Si', 'Ge', 'Sn'])
        a = {'C': 2.46, 'Si': 3.87, 'Ge': 4.06, 'Sn': 4.67}[elem]
        a += self.np_rng.uniform(-0.1, 0.1)
        c = 20.0

        lattice = Lattice.from_parameters(a, a, c, 90, 90, 120)
        species = [elem, elem]
        coords = [[1/3, 2/3, 0.5], [2/3, 1/3, 0.5]]

        struct = Structure(lattice, species, coords)

        delta_g_h = self.np_rng.uniform(-0.8, 0.8)
        ef = -0.1 * (1 if elem == 'C' else 0.5) + self.np_rng.normal(0, 0.1)

        props = {
            'delta_g_h': float(delta_g_h),
            'stability': float(0.5 + self.np_rng.uniform(0, 0.4)),
            'synthesizability': float(0.6 + self.np_rng.uniform(0, 0.4)),
            'formation_energy': float(ef),
        }
        return struct, props

    def _bn_like_template(self, idx: int) -> Tuple:
        """BN-like binary honeycomb."""
        pairs = [('B', 'N'), ('Ga', 'N'), ('Al', 'N'), ('Ga', 'As'), ('Ga', 'Se')]
        e1, e2 = self.rng.choice(pairs)
        a = 2.5 + self.np_rng.uniform(0, 1.5)
        c = 20.0

        lattice = Lattice.from_parameters(a, a, c, 90, 90, 120)
        species = [e1, e2]
        coords = [[1/3, 2/3, 0.5], [2/3, 1/3, 0.5]]

        struct = Structure(lattice, species, coords)

        en_diff = abs(ELECTRONEGATIVITIES.get(e1, 2.0) - ELECTRONEGATIVITIES.get(e2, 2.0))
        delta_g_h = 0.2 * en_diff + self.np_rng.normal(0, 0.2)
        ef = -0.3 * en_diff + self.np_rng.normal(0, 0.1)

        props = {
            'delta_g_h': float(np.clip(delta_g_h, -1.0, 1.0)),
            'stability': float(1.0 / (1.0 + np.exp(ef * 3))),
            'synthesizability': float(0.5 + self.np_rng.uniform(0, 0.4)),
            'formation_energy': float(ef),
        }
        return struct, props

    def _mxene_template(self, idx: int) -> Tuple:
        """MXene-type M2X structure."""
        metal = self.rng.choice(['Ti', 'V', 'Nb', 'Ta', 'Cr', 'Mo', 'W'])
        x_elem = self.rng.choice(['C', 'N'])

        a = 3.0 + self.np_rng.uniform(0, 0.5)
        c = 20.0

        lattice = Lattice.from_parameters(a, a, c, 90, 90, 120)
        dz = 1.0 / c
        species = [metal, metal, x_elem]
        coords = [
            [1/3, 2/3, 0.5 - dz],
            [2/3, 1/3, 0.5 + dz],
            [0.0, 0.0, 0.5],
        ]

        struct = Structure(lattice, species, coords)
        d_band = compute_d_band_center(struct)
        delta_g_h = 0.4 * d_band + 0.1 + self.np_rng.normal(0, 0.15)
        ef = -1.0 - 0.2 * abs(d_band) + self.np_rng.normal(0, 0.2)

        props = {
            'delta_g_h': float(np.clip(delta_g_h, -1.0, 1.0)),
            'stability': float(1.0 / (1.0 + np.exp(ef * 3))),
            'synthesizability': float(0.6 + self.np_rng.uniform(0, 0.3)),
            'formation_energy': float(ef),
        }
        return struct, props


class MaterialDataset(Dataset):
    """PyTorch Geometric Dataset for crystal structures.

    Three-level loading:
      1. Baseline real CIFs + CSV labels
      2. Baseline filtered CIFs (supplementary)
      3. Synthetic data fallback
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        data_cfg = config['data']

        builder = CrystalGraphBuilder(
            cutoff_radius=data_cfg.get('cutoff_radius', 5.0),
            max_atoms=data_cfg.get('max_atoms', 20),
            num_rbf=config['model'].get('num_rbf', 64),
            rbf_cutoff=config['model'].get('rbf_cutoff', 5.0),
            num_atom_types=data_cfg.get('num_atom_types', 95),
        )

        self.data_list: List[Data] = []
        structures_loaded = 0

        # --- Level 1: Load baseline real CIFs ---
        bp = data_cfg.get('baseline_paths', {})
        base_dir = os.path.dirname(os.path.abspath(
            config.get('_config_path', 'config.yaml')
        ))

        cif_dir = self._find_path(bp.get('baseline_cif_dir', ''), base_dir)
        csv_path = self._find_path(bp.get('baseline_analysis_csv', ''), base_dir)

        properties_map = {}
        if csv_path and os.path.isfile(csv_path):
            try:
                df = pd.read_csv(csv_path)
                for _, row in df.iterrows():
                    mid = str(row.get('material_id', ''))
                    fe = float(row.get('formation_energy', 0))
                    he = float(row.get('hull_energy', 0))
                    ss = float(row.get('synthesis_score', 0.5))
                    sd = float(row.get('2d_score', 0.5))
                    # Estimate delta_g_h from formation energy
                    dg = fe * 0.3 + np.random.normal(0, 0.1)
                    stability = 1.0 / (1.0 + np.exp(he * 5))
                    properties_map[mid] = {
                        'delta_g_h': float(np.clip(dg, -1.0, 1.0)),
                        'stability': float(stability * sd),
                        'synthesizability': float(ss),
                        'formation_energy': float(fe),
                    }
            except Exception as e:
                print(f"  Warning: Could not load CSV {csv_path}: {e}")

        if cif_dir and os.path.isdir(cif_dir):
            cif_files = sorted(glob.glob(os.path.join(cif_dir, '*.cif')))
            print(f"  Level 1: Found {len(cif_files)} CIF files in {cif_dir}")
            for cif_path in cif_files:
                try:
                    struct = Structure.from_file(cif_path)
                    fname = os.path.splitext(os.path.basename(cif_path))[0]
                    props = properties_map.get(fname, {
                        'delta_g_h': float(np.random.uniform(-0.5, 0.5)),
                        'stability': 0.5,
                        'synthesizability': 0.5,
                        'formation_energy': 0.0,
                    })
                    graph = builder.build_graph(struct, props)
                    if graph is not None:
                        self.data_list.append(graph)
                        structures_loaded += 1
                except Exception:
                    continue

        # --- Level 2: Baseline filtered CIFs ---
        filtered_dir = self._find_path(bp.get('baseline_filtered_cifs', ''), base_dir)
        if filtered_dir and os.path.isdir(filtered_dir):
            cif_files = sorted(glob.glob(os.path.join(filtered_dir, '*.cif')))
            print(f"  Level 2: Found {len(cif_files)} supplementary CIF files")
            for cif_path in cif_files:
                try:
                    struct = Structure.from_file(cif_path)
                    ef = estimate_formation_energy(struct)
                    props = {
                        'delta_g_h': float(np.random.uniform(-0.5, 0.5)),
                        'stability': float(1.0 / (1.0 + np.exp(ef * 3))),
                        'synthesizability': 0.5,
                        'formation_energy': float(ef),
                    }
                    graph = builder.build_graph(struct, props)
                    if graph is not None:
                        self.data_list.append(graph)
                        structures_loaded += 1
                except Exception:
                    continue

        # --- Level 3: Synthetic fallback ---
        if data_cfg.get('synthetic_fallback', True):
            n_synthetic = data_cfg.get('num_synthetic_samples', 500)
            if structures_loaded < n_synthetic:
                n_to_gen = n_synthetic - structures_loaded
                print(f"  Level 3: Generating {n_to_gen} synthetic 2D crystals")
                gen = SyntheticDataGenerator(
                    num_samples=n_to_gen,
                    max_atoms=data_cfg.get('max_atoms', 20),
                )
                synthetic_data = gen.generate()
                for struct, props in synthetic_data:
                    graph = builder.build_graph(struct, props)
                    if graph is not None:
                        self.data_list.append(graph)

        print(f"  Total dataset size: {len(self.data_list)} structures")

    def _find_path(self, path_str: str, base_dir: str) -> Optional[str]:
        """Resolve path with cross-platform separator handling."""
        if not path_str:
            return None
        return resolve_data_path(path_str, base_dir)

    def len(self) -> int:
        return len(self.data_list)

    def get(self, idx: int) -> Data:
        return self.data_list[idx]


def get_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader]:
    """Create train/val DataLoaders."""
    dataset = MaterialDataset(config)
    n = len(dataset)
    if n == 0:
        raise RuntimeError("No data loaded! Check data paths or enable synthetic_fallback.")

    split = config['data'].get('train_val_split', 0.9)
    n_train = int(n * split)
    n_val = n - n_train
    if n_val == 0:
        n_val = 1
        n_train = n - 1

    train_set, val_set = random_split(dataset, [n_train, n_val])

    batch_size = config['training'].get('batch_size', 32)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False)

    return train_loader, val_loader
