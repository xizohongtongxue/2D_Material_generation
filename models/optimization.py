"""
Multi-objective property evaluation and optimization.

Evaluators:
  - HER catalytic activity (volcano model + d-band center)
  - Thermodynamic stability (convex hull distance)
  - Dynamic stability (phonon approximation)
  - Experimental synthesizability (heuristic scoring)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional

try:
    from pymatgen.core import Structure, Element
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.geo_utils import (
    compute_d_band_center, volcano_model, estimate_formation_energy,
    compute_convex_hull_stability, compute_phonon_stability,
    COMMON_2D_ELEMENTS, ELECTRONEGATIVITIES, COVALENT_RADII,
)


class HERPerformanceEvaluator:
    """Evaluates HER catalytic activity using volcano-plot model.

    Based on Sabatier principle: optimal catalyst has ΔG_H ~ 0 eV.
    Uses d-band center as the primary descriptor.
    """

    # Linear scaling coefficients: ΔG_H = a * ε_d + b
    # From Norskov et al. J. Phys. Chem. B 2004
    A_COEFF = 0.35
    B_COEFF = 0.20

    def predict_delta_g_h(self, structure) -> float:
        """Predict ΔG_H using d-band center model.

        For multi-element systems: composition-weighted d-band center.
        """
        d_band = compute_d_band_center(structure)
        delta_g_h = self.A_COEFF * d_band + self.B_COEFF

        # Add corrections for specific element classes
        if PYMATGEN_AVAILABLE:
            elements = set(site.specie.symbol for site in structure)
            # TMDs tend to have ΔG_H closer to 0
            tmds = {'Mo', 'W', 'V', 'Nb', 'Ta', 'Ti', 'Cr'} & elements
            chalcogens = {'S', 'Se', 'Te'} & elements
            if tmds and chalcogens:
                delta_g_h *= 0.8  # TMDs are better HER catalysts

        return float(delta_g_h)

    def compute_exchange_current(self, delta_g_h: float) -> float:
        """Volcano model: log10(j0) = -|ΔG_H|/0.12"""
        return volcano_model(delta_g_h)

    def her_score(self, delta_g_h: float) -> float:
        """Normalized HER score: 1.0 at ΔG_H=0, decays as |ΔG_H| increases.

        score = exp(-|ΔG_H| / σ), σ = 0.1 eV
        """
        return float(np.exp(-abs(delta_g_h) / 0.1))


class StabilityEvaluator:
    """Evaluates thermodynamic + dynamic stability.

    Combines:
      - Convex hull distance (thermodynamic): 60% weight
      - Phonon stability (dynamic): 40% weight
    """

    def evaluate(self, structure) -> dict:
        """Full stability evaluation.

        Returns:
            dict with formation_energy, hull results, phonon results,
            and combined stability_score
        """
        # Formation energy estimate
        ef = estimate_formation_energy(structure)

        # Convex hull stability
        hull_result = compute_convex_hull_stability(structure, ef)

        # Phonon stability
        phonon_result = compute_phonon_stability(structure)

        # Combined score
        hull_score = hull_result['hull_score']
        phonon_score = phonon_result['phonon_score']
        stability_score = 0.6 * hull_score + 0.4 * phonon_score

        return {
            'formation_energy': ef,
            'e_above_hull': hull_result['e_above_hull'],
            'hull_score': hull_score,
            'is_thermodynamically_stable': hull_result['is_stable'],
            'min_phonon_freq_THz': phonon_result['min_frequency_THz'],
            'has_imaginary_phonon': phonon_result['has_imaginary'],
            'phonon_score': phonon_score,
            'num_imaginary_modes': phonon_result['num_imaginary'],
            'stability_score': stability_score,
        }


class SynthesizabilityEvaluator:
    """Evaluates experimental synthesizability via heuristic scoring."""

    def predict_synthesizability(self, structure) -> float:
        """Heuristic synthesizability score in [0, 1].

        Factors:
          1. Element count: ≤3 preferred
          2. Known 2D material elements get bonus
          3. Lattice parameter reasonableness
          4. Electronegativity balance
        """
        if not PYMATGEN_AVAILABLE:
            return 0.5

        elements = list(set(site.specie.symbol for site in structure))
        n_elem = len(elements)

        # Factor 1: Element count (0-1)
        if n_elem <= 2:
            elem_score = 1.0
        elif n_elem == 3:
            elem_score = 0.8
        else:
            elem_score = max(0.2, 1.0 - 0.2 * (n_elem - 2))

        # Factor 2: Known 2D elements (0-1)
        known_ratio = sum(1 for e in elements if e in COMMON_2D_ELEMENTS) / n_elem
        known_score = known_ratio

        # Factor 3: Lattice reasonableness (0-1)
        lattice = structure.lattice
        a, b, c = lattice.a, lattice.b, lattice.c
        lattice_score = 1.0
        if a < 2.5 or a > 8.0:
            lattice_score -= 0.3
        if b < 2.5 or b > 8.0:
            lattice_score -= 0.3
        if c < 12.0 or c > 30.0:
            lattice_score -= 0.2
        lattice_score = max(0.0, lattice_score)

        # Factor 4: Electronegativity balance (0-1)
        en_values = [ELECTRONEGATIVITIES.get(e, 2.0) for e in elements]
        en_range = max(en_values) - min(en_values) if len(en_values) > 1 else 0
        en_score = min(1.0, en_range / 2.0) if en_range > 0.3 else 0.5

        # Weighted combination
        score = 0.35 * elem_score + 0.25 * known_score + 0.20 * lattice_score + 0.20 * en_score
        return float(np.clip(score, 0.0, 1.0))


class MultiObjectiveOptimizer:
    """Combines all evaluators for multi-objective scoring."""

    def __init__(self, config: dict = None):
        self.her_eval = HERPerformanceEvaluator()
        self.stab_eval = StabilityEvaluator()
        self.synth_eval = SynthesizabilityEvaluator()

        # Weights for composite score
        self.w_her = 0.4
        self.w_stab = 0.35
        self.w_synth = 0.25

    def evaluate_structure(self, structure) -> dict:
        """Full multi-objective evaluation of a single structure.

        Returns:
            dict with all property scores
        """
        # HER evaluation
        delta_g_h = self.her_eval.predict_delta_g_h(structure)
        her_score = self.her_eval.her_score(delta_g_h)
        exchange_current = self.her_eval.compute_exchange_current(delta_g_h)

        # Stability evaluation
        stab_result = self.stab_eval.evaluate(structure)

        # Synthesizability
        synth_score = self.synth_eval.predict_synthesizability(structure)

        # Composite score
        composite = (self.w_her * her_score +
                     self.w_stab * stab_result['stability_score'] +
                     self.w_synth * synth_score)

        # Formula
        formula = ''
        if PYMATGEN_AVAILABLE:
            try:
                formula = structure.composition.reduced_formula
            except Exception:
                formula = 'Unknown'

        return {
            'formula': formula,
            'delta_g_h': delta_g_h,
            'her_score': her_score,
            'exchange_current_log': exchange_current,
            'formation_energy': stab_result['formation_energy'],
            'e_above_hull': stab_result['e_above_hull'],
            'hull_score': stab_result['hull_score'],
            'is_thermodynamically_stable': stab_result['is_thermodynamically_stable'],
            'min_phonon_freq_THz': stab_result['min_phonon_freq_THz'],
            'has_imaginary_phonon': stab_result['has_imaginary_phonon'],
            'phonon_score': stab_result['phonon_score'],
            'stability_score': stab_result['stability_score'],
            'synthesizability': synth_score,
            'composite_score': composite,
        }

    def rank_structures(self, structures: list) -> List[Tuple[int, dict]]:
        """Evaluate all structures and rank by composite score."""
        results = []
        for i, struct in enumerate(structures):
            result = self.evaluate_structure(struct)
            results.append((i, result))

        results.sort(key=lambda x: x[1]['composite_score'], reverse=True)
        return results
