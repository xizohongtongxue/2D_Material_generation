"""
Visualization utilities: 4 required plots for the project.
All plots saved as PNG to results/ directory.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Optional

try:
    from pymatgen.core import Structure
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False


def plot_loss_curve(loss_history: dict, save_path: str):
    """Plot training loss curves (total + components).

    Args:
        loss_history: dict with keys 'epoch', 'L_total', 'L_diffusion',
                      'L_coord', 'L_type', 'L_lattice', 'L_her',
                      'L_stability', 'L_synthesis'
        save_path: path to save the PNG
    """
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = loss_history.get('epoch', list(range(len(loss_history.get('L_total', [])))))

    # Panel 1: Total loss
    ax1 = axes[0]
    if 'L_total' in loss_history:
        ax1.plot(epochs, loss_history['L_total'], 'b-', linewidth=2, label='Total Loss')
    if 'L_diffusion' in loss_history:
        ax1.plot(epochs, loss_history['L_diffusion'], 'r--', linewidth=1.5, label='Diffusion Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss Curve', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    # Panel 2: Component losses
    ax2 = axes[1]
    component_keys = [
        ('L_coord', 'Coordinate', '#e74c3c'),
        ('L_type', 'Atom Type', '#3498db'),
        ('L_lattice', 'Lattice', '#2ecc71'),
        ('L_her', 'HER', '#9b59b6'),
        ('L_stability', 'Stability', '#f39c12'),
        ('L_synthesis', 'Synthesis', '#1abc9c'),
    ]
    for key, label, color in component_keys:
        if key in loss_history and loss_history[key]:
            ax2.plot(epochs, loss_history[key], color=color, linewidth=1.5, label=label)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Component Losses', fontsize=14)
    ax2.legend(fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_her_performance(delta_g_h_values: List[float], save_path: str):
    """Plot HER performance: histogram + volcano plot.

    Args:
        delta_g_h_values: list of ΔG_H values for generated materials (eV)
        save_path: path to save the PNG
    """
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Histogram of ΔG_H
    ax1 = axes[0]
    values = np.array(delta_g_h_values)
    colors = ['#2ecc71' if abs(v) < 0.1 else '#f39c12' if abs(v) < 0.3 else '#e74c3c'
              for v in values]
    ax1.bar(range(len(values)), values, color=colors, edgecolor='black', linewidth=0.5)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1.5, label='Optimal (ΔG_H=0)')
    ax1.axhspan(-0.1, 0.1, alpha=0.15, color='green', label='Excellent (|ΔG_H|<0.1)')
    ax1.set_xlabel('Material Index', fontsize=12)
    ax1.set_ylabel('ΔG_H (eV)', fontsize=12)
    ax1.set_title('Generated Materials ΔG_H Distribution', fontsize=14)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Volcano plot
    ax2 = axes[1]
    x_range = np.linspace(-1.0, 1.0, 200)
    y_volcano = -np.abs(x_range) / 0.12
    ax2.plot(x_range, y_volcano, 'k-', linewidth=2, label='Volcano curve')

    for i, v in enumerate(values):
        y = -abs(v) / 0.12
        c = '#2ecc71' if abs(v) < 0.1 else '#f39c12' if abs(v) < 0.3 else '#e74c3c'
        ax2.scatter(v, y, c=c, s=100, edgecolors='black', linewidth=0.8, zorder=5)

    ax2.axvline(x=0, color='gray', linestyle=':', alpha=0.5)
    ax2.set_xlabel('ΔG_H (eV)', fontsize=12)
    ax2.set_ylabel('log₁₀(j₀)', fontsize=12)
    ax2.set_title('HER Volcano Plot', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_stability_synthesis(eval_results: List[dict], save_path: str):
    """Plot stability + synthesizability evaluation.

    Args:
        eval_results: list of dicts with keys 'stability_score', 'synthesizability',
                      'her_score', 'hull_score', 'phonon_score'
        save_path: path to save the PNG
    """
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    n = len(eval_results)
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Stability scores breakdown
    ax1 = axes[0]
    hull_scores = [r.get('hull_score', r.get('stability_score', 0.5)) for r in eval_results]
    phonon_scores = [r.get('phonon_score', 0.5) for r in eval_results]
    width = 0.35
    ax1.bar(x - width/2, hull_scores, width, label='Convex Hull', color='#3498db', edgecolor='black', linewidth=0.5)
    ax1.bar(x + width/2, phonon_scores, width, label='Phonon', color='#e74c3c', edgecolor='black', linewidth=0.5)
    ax1.axhline(y=0.7, color='green', linestyle='--', alpha=0.7, label='Stability threshold')
    ax1.set_xlabel('Material Index', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Thermodynamic & Dynamic Stability', fontsize=14)
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, 1.1)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Synthesizability
    ax2 = axes[1]
    synth_scores = [r.get('synthesizability', 0.5) for r in eval_results]
    colors = ['#2ecc71' if s > 0.7 else '#f39c12' if s > 0.4 else '#e74c3c' for s in synth_scores]
    ax2.bar(x, synth_scores, color=colors, edgecolor='black', linewidth=0.5)
    ax2.axhline(y=0.7, color='green', linestyle='--', alpha=0.7, label='High synth. threshold')
    ax2.set_xlabel('Material Index', fontsize=12)
    ax2.set_ylabel('Synthesizability Score', fontsize=12)
    ax2.set_title('Experimental Synthesizability', fontsize=14)
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 1.1)
    ax2.grid(True, alpha=0.3)

    # Panel 3: Scatter - Stability vs Synthesizability colored by HER
    ax3 = axes[2]
    stab_scores = [r.get('stability_score', 0.5) for r in eval_results]
    her_scores = [r.get('her_score', 0.5) for r in eval_results]
    sc = ax3.scatter(stab_scores, synth_scores, c=her_scores,
                     cmap='RdYlGn', s=150, edgecolors='black', linewidth=0.8,
                     vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax3, label='HER Score')
    ax3.set_xlabel('Stability Score', fontsize=12)
    ax3.set_ylabel('Synthesizability Score', fontsize=12)
    ax3.set_title('Multi-Objective Performance', fontsize=14)
    ax3.axhline(y=0.7, color='gray', linestyle=':', alpha=0.5)
    ax3.axvline(x=0.7, color='gray', linestyle=':', alpha=0.5)
    ax3.set_xlim(0, 1.1)
    ax3.set_ylim(0, 1.1)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_generated_structures(structures, save_path: str):
    """Plot 2x5 grid of generated crystal structures (top view).

    Args:
        structures: list of pymatgen Structure objects
        save_path: path to save the PNG
    """
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    n = min(len(structures), 10)
    rows = 2
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(20, 8))

    element_colors = {
        'Mo': '#4e79a7', 'W': '#59a14f', 'S': '#edc948', 'Se': '#e15759',
        'Te': '#b07aa1', 'Ti': '#76b7b2', 'V': '#ff9da7', 'Nb': '#9c755f',
        'Ta': '#bab0ac', 'C': '#333333', 'N': '#86bcb6', 'B': '#f28e2b',
        'O': '#e15759', 'P': '#af7aa1', 'Si': '#aec7e8', 'Ge': '#ffbb78',
        'Ga': '#98df8a', 'Fe': '#d62728', 'Co': '#1f77b4', 'Ni': '#2ca02c',
        'Cr': '#9467bd', 'Mn': '#8c564b', 'Zn': '#7f7f7f', 'As': '#bcbd22',
        'Sn': '#17becf', 'Bi': '#aaffc3', 'Zr': '#808000', 'Hf': '#ffd8b1',
        'Sc': '#e6beff',
    }

    for idx in range(rows * cols):
        r, c = idx // cols, idx % cols
        ax = axes[r, c]

        if idx < n:
            struct = structures[idx]

            if PYMATGEN_AVAILABLE and isinstance(struct, Structure):
                # Get atom positions (top view: x, y)
                cart = struct.cart_coords
                elements = [site.specie.symbol for site in struct]
                formula = struct.composition.reduced_formula

                for i, (pos, elem) in enumerate(zip(cart, elements)):
                    color = element_colors.get(elem, '#888888')
                    ax.scatter(pos[0], pos[1], c=color, s=200,
                              edgecolors='black', linewidth=0.8, zorder=5)
                    ax.annotate(elem, (pos[0], pos[1]),
                               ha='center', va='center', fontsize=7,
                               fontweight='bold', color='white', zorder=6)

                # Draw bonds
                for i in range(len(cart)):
                    for j in range(i + 1, len(cart)):
                        d = np.linalg.norm(cart[i] - cart[j])
                        if 0.8 < d < 3.5:
                            ax.plot([cart[i][0], cart[j][0]],
                                    [cart[i][1], cart[j][1]],
                                    'k-', linewidth=0.8, alpha=0.4, zorder=1)

                # Draw unit cell
                a_vec = struct.lattice.matrix[0][:2]
                b_vec = struct.lattice.matrix[1][:2]
                corners = np.array([
                    [0, 0], a_vec, a_vec + b_vec, b_vec, [0, 0]
                ])
                ax.plot(corners[:, 0], corners[:, 1], 'b--', linewidth=1, alpha=0.5)

                ax.set_title(formula, fontsize=11, fontweight='bold')
            else:
                ax.text(0.5, 0.5, f'Material {idx+1}',
                        ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=14, color='gray')

        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle('Generated 2D Material Structures (Top View)', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
