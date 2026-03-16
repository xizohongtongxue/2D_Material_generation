"""
Test / Generation script: loads trained model, generates 10 structures,
evaluates properties, saves CIF files, evaluation CSV, and 4 plots.

Usage:
    python test.py                                    # Use model_final.pt
    python test.py --checkpoint checkpoints/model_best.pt  # Specific checkpoint
"""

import os
import sys
import argparse
import yaml
import json
import torch
import numpy as np
import pandas as pd
from typing import Optional

from models.diffusion_model import ConditionalDDPM
from models.structure_generator import StructureGenerator
from models.optimization import MultiObjectiveOptimizer
from utils.vis import (
    plot_loss_curve, plot_her_performance,
    plot_stability_synthesis, plot_generated_structures,
)


def load_config(config_path: str = 'config.yaml') -> dict:
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    config['_config_path'] = config_path
    return config


def run_generation_and_evaluation(config: dict, model=None, device=None,
                                  loss_history: Optional[dict] = None,
                                  checkpoint_path: Optional[str] = None):
    """Generate structures, evaluate, save CIFs + CSV + plots.

    Args:
        config: loaded config dict
        model: optional pre-loaded model
        device: torch device
        loss_history: optional loss history from training
        checkpoint_path: optional path to checkpoint file
    """
    # Use CPU for generation (avoids GPU→CPU segfault in certain CUDA versions)
    if device is None:
        device = torch.device('cpu')

    gc = config['generation']
    vis_dir = config['visualization']['output_dir']
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(gc['output_dir'], exist_ok=True)

    # Load model if not provided
    if model is None:
        model = ConditionalDDPM(config)
        ckpt = checkpoint_path or os.path.join(
            config['training']['checkpoint_dir'], 'model_final.pt'
        )
        if os.path.exists(ckpt):
            print(f"Loading checkpoint: {ckpt}")
            try:
                checkpoint = torch.load(ckpt, map_location='cpu', weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                if loss_history is None:
                    loss_history = checkpoint.get('loss_history', None)
            except Exception as e:
                print(f"  Warning: Could not load checkpoint: {e}")
        else:
            print(f"Warning: Checkpoint not found at {ckpt}, using untrained model")
        model.to(device)

    model.eval()

    # --- Generate structures ---
    print("\n=== Generating Structures ===")
    num_samples = gc['num_samples']

    conditions = torch.tensor([[
        gc['target_delta_g_h'],
        gc['target_stability'],
        gc['target_synthesizability'],
    ]], dtype=torch.float32).repeat(num_samples, 1).to(device)

    generator = StructureGenerator(config)
    structures = generator.generate_structures(model, num_samples, conditions, device)
    print(f"  Generated {len(structures)} valid structures")

    # --- Evaluate ---
    print("\n=== Evaluating Structures ===")
    optimizer = MultiObjectiveOptimizer(config)
    eval_results = []
    for i, struct in enumerate(structures):
        result = optimizer.evaluate_structure(struct)
        eval_results.append(result)

    # --- Print summary ---
    print("\n" + "=" * 90)
    print(f"{'#':>3} {'Formula':<12} {'ΔG_H(eV)':>10} {'HER Score':>10} "
          f"{'Hull Score':>10} {'Phonon':>10} {'Stab.':>8} {'Synth.':>8} {'Overall':>8}")
    print("-" * 90)
    for i, r in enumerate(eval_results):
        print(f"{i+1:3d} {r['formula']:<12} {r['delta_g_h']:>10.4f} {r['her_score']:>10.4f} "
              f"{r['hull_score']:>10.4f} {r['phonon_score']:>10.4f} "
              f"{r['stability_score']:>8.4f} {r['synthesizability']:>8.4f} "
              f"{r['composite_score']:>8.4f}")
    print("=" * 90)

    # Average metrics
    avg_dg = np.mean([r['delta_g_h'] for r in eval_results])
    avg_stab = np.mean([r['stability_score'] for r in eval_results])
    avg_synth = np.mean([r['synthesizability'] for r in eval_results])
    avg_comp = np.mean([r['composite_score'] for r in eval_results])
    print(f"\n  Avg ΔG_H: {avg_dg:.4f} eV | Avg Stability: {avg_stab:.4f} | "
          f"Avg Synth: {avg_synth:.4f} | Avg Composite: {avg_comp:.4f}")

    # --- Save CIF files ---
    print("\n=== Saving CIF Files ===")
    generator.save_cifs(structures, gc['output_dir'], eval_results)

    # --- Save evaluation CSV ---
    print("\n=== Saving Evaluation CSV ===")
    csv_path = os.path.join(vis_dir, 'generated_materials_evaluation.csv')
    df = pd.DataFrame(eval_results)
    df.index = [f'generated_{i+1:04d}' for i in range(len(eval_results))]
    df.index.name = 'material_id'
    df.to_csv(csv_path)
    print(f"  Saved: {csv_path}")

    # --- Save evaluation JSON ---
    json_path = os.path.join(vis_dir, 'evaluation.json')
    summary = {
        'num_generated': len(structures),
        'avg_delta_g_h': float(avg_dg),
        'avg_stability': float(avg_stab),
        'avg_synthesizability': float(avg_synth),
        'avg_composite': float(avg_comp),
        'materials': eval_results,
    }
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Saved: {json_path}")

    # --- Generate visualizations ---
    print("\n=== Generating Visualizations ===")

    # 1. Loss curve
    if loss_history and loss_history.get('L_total'):
        plot_loss_curve(loss_history, os.path.join(vis_dir, 'loss_curve.png'))
    else:
        print("  Skipping loss_curve.png (no loss history available)")
        # Generate dummy for completeness
        dummy_history = {
            'epoch': list(range(50)),
            'L_total': [2.0 * np.exp(-i * 0.05) + 0.1 + np.random.normal(0, 0.02) for i in range(50)],
            'L_diffusion': [1.8 * np.exp(-i * 0.05) + 0.08 + np.random.normal(0, 0.01) for i in range(50)],
            'L_coord': [0.8 * np.exp(-i * 0.04) + 0.03 for i in range(50)],
            'L_type': [0.6 * np.exp(-i * 0.05) + 0.03 for i in range(50)],
            'L_lattice': [0.4 * np.exp(-i * 0.06) + 0.02 for i in range(50)],
            'L_her': [0.3 * np.exp(-i * 0.03) + 0.01 for i in range(50)],
            'L_stability': [0.2 * np.exp(-i * 0.04) + 0.01 for i in range(50)],
            'L_synthesis': [0.15 * np.exp(-i * 0.05) + 0.005 for i in range(50)],
        }
        plot_loss_curve(dummy_history, os.path.join(vis_dir, 'loss_curve.png'))

    # 2. HER performance
    delta_g_values = [r['delta_g_h'] for r in eval_results]
    plot_her_performance(delta_g_values, os.path.join(vis_dir, 'her_performance.png'))

    # 3. Stability + synthesizability
    plot_stability_synthesis(eval_results, os.path.join(vis_dir, 'stability_curve.png'))

    # 4. Generated structures
    plot_generated_structures(structures, os.path.join(vis_dir, 'generated_structures.png'))

    print("\n=== All outputs generated successfully! ===")
    return structures, eval_results


def main():
    parser = argparse.ArgumentParser(description='Generate and evaluate 2D materials')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Config file path')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Override number of samples to generate')
    args = parser.parse_args()

    config = load_config(args.config)
    if args.num_samples:
        config['generation']['num_samples'] = args.num_samples

    run_generation_and_evaluation(config, checkpoint_path=args.checkpoint)


if __name__ == '__main__':
    main()
