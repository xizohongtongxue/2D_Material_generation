"""
Training script for GNN-based Conditional Diffusion Model.

Usage:
    python train.py                          # Train from scratch
    python train.py --resume checkpoints/model_epoch_20.pt  # Resume training
    python train.py --epochs 100             # Override epoch count
"""

import os
import sys
import argparse
import yaml
import time
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from models.diffusion_model import ConditionalDDPM
from dataset.material_dataset import get_dataloaders


def load_config(config_path: str = 'config.yaml') -> dict:
    """Load YAML configuration."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    config['_config_path'] = config_path
    return config


def save_checkpoint(model, optimizer, scheduler, epoch, loss_history, path):
    """Save training checkpoint."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss_history': loss_history,
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint.get('loss_history', {})


def train(config, args):
    """Main training loop."""
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Seed
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # Dataset
    print("\n=== Loading Dataset ===")
    train_loader, val_loader = get_dataloaders(config)
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Model
    print("\n=== Initializing Model ===")
    model = ConditionalDDPM(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # Optimizer
    tc = config['training']
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc['learning_rate'],
        weight_decay=tc['weight_decay'],
    )

    # Scheduler
    total_epochs = args.epochs or tc['epochs']
    warmup_epochs = tc.get('warmup_epochs', 10)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs - warmup_epochs, eta_min=1e-6
    )

    # Loss weights
    w_diff = tc['w_diffusion']
    w_her = tc['w_her']
    w_stab = tc['w_stability']
    w_synth = tc['w_synthesis']

    # Loss history
    loss_keys = ['L_total', 'L_diffusion', 'L_coord', 'L_type', 'L_lattice',
                 'L_her', 'L_stability', 'L_synthesis']
    loss_history = {k: [] for k in loss_keys}
    loss_history['epoch'] = []
    loss_history['val_loss'] = []
    start_epoch = 0

    # Resume
    if args.resume:
        print(f"\n=== Resuming from {args.resume} ===")
        start_epoch, saved_history = load_checkpoint(
            args.resume, model, optimizer, scheduler
        )
        if saved_history:
            loss_history = saved_history
        start_epoch += 1
        print(f"  Resuming from epoch {start_epoch}")

    model.to(device)

    # Training
    print(f"\n=== Training ({total_epochs} epochs) ===")
    print(f"  Loss weights: diff={w_diff}, her={w_her}, stab={w_stab}, synth={w_synth}")

    checkpoint_dir = tc.get('checkpoint_dir', 'checkpoints')
    checkpoint_interval = tc.get('checkpoint_interval', 20)
    log_interval = tc.get('log_interval', 10)

    best_val_loss = float('inf')

    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=False)
        for batch_data in pbar:
            batch_data = batch_data.to(device)
            B = int(batch_data.batch.max().item()) + 1

            # Prepare conditions
            conditions = torch.stack([
                batch_data.delta_g_h.view(B),
                batch_data.stability.view(B),
                batch_data.synthesizability.view(B),
            ], dim=1)  # [B, 3]

            # Forward
            loss_dict = model.compute_loss(batch_data, conditions)

            # Total loss
            L_total = (w_diff * loss_dict['L_diffusion'] +
                       w_her * loss_dict['L_her'] +
                       w_stab * loss_dict['L_stability'] +
                       w_synth * loss_dict['L_synthesis'])

            # Backward
            optimizer.zero_grad()
            L_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get('grad_clip', 1.0))
            optimizer.step()

            # Accumulate
            epoch_losses['L_total'] += L_total.item()
            for k in loss_keys:
                if k in loss_dict:
                    epoch_losses[k] += loss_dict[k].item()
            n_batches += 1

            pbar.set_postfix({
                'loss': f"{L_total.item():.4f}",
                'diff': f"{loss_dict['L_diffusion'].item():.4f}",
            })

        # LR scheduler (after warmup)
        if epoch >= warmup_epochs:
            scheduler.step()

        # Average epoch losses
        for k in loss_keys:
            avg = epoch_losses.get(k, 0) / max(n_batches, 1)
            loss_history[k].append(avg)
        loss_history['epoch'].append(epoch)

        # Validation
        model.eval()
        val_loss_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_data in val_loader:
                batch_data = batch_data.to(device)
                B = int(batch_data.batch.max().item()) + 1
                conditions = torch.stack([
                    batch_data.delta_g_h.view(B),
                    batch_data.stability.view(B),
                    batch_data.synthesizability.view(B),
                ], dim=1)
                loss_dict = model.compute_loss(batch_data, conditions)
                val_loss_total += loss_dict['L_diffusion'].item()
                val_batches += 1

        avg_val = val_loss_total / max(val_batches, 1)
        loss_history['val_loss'].append(avg_val)

        # Logging
        if (epoch + 1) % log_interval == 0 or epoch == 0:
            lr = optimizer.param_groups[0]['lr']
            avg_total = loss_history['L_total'][-1]
            avg_diff = loss_history['L_diffusion'][-1]
            avg_her = loss_history['L_her'][-1]
            print(f"  Epoch {epoch+1:4d} | Loss: {avg_total:.4f} | "
                  f"Diff: {avg_diff:.4f} | HER: {avg_her:.4f} | "
                  f"Val: {avg_val:.4f} | LR: {lr:.2e}")

        # Checkpoint
        if (epoch + 1) % checkpoint_interval == 0:
            ckpt_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch+1}.pt")
            save_checkpoint(model, optimizer, scheduler, epoch, loss_history, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

        # Best model
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            save_checkpoint(model, optimizer, scheduler, epoch, loss_history,
                           os.path.join(checkpoint_dir, "model_best.pt"))

    # Final checkpoint
    final_path = os.path.join(checkpoint_dir, "model_final.pt")
    save_checkpoint(model, optimizer, scheduler, total_epochs - 1, loss_history, final_path)
    print(f"\n=== Training complete! Final checkpoint: {final_path} ===")

    # Auto-generate results via subprocess to avoid GPU↔CPU segfault
    print("\n=== Generating structures and visualizations ===")
    import subprocess
    result = subprocess.run(
        [sys.executable, 'test.py', '--checkpoint', final_path],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    if result.returncode != 0:
        print("  Warning: test.py exited with non-zero code. Run it manually: python test.py")


def main():
    parser = argparse.ArgumentParser(description='Train GNN Conditional Diffusion Model')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Config file path')
    args = parser.parse_args()

    config = load_config(args.config)
    train(config, args)


if __name__ == '__main__':
    main()
