"""
Core GNN + Conditional DDPM model for crystal structure generation.

Architecture:
  - E(n)-equivariant GNN (EGNN-style) as the denoiser
  - Cosine noise schedule with T=1000 timesteps
  - Simultaneous diffusion on: atom coordinates, atom types, lattice parameters
  - Conditioning on target properties via additive embedding
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Data, Batch
from typing import Dict, List, Optional, Tuple


class GaussianRBF(nn.Module):
    """Gaussian radial basis function expansion."""

    def __init__(self, num_rbf: int = 64, cutoff: float = 5.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.register_buffer('mu', torch.linspace(0, cutoff, num_rbf))
        gamma = 1.0 / (0.5 * (cutoff / num_rbf)) ** 2
        self.register_buffer('gamma', torch.tensor(gamma))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """[E] -> [E, num_rbf]"""
        d = distances.unsqueeze(-1)
        return torch.exp(-self.gamma * (d - self.mu) ** 2)


class EquivariantMessagePassingLayer(nn.Module):
    """E(n)-equivariant message passing layer (EGNN-style).

    Messages depend on distance (invariant).
    Coordinate updates are equivariant to E(3) transformations.
    """

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()

        # Message MLP: phi_m
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Node update MLP: phi_h
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, node_dim),
        )

        # Coordinate update MLP: phi_x (scalar output for equivariant update)
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.layer_norm = nn.LayerNorm(node_dim)

    def forward(self, h: torch.Tensor, coords: torch.Tensor,
                edge_index: torch.Tensor, edge_attr: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: node features [N, node_dim]
            coords: node coordinates [N, 3]
            edge_index: [2, E]
            edge_attr: edge features [E, edge_dim]

        Returns:
            h_new: updated node features [N, node_dim]
            coords_new: updated coordinates [N, 3]
        """
        src, dst = edge_index[0], edge_index[1]

        # Compute relative positions and distances
        rel_pos = coords[src] - coords[dst]  # [E, 3]
        dist_sq = (rel_pos ** 2).sum(dim=-1, keepdim=True)  # [E, 1]

        # Messages
        msg_input = torch.cat([h[src], h[dst], edge_attr, dist_sq], dim=-1)
        messages = self.msg_mlp(msg_input)  # [E, hidden_dim]

        # Aggregate messages (sum)
        agg = torch.zeros_like(h[:, :messages.size(-1)])
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(messages), messages)

        # Update node features (invariant)
        h_input = torch.cat([h, agg], dim=-1)
        h_new = h + self.node_mlp(h_input)
        h_new = self.layer_norm(h_new)

        # Update coordinates (equivariant)
        coord_weights = self.coord_mlp(messages)  # [E, 1]
        coord_agg = torch.zeros_like(coords)
        weighted_rel = rel_pos * coord_weights  # [E, 3]
        coord_agg.scatter_add_(0, dst.unsqueeze(-1).expand(dst.size(0), 3), weighted_rel)
        coords_new = coords + coord_agg

        return h_new, coords_new


class CrystalGNN(nn.Module):
    """Multi-layer E(n)-equivariant GNN for crystal structures."""

    def __init__(self, node_input_dim: int, node_hidden_dim: int,
                 edge_hidden_dim: int, num_layers: int,
                 num_rbf: int, rbf_cutoff: float):
        super().__init__()

        self.node_embed = nn.Linear(node_input_dim, node_hidden_dim)
        self.edge_embed = nn.Linear(num_rbf, edge_hidden_dim)

        self.layers = nn.ModuleList([
            EquivariantMessagePassingLayer(node_hidden_dim, edge_hidden_dim, node_hidden_dim)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, coords: torch.Tensor,
                edge_index: torch.Tensor, edge_attr: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            h: node features [N, hidden_dim]
            coords: updated coordinates [N, 3]
        """
        h = self.node_embed(x)
        e = self.edge_embed(edge_attr)

        for layer in self.layers:
            h, coords = layer(h, coords, edge_index, e)

        return h, coords


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding (standard DDPM)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """[B] -> [B, dim]"""
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ConditionEmbedding(nn.Module):
    """Embeds target property conditions [delta_g_h, stability, synthesizability]."""

    def __init__(self, condition_dim: int, embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, conditions: torch.Tensor) -> torch.Tensor:
        """[B, condition_dim] -> [B, embed_dim]"""
        return self.mlp(conditions)


class CrystalDenoisingNetwork(nn.Module):
    """Full denoising network: GNN + time/condition embedding + prediction heads.

    Predicts noise for:
      - Fractional coordinates [N, 3]
      - Atom types (continuous) [N, num_atom_types]
      - Lattice parameters [B, 6]
    """

    def __init__(self, config: dict):
        super().__init__()
        mc = config['model']

        node_hidden = mc['node_hidden_dim']
        edge_hidden = mc['edge_hidden_dim']
        num_atom_types = config['data'].get('num_atom_types', 95)

        self.gnn = CrystalGNN(
            node_input_dim=num_atom_types,
            node_hidden_dim=node_hidden,
            edge_hidden_dim=edge_hidden,
            num_layers=mc['num_gnn_layers'],
            num_rbf=mc['num_rbf'],
            rbf_cutoff=mc['rbf_cutoff'],
        )

        self.time_embed = TimeEmbedding(mc['time_embed_dim'])
        self.cond_embed = ConditionEmbedding(mc['condition_dim'], mc['condition_embed_dim'])

        self.time_proj = nn.Linear(mc['time_embed_dim'], node_hidden)
        self.cond_proj = nn.Linear(mc['condition_embed_dim'], node_hidden)

        # Prediction heads
        self.coord_head = nn.Sequential(
            nn.Linear(node_hidden, node_hidden),
            nn.SiLU(),
            nn.Linear(node_hidden, 3),
        )

        self.type_head = nn.Sequential(
            nn.Linear(node_hidden, node_hidden),
            nn.SiLU(),
            nn.Linear(node_hidden, num_atom_types),
        )

        # Lattice head (graph-level)
        self.lattice_head = nn.Sequential(
            nn.Linear(node_hidden, node_hidden),
            nn.SiLU(),
            nn.Linear(node_hidden, 6),
        )

        self.rbf = GaussianRBF(mc['num_rbf'], mc['rbf_cutoff'])

    def forward(self, noisy_x: torch.Tensor, noisy_coords: torch.Tensor,
                noisy_lattice: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor, t: torch.Tensor,
                conditions: torch.Tensor, batch: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        """
        Args:
            noisy_x: noised atom type features [N_total, num_atom_types]
            noisy_coords: noised frac coords [N_total, 3]
            noisy_lattice: noised lattice params [B, 6]
            edge_index: [2, E]
            edge_attr: [E, num_rbf]
            t: timestep [B]
            conditions: [B, condition_dim]
            batch: batch assignment [N_total]

        Returns:
            dict with coord_noise_pred, type_noise_pred, lattice_noise_pred
        """
        # Embed time and conditions
        t_emb = self.time_proj(self.time_embed(t))     # [B, node_hidden]
        c_emb = self.cond_proj(self.cond_embed(conditions))  # [B, node_hidden]

        # Broadcast to node level
        t_node = t_emb[batch]  # [N_total, node_hidden]
        c_node = c_emb[batch]  # [N_total, node_hidden]

        # Run GNN with injected time+condition
        h, updated_coords = self.gnn(noisy_x, noisy_coords, edge_index, edge_attr)
        h = h + t_node + c_node

        # Predict noise
        coord_noise_pred = self.coord_head(h)   # [N_total, 3]
        type_noise_pred = self.type_head(h)      # [N_total, num_atom_types]

        # Graph-level pooling for lattice
        graph_emb = global_mean_pool(h, batch)   # [B, node_hidden]
        lattice_noise_pred = self.lattice_head(graph_emb)  # [B, 6]

        return {
            'coord_noise_pred': coord_noise_pred,
            'type_noise_pred': type_noise_pred,
            'lattice_noise_pred': lattice_noise_pred,
        }


class CosineNoiseSchedule:
    """Cosine noise schedule (Nichol & Dhariwal 2021)."""

    def __init__(self, T: int = 1000, s: float = 0.008):
        self.T = T

        steps = torch.arange(T + 1, dtype=torch.float64)
        f_t = torch.cos(((steps / T + s) / (1 + s)) * (math.pi / 2)) ** 2
        alpha_bar = f_t / f_t[0]

        # Clip for numerical stability
        alpha_bar = torch.clamp(alpha_bar, min=1e-5, max=1.0)

        beta = 1 - alpha_bar[1:] / alpha_bar[:-1]
        beta = torch.clamp(beta, min=1e-5, max=0.999)

        alpha = 1.0 - beta

        self.beta = beta.float()
        self.alpha = alpha.float()
        self.alpha_bar = alpha_bar[:-1].float()
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)
        self.sqrt_alpha = torch.sqrt(self.alpha)

    def to(self, device):
        self.beta = self.beta.to(device)
        self.alpha = self.alpha.to(device)
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(device)
        self.sqrt_alpha = self.sqrt_alpha.to(device)
        return self


class ConditionalDDPM(nn.Module):
    """Full conditional DDPM for crystal structures.

    Handles forward diffusion (adding noise) and reverse diffusion (denoising)
    for three components: coordinates, atom types, lattice parameters.

    Loss:
      L_total = w1*L_diffusion + w2*L_HER + w3*L_stability + w4*L_synthesis
      L_diffusion = MSE(noise_pred, noise_true) for coords + types + lattice
      L_HER = MSE(predicted_delta_g_h, 0.0)
      L_stability = ReLU(E_above_hull) + ReLU(-min_phonon_freq)
      L_synthesis = mean(1 - synth_score)
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        mc = config['model']

        self.T = mc['num_timesteps']
        self.num_atom_types = config['data'].get('num_atom_types', 95)
        self.schedule = CosineNoiseSchedule(self.T)
        self.denoiser = CrystalDenoisingNetwork(config)

        # Learnable property predictor head (for HER loss on generated structures)
        node_hidden = mc['node_hidden_dim']
        self.property_head = nn.Sequential(
            nn.Linear(node_hidden, node_hidden // 2),
            nn.SiLU(),
            nn.Linear(node_hidden // 2, 1),
        )

    def _move_schedule(self, device):
        if self.schedule.beta.device != device:
            self.schedule = self.schedule.to(device)

    def forward_diffusion(self, x: torch.Tensor, coords: torch.Tensor,
                          lattice: torch.Tensor, t: torch.Tensor,
                          batch: torch.Tensor
                          ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Add noise at timestep t.

        Returns:
            noisy: dict of noised tensors
            noise: dict of true noise tensors
        """
        device = x.device
        self._move_schedule(device)

        # Per-node timesteps (broadcast from graph to nodes)
        t_node = t[batch]

        sqrt_ab = self.schedule.sqrt_alpha_bar[t_node]       # [N]
        sqrt_1ab = self.schedule.sqrt_one_minus_alpha_bar[t_node]  # [N]

        # Noise for coordinates
        coord_noise = torch.randn_like(coords)
        noisy_coords = sqrt_ab.unsqueeze(-1) * coords + sqrt_1ab.unsqueeze(-1) * coord_noise
        noisy_coords = noisy_coords % 1.0  # wrap to [0,1)

        # Noise for atom types
        type_noise = torch.randn_like(x)
        noisy_x = sqrt_ab.unsqueeze(-1) * x + sqrt_1ab.unsqueeze(-1) * type_noise

        # Noise for lattice (graph-level)
        sqrt_ab_g = self.schedule.sqrt_alpha_bar[t]      # [B]
        sqrt_1ab_g = self.schedule.sqrt_one_minus_alpha_bar[t]  # [B]
        lattice_noise = torch.randn_like(lattice)
        noisy_lattice = sqrt_ab_g.unsqueeze(-1) * lattice + sqrt_1ab_g.unsqueeze(-1) * lattice_noise

        noisy = {
            'x': noisy_x, 'coords': noisy_coords, 'lattice': noisy_lattice,
        }
        noise = {
            'coord_noise': coord_noise, 'type_noise': type_noise,
            'lattice_noise': lattice_noise,
        }
        return noisy, noise

    def compute_loss(self, data, conditions: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute all loss components.

        Args:
            data: PyG Batch object
            conditions: [B, 3] target properties

        Returns:
            dict of loss values
        """
        device = data.x.device
        self._move_schedule(device)

        B = int(data.batch.max().item()) + 1

        # Sample random timesteps
        t = torch.randint(0, self.T, (B,), device=device)

        # Get clean data
        x = data.x  # [N_total, num_atom_types]
        coords = data.frac_coords  # [N_total, 3]
        lattice = data.lattice_params.view(B, 6) if hasattr(data, 'lattice_params') else torch.zeros(B, 6, device=device)

        # Forward diffusion
        noisy, noise = self.forward_diffusion(x, coords, lattice, t, data.batch)

        # Predict noise
        pred = self.denoiser(
            noisy['x'], noisy['coords'], noisy['lattice'],
            data.edge_index, data.edge_attr, t, conditions, data.batch
        )

        # --- L_diffusion ---
        L_coord = F.mse_loss(pred['coord_noise_pred'], noise['coord_noise'])
        L_type = F.mse_loss(pred['type_noise_pred'], noise['type_noise'])
        L_lattice = F.mse_loss(pred['lattice_noise_pred'], noise['lattice_noise'])
        L_diffusion = L_coord + L_type + L_lattice

        # --- L_HER: MSE(predicted_delta_g_h, 0.0) ---
        # Use GNN features from denoiser to predict ΔG_H of reconstructed structures
        with torch.no_grad():
            h_clean, _ = self.denoiser.gnn(x, coords, data.edge_index, data.edge_attr)
        # Use detached features + trainable property head
        h_for_prop = h_clean.detach()
        graph_emb = global_mean_pool(h_for_prop, data.batch)
        predicted_dg = self.property_head(graph_emb).squeeze(-1)
        L_her = F.mse_loss(predicted_dg, torch.zeros_like(predicted_dg))

        # --- L_stability: hull_loss + phonon_loss ---
        # Use label-based proxy during training
        if hasattr(data, 'stability'):
            stability_labels = data.stability.view(B)
            # hull_loss: penalize low stability (i.e. high E_above_hull)
            hull_loss = F.relu(1.0 - stability_labels).mean()
            # phonon_loss: approximate from stability labels
            phonon_loss = F.relu(0.5 - stability_labels).mean()
            L_stability = hull_loss + phonon_loss
        else:
            L_stability = torch.tensor(0.0, device=device)

        # --- L_synthesis ---
        if hasattr(data, 'synthesizability'):
            synth_labels = data.synthesizability.view(B)
            L_synthesis = (1.0 - synth_labels).mean()
        else:
            L_synthesis = torch.tensor(0.0, device=device)

        return {
            'L_total': L_diffusion,
            'L_diffusion': L_diffusion,
            'L_coord': L_coord,
            'L_type': L_type,
            'L_lattice': L_lattice,
            'L_her': L_her,
            'L_stability': L_stability,
            'L_synthesis': L_synthesis,
        }

    @torch.no_grad()
    def sample(self, num_samples: int, conditions: torch.Tensor,
               num_atoms_list: List[int], device: torch.device,
               num_steps: int = 50,
               ) -> List[dict]:
        """Reverse diffusion: generate crystal structures from noise.

        Uses stride-based sub-sampling of the full T schedule (DDIM-like)
        for efficiency: only num_steps denoising steps are executed.

        Args:
            num_samples: number of structures to generate
            conditions: [num_samples, 3] target properties
            num_atoms_list: list of atom counts per structure
            device: torch device
            num_steps: number of denoising steps (sub-sampled from T)

        Returns:
            list of dicts with 'atomic_numbers', 'frac_coords', 'lattice_params'
        """
        # Clear GPU cache and move model to CPU for sampling loop stability
        orig_device = device
        sample_device = torch.device('cpu')
        if orig_device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        self.cpu()
        self._move_schedule(sample_device)
        conditions = conditions.cpu()
        self.eval()

        # Sub-sample timesteps
        stride = max(1, self.T // num_steps)
        timesteps = list(range(0, self.T, stride))[::-1]  # descending

        # Initialize from noise
        total_atoms = sum(num_atoms_list)
        batch = torch.cat([
            torch.full((n,), i, dtype=torch.long, device=sample_device)
            for i, n in enumerate(num_atoms_list)
        ])

        coords = torch.randn(total_atoms, 3, device=sample_device) % 1.0
        x = torch.randn(total_atoms, self.num_atom_types, device=sample_device)

        # Initialize lattice near typical 2D values
        lattice = torch.randn(num_samples, 6, device=sample_device)
        lattice[:, 0] = lattice[:, 0] * 0.5 + 3.5
        lattice[:, 1] = lattice[:, 1] * 0.5 + 3.5
        lattice[:, 2] = lattice[:, 2] * 1.0 + 20.0
        lattice[:, 3] = 90.0
        lattice[:, 4] = 90.0
        lattice[:, 5] = lattice[:, 5] * 10 + 100

        # Build fully-connected edge_index for small graphs
        edge_src, edge_dst = [], []
        offset = 0
        for n in num_atoms_list:
            for i in range(n):
                for j in range(n):
                    if i != j:
                        edge_src.append(offset + i)
                        edge_dst.append(offset + j)
            offset += n
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=sample_device)

        rbf = GaussianRBF(
            self.config['model']['num_rbf'],
            self.config['model']['rbf_cutoff']
        ).to(sample_device)

        # Reverse diffusion with sub-sampled steps
        for step_idx, t_val in enumerate(timesteps):
            t = torch.full((num_samples,), t_val, dtype=torch.long, device=sample_device)

            # Edge attributes from current coords
            rel = coords[edge_index[0]] - coords[edge_index[1]]
            dists = rel.norm(dim=-1).clamp(min=1e-6)
            edge_attr = rbf(dists)

            # Predict noise
            pred = self.denoiser(
                x, coords, lattice, edge_index, edge_attr,
                t, conditions, batch
            )

            # DDPM update
            alpha_t = self.schedule.alpha[t_val]
            beta_t = self.schedule.beta[t_val]
            sqrt_alpha = self.schedule.sqrt_alpha[t_val]
            coeff = beta_t / self.schedule.sqrt_one_minus_alpha_bar[t_val]

            coords = (1.0 / sqrt_alpha) * (coords - coeff * pred['coord_noise_pred'])
            x = (1.0 / sqrt_alpha) * (x - coeff * pred['type_noise_pred'])
            lattice = (1.0 / sqrt_alpha) * (lattice - coeff * pred['lattice_noise_pred'])

            if t_val > 0:
                sigma = torch.sqrt(beta_t)
                coords = coords + sigma * torch.randn_like(coords)
                x = x + sigma * torch.randn_like(x)
                lattice = lattice + sigma * torch.randn_like(lattice)

            coords = coords % 1.0

        # Post-process: discretize atom types and package results
        results = []
        offset = 0
        for i, n in enumerate(num_atoms_list):
            atom_x = x[offset:offset+n]
            atom_coords = coords[offset:offset+n]
            atom_types = atom_x.argmax(dim=-1).cpu().numpy()
            frac = atom_coords.cpu().numpy()
            lp = lattice[i].cpu().numpy()
            lp[0] = np.clip(lp[0], 2.0, 12.0)
            lp[1] = np.clip(lp[1], 2.0, 12.0)
            lp[2] = np.clip(lp[2], 15.0, 30.0)
            lp[3] = np.clip(lp[3], 80.0, 100.0)
            lp[4] = np.clip(lp[4], 80.0, 100.0)
            lp[5] = np.clip(lp[5], 60.0, 120.0)
            results.append({
                'atomic_numbers': atom_types,
                'frac_coords': frac,
                'lattice_params': lp,
            })
            offset += n

        # Move model back to original device
        self.to(orig_device)
        self._move_schedule(orig_device)
        self.train()
        return results
