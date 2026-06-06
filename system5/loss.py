import torch
import torch.nn as nn

class ActionPhaseConsensusLoss(nn.Module):
    """
    ActionPhaseConsensusLoss evaluates the alignment of actions and complex-valued belief phases:
        L_cons = L_action + \lambda_phi * L_phase
    
    1. Action Consensus Loss (L_action):
        L_action = (1 / N) * \sum_i || a_i - \bar{a} ||_2^2
        Minimizes the variance of actions across agents to enforce group agreement.

    2. Phase Consensus Loss (L_phase):
        L_phase = (1 / |E|) * \sum_{(i,j) \in E} (1 - cos(\phi_i - \phi_j))
        Minimizes the phase difference between connected agents to achieve phase coherence.
        Instead of using explicit angles, it utilizes the Hermitian representation:
            cos(\phi_i - \phi_j) = Re( u_i * conj(u_j) )
        where u_i = \psi_i / ||\psi_i|| is the phase unit vector.
    """
    def __init__(self, lambda_phi: float = 0.5):
        super().__init__()
        self.lambda_phi = lambda_phi

    def forward(self, actions: torch.Tensor, psi: torch.Tensor, adj_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            actions: Real-valued actions tensor of shape (batch_size, num_agents, action_dim)
            psi: Complex-valued belief state tensor of shape (batch_size, num_agents, hidden_dim)
            adj_mask: Optional adjacency matrix mask of shape (batch_size, num_agents, num_agents)
        Returns:
            total_loss: Scalar tensor representing the combined loss
            loss_dict: Dictionary containing individual loss components for logging
        """
        batch_size, num_agents, action_dim = actions.shape
        device = actions.device

        # 1. Action Consensus Loss
        # Compute group mean action: (batch_size, 1, action_dim)
        mean_action = torch.mean(actions, dim=1, keepdim=True)
        # Sum of squared distances to mean divided by number of agents
        loss_action = torch.mean(torch.sum((actions - mean_action) ** 2, dim=-1))

        # 2. Phase Consensus Loss
        # Normalize psi to unit magnitude to extract phase vectors: u_i = psi_i / ||psi_i||
        eps = 1e-9
        psi_abs = torch.abs(psi)
        u = psi / (psi_abs + eps)  # (batch_size, num_agents, hidden_dim)

        # Compute pairwise inner products: u_i * conj(u_j)
        # Gram matrix of normalized states: shape (batch_size, num_agents, num_agents)
        # S_ij = (1 / D) * \sum_c u_i,c * conj(u_j,c)
        D = psi.size(-1)
        S = torch.matmul(u, torch.conj(u.transpose(-1, -2))) / D
        
        # Take the real part: cos(\phi_i - \phi_j)
        cos_diff = torch.real(S)  # (batch_size, num_agents, num_agents)

        # Cosine distance: 1 - cos(\phi_i - \phi_j)
        dist_matrix = 1.0 - cos_diff

        # Mask calculations
        if adj_mask is not None:
            # Mask out self-loops and non-edges
            # adj_mask must have 0 on the diagonal to exclude self-phase alignment
            diag_mask = torch.eye(num_agents, device=device).unsqueeze(0)
            valid_edges_mask = adj_mask * (1.0 - diag_mask)
            
            num_edges = torch.sum(valid_edges_mask, dim=(-2, -1), keepdim=True) + eps
            loss_phase = torch.sum(dist_matrix * valid_edges_mask, dim=(-2, -1)) / num_edges.squeeze(-1)
            loss_phase = torch.mean(loss_phase)
        else:
            # Fully connected graph excluding self-loops
            diag_mask = torch.eye(num_agents, device=device).unsqueeze(0)
            valid_edges_mask = 1.0 - diag_mask
            
            num_edges = num_agents * (num_agents - 1)
            loss_phase = torch.sum(dist_matrix * valid_edges_mask, dim=(-2, -1)) / num_edges
            loss_phase = torch.mean(loss_phase)

        # Total combined loss
        total_loss = loss_action + self.lambda_phi * loss_phase

        return total_loss, {
            "loss_total": total_loss.item(),
            "loss_action": loss_action.item(),
            "loss_phase": loss_phase.item()
        }
