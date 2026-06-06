import torch
import torch.nn as nn
import torch.nn.functional as F

class HamiltonianCoupling(nn.Module):
    """
    HamiltonianCoupling implements the network coupling interactions governed by the coupling Hamiltonian:
        H_c = \sum_{(i,j) \in E} \kappa_{ij} * ( \psi_i \psi_j^\dagger + \psi_j \psi_i^\dagger )
    
    When this Hermitian operator acts on the agent states, it produces a coupling update vector for each agent i:
        coupling_vector_i = (\sum_j \kappa_{ij} * \langle \psi_j, \psi_i \rangle) * \psi_i + ||\psi_i||^2 * \sum_j \kappa_{ij} * \psi_j
        
    This vector captures both:
        1. Interference effects (from the inner product \langle \psi_j, \psi_i \rangle scaling the self-belief).
        2. Consensus force (pulling towards the weighted neighborhood states scaled by self-belief intensity).
    """
    def __init__(self, hidden_dim: int, num_agents: int, learnable_kappa: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_agents = num_agents
        self.learnable_kappa = learnable_kappa

        if learnable_kappa:
            # Self-attention weights to compute dynamic, context-dependent coupling strengths \kappa_{ij}
            self.query = nn.Linear(hidden_dim * 2, hidden_dim)  # *2 since complex is flattened to real
            self.key = nn.Linear(hidden_dim * 2, hidden_dim)
            self.scale = 1.0 / (hidden_dim ** 0.5)

    def compute_dynamic_kappa(self, psi: torch.Tensor) -> torch.Tensor:
        """
        Computes dynamic coupling weights \kappa_ij based on self-attention of complex agent states.
        Args:
            psi: Complex tensor (B, N, D)
        Returns:
            kappa: Real-valued coupling weights (B, N, N) satisfying sum_j \kappa_ij = 1
        """
        # Flatten complex to real (B, N, 2*D) for standard PyTorch linear layers
        psi_real = torch.cat([psi.real, psi.imag], dim=-1)
        
        q = self.query(psi_real)  # (B, N, D)
        k = self.key(psi_real)    # (B, N, D)
        
        # Attention logits: (B, N, N)
        attn_logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        kappa = F.softmax(attn_logits, dim=-1)
        return kappa

    def forward(self, psi: torch.Tensor, adj_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            psi: Complex belief state tensor of shape (batch_size, num_agents, hidden_dim)
            adj_mask: Optional static adjacency matrix (batch_size, num_agents, num_agents)
        Returns:
            coupling_out: Complex coupling update tensor of shape (batch_size, num_agents, hidden_dim)
        """
        # 1. Obtain coupling strengths \kappa
        if self.learnable_kappa:
            kappa = self.compute_dynamic_kappa(psi)
        else:
            if adj_mask is not None:
                kappa = adj_mask
            else:
                # Default to uniform fully connected graph (with self-loops removed/kept)
                kappa = torch.ones(psi.size(0), self.num_agents, self.num_agents, device=psi.device) / self.num_agents

        if adj_mask is not None:
            # Mask out non-existent edges
            kappa = kappa * adj_mask
            # Re-normalize rows to sum to 1 where possible
            row_sums = kappa.sum(dim=-1, keepdim=True) + 1e-9
            kappa = kappa / row_sums

        # 2. Compute pairwise complex inner products S_ij = \langle \psi_j, \psi_i \rangle
        # psi shape: (B, N, D)
        # S_ij = (1 / D) * \sum_c \psi_i,c * conj(\psi_j,c)
        # S is of shape (B, N, N)
        S = torch.matmul(psi, torch.conj(psi.transpose(-1, -2))) / self.hidden_dim

        # 3. Compute Part 1: C_i * \psi_i, where C_i = \sum_j \kappa_ij * S_ij
        # kappa is real, S is complex
        C = torch.sum(kappa.to(S.dtype) * S, dim=-1, keepdim=True)  # (B, N, 1)
        part1 = C * psi  # (B, N, D)

        # 4. Compute Part 2: ||\psi_i||^2 * \sum_j \kappa_ij * \psi_j
        # S_ii = ||\psi_i||^2
        S_ii = torch.diagonal(S, dim1=-2, dim2=-1).unsqueeze(-1)  # (B, N, 1)
        # Ensure S_ii is treated as real (magnitude squared is real)
        S_ii = torch.abs(S_ii).to(S.dtype)
        
        neighbor_sum = torch.matmul(kappa.to(psi.dtype), psi)  # (B, N, D)
        part2 = S_ii * neighbor_sum  # (B, N, D)

        # 5. Combined coupling update
        coupling_out = part1 + part2
        return coupling_out
