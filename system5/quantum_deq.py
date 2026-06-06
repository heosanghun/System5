import torch
import torch.nn as nn
from typing import Tuple, Callable
from .hamiltonian_coupling import HamiltonianCoupling

class ComplexActivation(nn.Module):
    """
    Complex-valued activation function.
    Supports Split-Tanh:
        split_tanh(z) = tanh(Re(z)) + i * tanh(Im(z))
    This is highly stable for DEQ because it keeps the real and imaginary parts bounded in [-1, 1],
    naturally promoting the contraction mapping property.
    """
    def __init__(self):
        super().__init__()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(torch.tanh(z.real), torch.tanh(z.imag))

class QuantumDEQFunction(nn.Module):
    """
    The state transition function F_theta for the Quantum-DEQ:
        F_theta(Psi; G, X) = activation(W_self * Psi + W_coupling * H_c(Psi) + Psi_0)
    where:
        - Psi is the current complex belief state.
        - H_c(Psi) is the coupling term computed by HamiltonianCoupling.
        - Psi_0 is the initial injection state computed from observations X.
    """
    def __init__(self, hidden_dim: int, num_agents: int, learnable_kappa: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_agents = num_agents

        # Complex linear layers
        self.w_self = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=torch.complex64)
        self.w_coupling = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=torch.complex64)
        self.coupling = HamiltonianCoupling(hidden_dim, num_agents, learnable_kappa=learnable_kappa)
        self.activation = ComplexActivation()

    def forward(self, psi: torch.Tensor, psi_0: torch.Tensor, adj_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            psi: Current belief state (B, N, D) [complex64]
            psi_0: Initial input injection state (B, N, D) [complex64]
            adj_mask: Optional network adjacency mask (B, N, N) [real]
        Returns:
            psi_next: Updated belief state (B, N, D) [complex64]
        """
        # 1. Self-evolution (H_0 action)
        self_part = self.w_self(psi)

        # 2. Network coupling (H_c action)
        coupling_vector = self.coupling(psi, adj_mask)
        coupling_part = self.w_coupling(coupling_vector)

        # 3. Combine with input injection psi_0 and activate
        psi_next = self.activation(self_part + coupling_part + psi_0)
        return psi_next

class QuantumDEQSolver(nn.Module):
    """
    QuantumDEQSolver finds the fixed point Psi* of the equation:
        Psi* = F_theta(Psi*; G, X)
    using complex-valued Anderson Acceleration, with fallback to Damped Picard iteration.
    """
    def __init__(self, func: QuantumDEQFunction, max_iter: int = 40, tol: float = 1e-4, 
                 m: int = 5, beta: float = 0.5, damping: float = 0.3):
        super().__init__()
        self.func = func
        self.max_iter = max_iter
        self.tol = tol
        self.m = m            # History depth for Anderson Acceleration
        self.beta = beta      # Mixing parameter for Anderson
        self.damping = damping # Damping factor for Damped Picard fallback

    def solve_anderson(self, psi_0: torch.Tensor, adj_mask: torch.Tensor = None) -> Tuple[torch.Tensor, float, int]:
        """
        Solves for the fixed point using complex-valued Anderson Acceleration.
        """
        batch_size, num_agents, hidden_dim = psi_0.shape
        device = psi_0.device
        total_dim = num_agents * hidden_dim

        # Flat tensor helper representation
        def flatten(z):
            return z.view(batch_size, -1)

        def unflatten(z_flat):
            return z_flat.view(batch_size, num_agents, hidden_dim)

        # Initialize
        x0 = psi_0
        x1 = self.func(x0, psi_0, adj_mask)
        f0 = x1 - x0
        
        # Norm function over batch
        def batch_norm(z):
            return torch.norm(flatten(z), p=2, dim=-1)

        res_norm = batch_norm(f0).mean().item()
        if res_norm < self.tol:
            return x1, res_norm, 0

        # Anderson History storage (lists of tensors, no in-place modification)
        X_hist = [flatten(x0)]
        F_hist = [flatten(f0)]

        x_prev = x1
        iter_count = 1

        for k in range(1, self.max_iter):
            # Evaluate function and residual
            x_curr = self.func(x_prev, psi_0, adj_mask)
            f_curr = x_curr - x_prev

            res = batch_norm(f_curr).mean().item()
            if res < self.tol or torch.isnan(f_curr).any():
                if torch.isnan(x_curr).any():
                    # Fallback if NaN is hit
                    break
                return x_curr, res, k

            # Append to history
            X_hist.append(flatten(x_prev))
            F_hist.append(flatten(f_curr))

            # Maintain history length m
            if len(X_hist) > self.m:
                X_hist.pop(0)
                F_hist.pop(0)

            curr_m = len(X_hist)
            
            # Solve least squares for each batch item
            x_next_flat_list = []

            for b in range(batch_size):
                if curr_m > 1:
                    # Construct D and d_x from list elements out-of-place
                    D_list = []
                    d_x_list = []
                    for i in range(1, curr_m):
                        D_list.append(F_hist[i][b] - F_hist[i-1][b])
                        d_x_list.append(X_hist[i][b] - X_hist[i-1][b])
                        
                    D = torch.stack(D_list, dim=-1)     # (total_dim, curr_m - 1)
                    d_x = torch.stack(d_x_list, dim=-1) # (total_dim, curr_m - 1)
                    f_b = F_hist[-1][b]                 # (total_dim,)

                    # Solve least squares in complex domain
                    try:
                        gamma, _, _, _ = torch.linalg.lstsq(D, f_b.unsqueeze(-1))
                        gamma = gamma.squeeze(-1)
                        # Compute new state
                        x_val = X_hist[-1][b] + f_b - torch.matmul(d_x + D, gamma)
                        next_val = (1.0 - self.beta) * (X_hist[-1][b] + f_b) + self.beta * x_val
                        x_next_flat_list.append(next_val)
                    except Exception:
                        # Fallback for this batch item if solver encounters singular matrices
                        x_next_flat_list.append((1.0 - self.beta) * X_hist[-1][b] + self.beta * (X_hist[-1][b] + f_b))
                else:
                    x_next_flat_list.append((1.0 - self.beta) * X_hist[-1][b] + self.beta * (X_hist[-1][b] + F_hist[-1][b]))

            # Stack to reconstruct the batch
            x_next_flat = torch.stack(x_next_flat_list, dim=0)
            x_prev = unflatten(x_next_flat)
            iter_count = k

        # Damped Picard Fallback if Anderson failed to converge or encountered numerical instability
        return self.solve_picard(psi_0, adj_mask)

    def solve_picard(self, psi_0: torch.Tensor, adj_mask: torch.Tensor = None) -> Tuple[torch.Tensor, float, int]:
        """
        Picard iteration with damping:
            Psi_next = (1 - damping) * Psi_curr + damping * F_theta(Psi_curr; G, X)
        Extremely stable and guaranteed to converge under contraction.
        """
        x_curr = psi_0
        for k in range(self.max_iter):
            x_next = self.func(x_curr, psi_0, adj_mask)
            # Damped update
            x_damped = (1.0 - self.damping) * x_curr + self.damping * x_next
            
            res = torch.norm(x_damped - x_curr).item()
            if res < self.tol or torch.isnan(x_damped).any():
                return x_damped, res, k
            x_curr = x_damped
            
        return x_curr, res, self.max_iter

    def forward(self, psi_0: torch.Tensor, adj_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            psi_0: Initial input injection state (B, N, D)
            adj_mask: Optional network adjacency mask (B, N, N)
        Returns:
            psi_star: Solved fixed-point complex state (B, N, D)
        """
        psi_star, res, iters = self.solve_anderson(psi_0, adj_mask)
        
        # Verify convergence and apply simple correction if needed
        if torch.isnan(psi_star).any():
            # If still NaN, fallback to zero state to prevent system explosion (수치 가드)
            psi_star = torch.zeros_like(psi_star)
            
        return psi_star
