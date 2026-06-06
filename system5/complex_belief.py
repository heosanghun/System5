import torch
import torch.nn as nn
import numpy as np

class ComplexBeliefEncoder(nn.Module):
    """
    ComplexBeliefEncoder maps real-valued observation inputs x_i into a complex-valued Hilbert space H^d.
    Each agent's belief is represented as a complex state vector:
        ψ_i = A_i * e^{i * φ_i} = A_i * (cos(φ_i) + i * sin(φ_i))
    where:
        - A_i is the belief amplitude (representing confidence or magnitude).
        - φ_i is the belief phase (representing alignment, bias, or orientation).
    """
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Shared representation layers
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

        # Amplitude head (must be non-negative)
        self.amplitude_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus()
        )

        # Phase head (outputs 2D vectors for stable atan2 mapping to avoid phase wrapping jumps)
        self.phase_head = nn.Linear(hidden_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Real-valued tensor of shape (batch_size, num_agents, input_dim)
        Returns:
            psi: Complex-valued tensor of shape (batch_size, num_agents, hidden_dim)
                 with dtype torch.complex64
        """
        batch_size, num_agents, _ = x.shape
        
        # Shared features
        h = self.shared(x)  # (batch_size, num_agents, hidden_dim)

        # Compute amplitude (magnitude)
        amp = self.amplitude_head(h)  # (batch_size, num_agents, hidden_dim)

        # Compute phase using atan2 on 2D coordinates for numerical stability
        phase_raw = self.phase_head(h).view(batch_size, num_agents, self.hidden_dim, 2)
        y = phase_raw[..., 0]
        x_coord = phase_raw[..., 1]
        
        # phi is in range [-pi, pi]
        phi = torch.atan2(y, x_coord)  # (batch_size, num_agents, hidden_dim)

        # Construct complex belief: psi = amp * (cos(phi) + i * sin(phi))
        real_part = amp * torch.cos(phi)
        imag_part = amp * torch.sin(phi)

        psi = torch.complex(real_part, imag_part)
        return psi

    @staticmethod
    def get_amplitude(psi: torch.Tensor) -> torch.Tensor:
        """Helper to extract amplitude from complex belief state."""
        return torch.abs(psi)

    @staticmethod
    def get_phase(psi: torch.Tensor) -> torch.Tensor:
        """Helper to extract phase angle in radians [-pi, pi] from complex belief state."""
        return torch.angle(psi)
