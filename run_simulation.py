import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

from system5.complex_belief import ComplexBeliefEncoder
from system5.quantum_deq import QuantumDEQFunction, QuantumDEQSolver
from system5.loss import ActionPhaseConsensusLoss
from system5.utils import print_simulation_status, plot_phase_alignment

class ActionDecoder(nn.Module):
    """
    ActionDecoder maps the complex equilibrium belief state Psi* into real-valued actions.
    It takes Re(Psi*) and Im(Psi*) and applies a linear mapping to produce actions.
    """
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.fc = nn.Linear(hidden_dim * 2, action_dim)

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        # Concatenate real and imaginary parts: (B, N, 2*D)
        psi_real = torch.cat([psi.real, psi.imag], dim=-1)
        return self.fc(psi_real)

def generate_synthetic_market_data(batch_size: int, num_agents: int, input_dim: int):
    """
    Generates synthetic observation inputs X representing multi-agent market feeds.
    Includes a global market factor (momentum) and individual agent local noises.
    """
    # Global factor (common trend)
    global_trend = torch.randn(batch_size, 1, input_dim)
    # Local agent observations
    local_noise = torch.randn(batch_size, num_agents, input_dim) * 0.4
    
    X = global_trend + local_noise
    return X

def main():
    print("=========================================================================")
    print("    System 5: Dynamic Quantum-Inspired Coupled Equilibrium Simulation    ")
    print("=========================================================================")

    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Simulation Hyperparameters
    batch_size = 8
    num_agents = 10
    input_dim = 4
    hidden_dim = 8
    action_dim = 2  # E.g., trading allocation weights for 2 correlated assets
    epochs = 40

    print(f"Configuring Multi-Agent Network:")
    print(f"  - Number of Agents  : {num_agents}")
    print(f"  - Input Dimension   : {input_dim}")
    print(f"  - Hidden Dimension  : {hidden_dim} (Complex Hilbert Space)")
    print(f"  - Action Dimension  : {action_dim} (Asset Allocations)")
    print(f"  - Training Epochs   : {epochs}")
    print("-------------------------------------------------------------------------")

    # 1. Instantiate System 5 Modules
    belief_encoder = ComplexBeliefEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
    deq_func = QuantumDEQFunction(hidden_dim=hidden_dim, num_agents=num_agents, learnable_kappa=True)
    deq_solver = QuantumDEQSolver(func=deq_func, max_iter=30, tol=1e-4, m=4, beta=0.4)
    action_decoder = ActionDecoder(hidden_dim=hidden_dim, action_dim=action_dim)

    # 2. Consensus Loss
    consensus_loss_fn = ActionPhaseConsensusLoss(lambda_phi=0.8)

    # 3. Optimizer (joint optimization of encoder, DEQ coupling weights, and decoder)
    optimizer = optim.Adam(
        list(belief_encoder.parameters()) + 
        list(deq_func.parameters()) + 
        list(action_decoder.parameters()), 
        lr=0.01
    )

    # 4. Generate Adjacency Graph Mask (excluding self-loops)
    # 1.0 represents connection, 0.0 represents no connection
    # We will simulate a fully connected agent communication topology
    adj_mask = torch.ones(batch_size, num_agents, num_agents) - torch.eye(num_agents).unsqueeze(0)

    # 5. Generate fixed synthetic dataset for training
    X = generate_synthetic_market_data(batch_size, num_agents, input_dim)

    # Training Loop
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # Step A: Encode raw real inputs into initial complex beliefs psi_0 (Hilbert space mapping)
        psi_0 = belief_encoder(X)  # (B, N, D) [complex64]

        # Step B: Solve for the Quantum-DEQ equilibrium state psi_star
        # Anderson acceleration converges the complex coupled states
        psi_star = deq_solver(psi_0, adj_mask)  # (B, N, D) [complex64]

        # Step C: Decode equilibrium states to real-world actions
        actions = action_decoder(psi_star)  # (B, N, action_dim) [real]

        # Step D: Compute combined Action Consensus and Phase Alignment Loss
        # We also add a small individual diversification penalty (preventing all-zero or extreme single asset allocation)
        loss_cons, loss_details = consensus_loss_fn(actions, psi_star, adj_mask)
        
        # Diversification regularization (penalize extreme herding behavior)
        # We want agents to spread their allocations instead of all dumping 100% into one asset
        mean_alloc = torch.mean(actions, dim=1)
        diversification_penalty = torch.mean((mean_alloc - 0.5) ** 2) * 1.5
        
        total_loss = loss_cons + diversification_penalty
        loss_details["loss_total"] = total_loss.item()

        # Step E: Backward propagation (Implicit Gradient propagation)
        total_loss.backward()
        optimizer.step()

        # Step F: Evaluate metrics for logging
        # Compute residual to check DEQ convergence
        psi_next = deq_func(psi_star, psi_0, adj_mask)
        residual = torch.norm(psi_next - psi_star).mean().item()
        
        # Compute standard deviation of phases to evaluate convergence consensus
        phases = torch.angle(psi_star).detach().cpu().numpy()
        phase_std = np.std(phases)

        # Print progress every 5 epochs
        if epoch == 1 or epoch % 5 == 0:
            print_simulation_status(epoch, loss_details, residual, phase_std)

    print("-------------------------------------------------------------------------")
    print("Training Completed Successfully!")
    
    # 6. Save a visualization plot of the final phase alignment
    output_plot_path = os.path.join(os.getcwd(), "phase_alignment.png")
    plot_phase_alignment(psi_star, output_plot_path, title=f"System 5 Phase Coherence (Epoch {epochs})")
    print(f"Saved Phase Alignment Visualization plot to: {output_plot_path}")
    print("=========================================================================")

if __name__ == "__main__":
    main()
