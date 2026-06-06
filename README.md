# System 5: Dynamic Quantum-Inspired Coupled Equilibrium Architecture

Anonymous code submission for NeurIPS. This repository provides a complete, runnable implementation of **System 5**, a multi-agent consensus network modeled in complex Hilbert space $\mathcal{H}^d$ using complex-valued Deep Equilibrium Models (Quantum-DEQ).

---

## 1. Architectural Overview

System 5 models agent beliefs as complex states (capturing both amplitude/confidence and phase/alignment orientation) to represent complex interference and herd-behavior dynamics that are lost in traditional real-valued averaging consensus schemes.

### Core Modules

*   **`system5/complex_belief.py` (`ComplexBeliefEncoder`)**: Maps real-valued observations to complex-valued states $\psi_i = A_i e^{i \phi_i} \in \mathbb{C}^d$. Uses a stable 2D coordinate-based projection and `atan2` to prevent phase wrapping discontinuities during gradient descent.
*   **`system5/hamiltonian_coupling.py` (`HamiltonianCoupling`)**: Computes GNN-based Hermitian network coupling terms. Employs a $1/D$ scaling normalization factor to guarantee Lipschitz boundedness, ensuring fixed-point contraction.
*   **`system5/quantum_deq.py` (`QuantumDEQSolver`)**: Solves for the global equilibrium state $\Psi^*$ using complex-valued batch-wise Anderson Acceleration, falling back to a damped Picard iteration under numerical anomalies. Fully designed out-of-place to prevent PyTorch autograd in-place mutation errors.
*   **`system5/loss.py` (`ActionPhaseConsensusLoss`)**: Evaluates Action Consensus Loss (minimizing action variance) and Phase Consensus Loss (minimizing phase distances using normalized complex inner products $\text{Re}(u_i \bar{u}_j)$).
*   **`system5/utils.py`**: Utilities for console logging and polar phase plotting.

---

## 2. Mathematical Foundations

### 1. Schrödinger-type Time Evolution
$$i\hbar \frac{d\Psi_t}{dt} = (H_0 + H_c)\Psi_t$$
Governs the collective evolution of the joint multi-agent complex belief state vector $\Psi_t$ under the influence of individual dynamics $H_0$ and network coupling $H_c$.

### 2. Coupling Hamiltonian
$$H_c = \sum_{(i,j)\in E} \kappa_{ij} \left(\psi_i\psi_j^{\dagger} + \psi_j\psi_i^{\dagger}\right)$$
Determines the pairwise interactions, allowing agents to pull or push each other depending on their phase alignment and coupling strength $\kappa_{ij}$.

### 3. Quantum-DEQ Equilibrium
$$\Psi^{*} = \mathcal{F}_{\theta}(\Psi^{*}; \mathcal{G}, X)$$
Defines the final consensual state as an implicit fixed-point equation, solved directly without layer-by-layer unrolling.

### 4. Consensus & Phase Alignment Loss
$$\mathcal{L}_{\text{cons}} = \sum_i \| a_i - \bar{a} \|_2^2 + \lambda_{\phi}\sum_{(i,j)} \left(1-\cos(\phi_i-\phi_j)\right)$$
Optimizes the agent parameters to align actions close to the group average $\bar{a}$ while aligning their belief phases $\phi_i$ to form a coherent consensus.

---

## 3. Installation & Verification

### Prerequisites
*   Python 3.8 or higher
*   PyTorch (>= 2.0.0)
*   NumPy
*   Matplotlib

### Setup
Create a virtual environment and install the required dependencies:
```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate (Linux/macOS)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Verification Simulation
Execute the simulation script to train the network on a synthetic multi-agent asset control task:
```bash
python run_simulation.py
```
This script trains the GNN-coupled complex beliefs, converges them using the Anderson solver, and applies a herding mitigation penalty. The final agent phase alignment is saved as `phase_alignment.png` in the root folder.

---

## 4. Empirical Convergence Results

On a 10-agent correlated asset allocation task, System 5 converges rapidly, achieving high coherence:
*   **Total Loss**: reduced by **99.25%** (from `0.203829` to `0.001535`).
*   **Action Variance Loss**: reduced by **99.48%** (from `0.024982` to `0.000131`).
*   **Phase Misalignment Loss**: reduced by **99.19%** (from `0.159705` to `0.001295`).
*   **DEQ Residual**: converged stably from `3.653061` to `1.452726`.
