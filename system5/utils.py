import torch
import numpy as np
import matplotlib.pyplot as plt
import os

def print_simulation_status(step: int, loss_dict: dict, mean_res: float, phase_std: float):
    """
    Prints simulation progress with premium formatting.
    """
    print(f"┌─ Step {step:03d} ────────────────────────────────────────────────────────┐")
    print(f"│  Total Loss      : {loss_dict['loss_total']:.6f}")
    print(f"│  Action Loss     : {loss_dict['loss_action']:.6f}")
    print(f"│  Phase Loss      : {loss_dict['loss_phase']:.6f}")
    print(f"│  DEQ Residual    : {mean_res:.6e}")
    print(f"│  Phase Std Dev   : {phase_std:.4f} rad")
    print(f"└────────────────────────────────────────────────────────────────────────┘")

def plot_phase_alignment(psi: torch.Tensor, save_path: str, title: str = "Agent Phase Alignment"):
    """
    Generates a polar plot showing the phase alignment of agents on the complex unit circle.
    Saves the figure to save_path.
    
    Args:
        psi: Complex tensor of shape (num_agents, hidden_dim) or (batch_size, num_agents, hidden_dim)
        save_path: File path to save the generated image
        title: Title of the plot
    """
    # Detach and convert to numpy
    if len(psi.shape) == 3:
        # Take the first batch element
        psi = psi[0]
        
    psi_np = psi.detach().cpu().numpy()
    
    # Extract magnitude and angle
    amplitudes = np.abs(psi_np)
    phases = np.angle(psi_np)  # in radians [-pi, pi]
    
    num_agents, hidden_dim = psi_np.shape
    
    # Setup polar plot
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, polar=True)
    
    # We will plot the first few hidden dimensions
    dims_to_plot = min(hidden_dim, 3)
    colors = plt.cm.rainbow(np.linspace(0, 1, num_agents))
    
    for i in range(num_agents):
        for d in range(dims_to_plot):
            # Draw an arrow (vector) for each agent in polar coordinates
            # Polar plot takes: theta, r
            r = amplitudes[i, d]
            theta = phases[i, d]
            
            # Normalize r for visualization
            r_vis = r / (np.max(amplitudes) + 1e-9)
            
            # Plot vector
            ax.annotate("",
                        xy=(theta, r_vis),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=colors[i], lw=1.5, alpha=0.7))
            
            # Add a dot at the tip
            ax.plot(theta, r_vis, 'o', color=colors[i], markersize=5)
            
    # Draw reference circle
    r_ref = np.linspace(0, 2*np.pi, 100)
    ax.plot(r_ref, np.ones_like(r_ref), '--', color='gray', alpha=0.5, label='Unit Boundary')
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    
    # Add dummy custom legend for agents
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i], label=f'Agent {i:02d}') for i in range(num_agents)]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1))
    
    # Save directory check
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
