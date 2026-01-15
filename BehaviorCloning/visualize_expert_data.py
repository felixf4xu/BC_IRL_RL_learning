import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
from typing import Tuple
from matplotlib.lines import Line2D
from matplotlib.text import Text

def visualize():
    # 1. Load Data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    states = np.load(os.path.join(script_dir, "expert_states.npy"))
    trajs = np.load(os.path.join(script_dir, "expert_trajs.npy"))
    
    print(f"Loaded {len(states)} samples.")
    
    # 2. Static Visualization: Plot sample trajectories in Local Frame
    # -----------------------------------------------------------
    plt.figure(figsize=(10, 6))
    
    # Pick some samples: beginning, middle (near obstacle), and end
    sample_indices = [0, len(states)//2 - 100, len(states)//2, len(states)//2 + 100, len(states)-1]
    
    for idx in sample_indices:
        traj = trajs[idx].reshape(-1, 2) # [10, 2]
        plt.plot(traj[:, 0], traj[:, 1], marker='o', label=f'Sample {idx} (Obs Dist X: {states[idx, 3]:.1f}m)')
    
    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title("Expert Trajectories in Vehicle Local Frame\n(Planning how to move relative to current position)")
    plt.xlabel("Forward Distance (Local X) [m]")
    plt.ylabel("Lateral Position (Local Y) [m]")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(script_dir, "static_expert_trajs.png"))
    print(f"Static plot saved to {os.path.join(script_dir, 'static_expert_trajs.png')}")
    
    # 3. Animation: Approaching and Avoiding the Obstacle
    # -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Define range near the obstacle for better animation
    # The obstacle is at 100m, samples are from 0-200m
    start_anim = len(states)//4
    end_anim = 3 * len(states)//4
    
    line: Line2D
    obs_dot: Line2D
    line, = ax.plot([], [], 'b-o', linewidth=2, label='Planned Path')
    obs_dot, = ax.plot([], [], 'ro', markersize=10, label='Obstacle')
    text: Text = ax.text(0.05, 0.9, '', transform=ax.transAxes)
    
    def init() -> Tuple:
        ax.set_xlim(0, 60) # Looking 60m ahead in local frame
        ax.set_ylim(-5, 5) # Lateral range
        ax.set_xlabel("Local X (meters ahead)")
        ax.set_ylabel("Local Y (lateral)")
        ax.grid(True)
        ax.legend()
        return line, obs_dot, text

    def update(frame: int) -> Tuple:
        idx = start_anim + frame
        traj = trajs[idx].reshape(-1, 2)
        
        # Expert Trajectory
        line.set_data(traj[:, 0], traj[:, 1])
        
        # Obstacle relative position
        obs_x = states[idx, 3]
        obs_y = states[idx, 4]
        obs_dot.set_data([obs_x], [obs_y])
        
        # Update text info
        text.set_text(f"Dist to Obs: {obs_x:.1f}m | Target Lane Y: {states[idx, 2]}")
        
        return line, obs_dot, text

    print("Generating animation (this might take a few seconds)...")
    ani = animation.FuncAnimation(fig, update, frames=end_anim - start_anim, 
                                  init_func=init, blit=True, interval=50)
    
    # Save animation
    try:
        ani.save(os.path.join(script_dir, "expert_avoidance_anim.gif"), writer='pillows')
        print(f"Animation saved to {os.path.join(script_dir, 'expert_avoidance_anim.gif')}")
    except Exception as e:
        print(f"Could not save GIF (missing pillow?): {e}")
        plt.show() # Fallback to showing it

if __name__ == "__main__":
    visualize()
