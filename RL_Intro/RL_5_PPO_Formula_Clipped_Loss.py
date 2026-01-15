import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os

"""
STUDY NOTE: PPO Clipped Objective Formula Explained
Formula: L_CLIP = min( ratio * Advantage, clip(ratio, 1-eps, 1+eps) * Advantage )

WHAT IS A POLICY (π)?
In Reinforcement Learning, a 'Policy' is the strategy the agent uses to decide what to do.
It is a mapping from States (what the agent sees) to Actions (what the agent does).
- Stochastic Policy: π(a|s) = Probability of taking action 'a' given state 's'.
- Goal of RL: Find the optimal policy π* that maximizes the total reward.

This script breaks down the most important math formula in modern RL.
"""

def ppo_clipped_loss_demo(prob_new, prob_old, advantage, epsilon=0.2):
    """
    Python implementation of the PPO L^CLIP formula.
    """
    # 1. Calculate Ratio: r_t(theta)
    # How much more/less likely is the action under the NEW policy vs OLD?
    ratio = prob_new / prob_old
    
    # 2. Part A: Standard Policy Gradient (unclipped)
    surrogate_1 = ratio * advantage
    
    # 3. Part B: Clipped Policy Gradient
    # We restrict the ratio to be between [1-eps, 1+eps]
    # This is the "Seatbelt" that prevents the policy from changing too much.
    ratio_clipped = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)
    surrogate_2 = ratio_clipped * advantage
    
    # 4. Final L^CLIP: The "Pessimistic" minimum
    # We take the minimum of the two to be safe.
    loss_clipped = torch.min(surrogate_1, surrogate_2)
    
    return loss_clipped, surrogate_1, surrogate_2

def visualize_ppo_clipping():
    """
    Plots the L^CLIP function to show why it works.
    """
    # Create a range of possible probability ratios (from 0.5 to 1.5)
    ratios = torch.linspace(0.5, 1.5, 100)
    epsilon = 0.2
    
    # CASE 1: Positive Advantage (Action was better than average)
    adv_pos = 1.0
    surr1_pos = ratios * adv_pos
    surr2_pos = torch.clamp(ratios, 1-epsilon, 1+epsilon) * adv_pos
    loss_pos = torch.min(surr1_pos, surr2_pos)
    
    # CASE 2: Negative Advantage (Action was worse than average)
    adv_neg = -1.0
    surr1_neg = ratios * adv_neg
    surr2_neg = torch.clamp(ratios, 1-epsilon, 1+epsilon) * adv_neg
    loss_neg = torch.min(surr1_neg, surr2_neg)

    # Plotting
    plt.figure(figsize=(12, 5))
    
    # Plot Positive Advantage
    plt.subplot(1, 2, 1)
    plt.plot(ratios.numpy(), surr1_pos.numpy(), '--', label='Unclipped (Ratio * A)', color='gray')
    plt.plot(ratios.numpy(), loss_pos.numpy(), label='PPO Clipped Loss', color='green', linewidth=3)
    plt.axvline(x=1.0, color='black', linestyle=':', label='Old Policy (Ratio=1)')
    plt.fill_between(ratios.numpy(), 1-epsilon, 1+epsilon, color='green', alpha=0.1, label='Safe Zone')
    plt.title("Positive Advantage (A > 0)\n'Do more of this, but not too much'")
    plt.xlabel("Probability Ratio (New / Old)")
    plt.ylabel("Loss / Objective")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot Negative Advantage
    plt.subplot(1, 2, 2)
    plt.plot(ratios.numpy(), surr1_neg.numpy(), '--', label='Unclipped (Ratio * A)', color='gray')
    plt.plot(ratios.numpy(), loss_neg.numpy(), label='PPO Clipped Loss', color='red', linewidth=3)
    plt.axvline(x=1.0, color='black', linestyle=':', label='Old Policy (Ratio=1)')
    plt.fill_between(ratios.numpy(), 1-epsilon, 1+epsilon, color='red', alpha=0.1, label='Safe Zone')
    plt.title("Negative Advantage (A < 0)\n'Do less of this, but stop decreasing early'")
    plt.xlabel("Probability Ratio (New / Old)")
    plt.ylabel("Loss / Objective")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_formula_visualized.png")
    plt.savefig(save_path)
    print(f"PPO Formula visualization saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    print("--- PPO Formula Breakdown ---")
    
    # Example values
    p_old = torch.tensor([0.5])  # Old policy thought action had 50% prob
    p_new = torch.tensor([0.6])  # New policy thinks action has 60% prob
    adv = torch.tensor([2.0])    # This action was much better than expected
    
    loss, s1, s2 = ppo_clipped_loss_demo(p_new, p_old, adv)
    
    print(f"\nInputs:")
    print(f"  Ratio (New/Old): {p_new.item()/p_old.item():.2f}")
    print(f"  Advantage: {adv.item():.2f}")
    print(f"\nResults:")
    print(f"  Unclipped Objective: {s1.item():.2f}")
    print(f"  Clipped Objective:   {s2.item():.2f}")
    print(f"  Final PPO Loss:      {loss.item():.2f} (Pessimistic Min)")
    
    visualize_ppo_clipping()
