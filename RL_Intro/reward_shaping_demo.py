import numpy as np
import matplotlib.pyplot as plt
import os

"""
RL Intro: Reward Shaping Demo
Concept: How do we tell the AI what is 'Good' and 'Bad'?
1. Sparse Reward: "You only get +1 if you are perfect at the end, otherwise 0." (Very hard to learn)
2. Shaped Reward: "You get points for every meter you stay in the lane." (Much easier to learn)
"""

def calculate_sparse_reward(y_position: float) -> float:
    # Only rewards if the car is exactly in the center at the end
    if abs(y_position) < 0.2:
        return 1.0
    return 0.0

def calculate_shaped_reward(y_position: float) -> float:
    # Rewards the car for being close to the center (Continuous feedback)
    # y=0 is perfect (+1.0), y=2.0 is bad (0.0)
    reward = 1.0 - abs(y_position) / 2.0
    return max(0.0, reward)

def visualize_reward_shapes() -> None:
    y_range = np.linspace(-3.0, 3.0, 100)
    sparse_rewards = [calculate_sparse_reward(y) for y in y_range]
    shaped_rewards = [calculate_shaped_reward(y) for y in y_range]

    plt.figure(figsize=(10, 5))
    plt.plot(y_range, sparse_rewards, label='Sparse Reward (Hard)', color='red', linestyle='--')
    plt.plot(y_range, shaped_rewards, label='Shaped Reward (Easy)', color='green', linewidth=2)
    
    plt.title("Reward Shaping: How to Guide the AI's Brain")
    plt.xlabel("Lateral Position (y)")
    plt.ylabel("Reward (+ points)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Save the visualization
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reward_shaping_comparison.png")
    plt.savefig(save_path)
    print(f"Visualization saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    visualize_reward_shapes()
    
    print("\n--- Why Reward Shaping Matters ---")
    print("Imagine a blind person trying to find a treasure in a field.")
    print("1. Sparse: You only say 'Found it!' when they touch the box. (They might wander forever)")
    print("2. Shaped: You say 'Warmer' or 'Colder' with every step. (They find it instantly)")
    print("In RL, 'Warmer/Colder' is Reward Shaping.")
