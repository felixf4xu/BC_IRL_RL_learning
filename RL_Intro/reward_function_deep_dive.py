import numpy as np
import matplotlib.pyplot as plt
import os

"""
STUDY NOTE: Anatomy of a Reward Function ("The Rules")
In Reinforcement Learning, "Rules" are not written as IF/THEN statements.
Instead, they are written as Mathematical Functions that return a "Score".

This script demonstrates 3 common types of rules used in Autonomous Driving.
"""

def safety_rule(y: float) -> float:
    """
    TYPE 1: The Step Function (Binary Safety)
    Goal: "Never go off the road."
    Logic: If you are outside the lane boundaries, you get a massive penalty.
    """
    LANE_LEFT_BOUNDARY = -1.0
    LANE_RIGHT_BOUNDARY = 4.5
    
    if y < LANE_LEFT_BOUNDARY or y > LANE_RIGHT_BOUNDARY:
        return -100.0  # Massive "Cliff" penalty
    return 0.0

def accuracy_rule(y: float, target_y: float) -> float:
    """
    TYPE 2: The Quadratic Function (Precision)
    Goal: "Stay in the center of the lane."
    Logic: Small errors are okay, but large errors are exponentially worse.
    Formula: -(error^2)
    """
    error = y - target_y
    return -(error ** 2) * 10.0  # Multiplier increases sensitivity

def comfort_rule(steering_angle: float) -> float:
    """
    TYPE 3: The Absolute/Linear Function (Efficiency/Comfort)
    Goal: "Don't steer too aggressively."
    Logic: Every bit of extra steering effort costs a constant amount.
    Formula: -|steering|
    """
    return -abs(steering_angle) * 5.0

def calculate_total_reward(y, target_y, steering, weights):
    """
    Industrial standard: Weighted Sum of Rules.
    Total = W1*R1 + W2*R2 + W3*R3
    """
    r_safety = safety_rule(y)
    r_accuracy = accuracy_rule(y, target_y)
    r_comfort = comfort_rule(steering)
    
    total = (weights['safety'] * r_safety + 
             weights['accuracy'] * r_accuracy + 
             weights['comfort'] * r_comfort)
    
    return total, (r_safety, r_accuracy, r_comfort)

def visualize_reward_landscapes():
    """
    Visualizing how these rules 'look' to the AI.
    """
    y_range = np.linspace(-2, 5.5, 100)
    target_y = 1.75 # Center of a lane
    
    # 1. Calculate Safety Landscape
    safety_scores = [safety_rule(y) for y in y_range]
    
    # 2. Calculate Accuracy Landscape
    accuracy_scores = [accuracy_rule(y, target_y) for y in y_range]
    
    # 3. Calculate Combined Landscape
    weights = {'safety': 1.0, 'accuracy': 1.0, 'comfort': 1.0}
    combined_scores = []
    for y in y_range:
        total, _ = calculate_total_reward(y, target_y, steering=0.0, weights=weights)
        combined_scores.append(total)

    # Plotting
    plt.figure(figsize=(12, 8))
    
    plt.subplot(3, 1, 1)
    plt.plot(y_range, safety_scores, color='red', linewidth=2)
    plt.title("Rule 1: Safety (The Cliff)")
    plt.ylabel("Reward")
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 1, 2)
    plt.plot(y_range, accuracy_scores, color='blue', linewidth=2)
    plt.axvline(x=target_y, color='green', linestyle='--', label='Lane Center')
    plt.title("Rule 2: Accuracy (The Parabola)")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 1, 3)
    plt.plot(y_range, combined_scores, color='purple', linewidth=3)
    plt.title("The Result: Combined Reward Landscape")
    plt.xlabel("Lateral Position (y)")
    plt.ylabel("Total Score")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reward_landscapes.png")
    plt.savefig(save_path)
    print(f"Reward visualization saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    print("--- Reward Function Deep Dive ---")
    
    # Scenario 1: Perfect Driving
    y, target, steer = 1.75, 1.75, 0.0
    weights = {'safety': 1.0, 'accuracy': 1.0, 'comfort': 1.0}
    reward, components = calculate_total_reward(y, target, steer, weights)
    print(f"\nPerfect Drive: Reward = {reward:.2f} (Safety: {components[0]}, Accuracy: {components[1]}, Comfort: {components[2]})")
    
    # Scenario 2: Aggressive Steering but Safe
    y, target, steer = 1.75, 1.75, 0.8
    reward, components = calculate_total_reward(y, target, steer, weights)
    print(f"Aggressive Steering: Reward = {reward:.2f} (Comfort penalty applied)")
    
    # Scenario 3: Off-road!
    y, target, steer = -1.5, 1.75, 0.0
    reward, components = calculate_total_reward(y, target, steer, weights)
    print(f"Off-road: Reward = {reward:.2f} (Safety 'Cliff' penalty applied)")

    # Generate visual guide
    visualize_reward_landscapes()
