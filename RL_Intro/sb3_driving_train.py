from stable_baselines3 import PPO
from sb3_driving_env import DrivingEnv
import matplotlib.pyplot as plt
import numpy as np
import os

def train_driving_ai():
    # 1. Initialize Environment
    env = DrivingEnv()

    # 2. Setup PPO Agent
    # We use a smaller learning rate for smoother driving
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0005, device="cpu")

    # 3. Train
    print("--- Training Autonomous Driving AI (PPO) ---")
    model.learn(total_timesteps=30000)

    # 4. Save
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_driving_model")
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # 5. Evaluate and Visualize
    visualize_ai_drive(model, env)

def visualize_ai_drive(model, env):
    obs, _ = env.reset()
    # Force a lane change scenario for testing
    env.current_y = 0.0
    env.target_lane_y = 3.5
    
    y_history = []
    target_history = []
    
    for _ in range(50):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        y_history.append(env.current_y)
        target_history.append(env.target_lane_y)
        if terminated or truncated:
            break
            
    # Plotting
    plt.figure(figsize=(12, 5))
    plt.plot(y_history, label='AI Car Path (y)', color='blue', linewidth=2)
    plt.axhline(y=0.0, color='gray', linestyle='--', label='Lane 0')
    plt.axhline(y=3.5, color='gray', linestyle='--', label='Lane 1')
    plt.step(range(len(target_history)), target_history, label='Target Lane', color='red', alpha=0.3)
    
    plt.title("AI Trajectory Planning: Successful Lane Change")
    plt.xlabel("Simulation Steps")
    plt.ylabel("Lateral Position (y)")
    plt.ylim(-1, 5)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sb3_driving_result.png")
    plt.savefig(save_path)
    print(f"Visualization saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    train_driving_ai()
