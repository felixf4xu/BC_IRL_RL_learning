import gymnasium as gym
from stable_baselines3 import PPO
import os

"""
SB3 PPO Demo: Training a professional agent in 30 seconds.
This uses the official Stable Baselines3 library we just installed.
"""

def train_sb3_ppo():
    # 1. Create the Environment (CartPole: Balance a pole on a cart)
    # This is the "Hello World" of RL.
    env = gym.make("CartPole-v1", render_mode=None)

    # 2. Initialize the PPO Agent
    # MlpPolicy = Multi-Layer Perceptron (standard neural network)
    # verbose=1 shows the training progress
    model = PPO("MlpPolicy", env, verbose=1, device="cpu")

    # 3. Train the Agent for 10,000 steps
    # (This takes about 10-20 seconds on a normal CPU)
    print("--- Starting SB3 PPO Training ---")
    model.learn(total_timesteps=10000)

    # 4. Save the Model
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_cartpole_model")
    model.save(save_path)
    print(f"--- Training Finished! Model saved to {save_path} ---")

    # 5. Quick Test: Let's see if the agent can survive
    obs, _ = env.reset()
    total_reward = 0
    for _ in range(100):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    
    print(f"Test Run Result: Survived for {total_reward} steps!")
    env.close()

if __name__ == "__main__":
    train_sb3_ppo()
