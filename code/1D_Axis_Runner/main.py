import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# Resolve the directory of this script so we can save/load the model locally inside this folder
SCRIPT_DIR = Path(__file__).parent
MODEL_PATH = SCRIPT_DIR / "ppo_line_agent"


class LineEnv(gym.Env):
    def __init__(self):
        super().__init__()
        
        # 2 discrete actions: 0=Left, 1=Right
        self.action_space = gym.spaces.Discrete(2)
        
        # 1D Axis from -10 to 10
        self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(1,), dtype=np.float32)
        self.agent_pos = 0

    def step(self, action):
        # Apply action
        if action == 0:
            self.agent_pos -= 1
        elif action == 1:
            self.agent_pos += 1
            
        # Bound the position
        self.agent_pos = np.clip(self.agent_pos, -10, 10)
        
        # Check if target is reached
        terminated = bool(self.agent_pos == 0)
        
        # Calculate reward: small penalty for each step, reward for reaching goal
        reward = 1.0 if terminated else -0.1
        
        return np.array([self.agent_pos], dtype=np.float32), reward, terminated, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random start position from -10 to 10 inclusive
        self.agent_pos = self.np_random.integers(-10, 11)
        return np.array([self.agent_pos], dtype=np.float32), {}
        
    def render(self):
        # 1D Axis from -10 to 10
        line = ['.'] * 21
        line[10] = 'T'  # Target is always at 0 (index 10)
        
        agent_idx = int(self.agent_pos + 10)
        if agent_idx == 10:
            line[agent_idx] = 'X'  # Agent reached target
        else:
            line[agent_idx] = 'A'  # Agent's current position
            
        print(f"Axis: [{''.join(line)}] Pos: {self.agent_pos}")


def train():
    env = LineEnv()
    model = PPO("MlpPolicy", env, verbose=1)
    print("Training model...")
    model.learn(total_timesteps=5000)
    model.save(MODEL_PATH)
    print(f"Model successfully saved to {MODEL_PATH}.zip")


def play():
    env = LineEnv()
    if not Path(f"{MODEL_PATH}.zip").exists():
        print("Error: Trained model not found! Please run in 'train' mode first.")
        return

    model = PPO.load(MODEL_PATH, env=env)
    obs, _info = env.reset()
    
    print("Starting AI play...")
    env.render()
    for i in range(20):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _info = env.step(action)
        env.render()
        time.sleep(0.5)  # Add a slight delay to make the AI's moves visible
        if terminated or truncated:
            print("Goal reached by AI!")
            break


def human():
    env = LineEnv()
    obs, _info = env.reset()
    
    print("Starting human play...")
    print("Controls: 'a' for Left, 'd' for Right, 'q' to Quit.")
    env.render()
    
    while True:
        user_input = input("Your move (a/d/q): ").strip().lower()
        if user_input == 'q':
            print("Quitting human play.")
            break
        elif user_input in ['a', 'd']:
            action = 0 if user_input == 'a' else 1
            obs, reward, terminated, truncated, _info = env.step(action)
            env.render()
            
            if terminated or truncated:
                print("Goal reached! You win!")
                break
        else:
            print("Invalid input. Please use 'a', 'd', or 'q'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1D Axis Runner Example")
    parser.add_argument("--mode", type=str, choices=["train", "play", "human"], required=True, help="Mode to execute.")
    args = parser.parse_args()

    if args.mode == "train":
        train()
    elif args.mode == "play":
        play()
    elif args.mode == "human":
        human()