# rllearn

Repository and notes of learning reinforcement learning and stable-baseline 3.

## 1. Getting Started

### Notes

Currently, all notes will be kept in the `Readme File`.

### Codes

All my example codes are placed in their own folder in the `code` folder.

All codes should be running in a virtual environment. For me, I use `uv` to control and manage the virtual environment.

Also note that **if you want to use GPU** for your RL training and playing, make sure you have a supported **NVIDIA GPU, have NVIDIA driver and CUDA installed**. You can also check whether the driver identify your GPU correctly by running `nvidia-smi` in the terminal.

To run any code example in this repository, activate your python virtual environment, and run `main.py`. Or directly define the subproject and running mode as parameter:

```bash
# If you use uv to manage your venv
uv run main.py -e <Example Folder Name> -m <Running Mode (train / play / human)>
# Or longer version
uv run main.py --example <Example Folder Name> --mode <Running Mode (train / play / human)>
```

Note that you need to **train the model before run the model**.

## 2. Basic Knowledge about Reinforcement Learning and Stable Baselines 3

### PyTorch

### Gymnasium

### Stable Baselines 3 (SB3)

## 3. Stable Baselines 3 and SB3 Contrib

Stable Baselines 3 is a library for reinforcement learning that provides a set of stable and efficient algorithms for training agents. SB3 Contrib is a repository that contains a collection of contributions to SB3, which are mainly experimental RL code and latest algorithms.

To conclude, They provides a framework for reinforcement learning, thus making it easier to use RL in practice without dealing with too much details.

### 3.1 Basic Structure of A RL Project with SB3

To construct, train and run a RL model for certain task, a basic general structure is as follows:

1. A **Environment** Definition
2. A **Model** Definition
3. A **Training** Process
4. **Save \& Load** Model
5. **Running** \\ Evaluating Model

So for example, following code will train a PPO model to move the agent to 0 position on a 1D Axis:

```python
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# 1. Environment Definition
class LineEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # 2 discrete actions: 0=Left, 1=Right
        self.action_space = gym.spaces.Discrete(2)
        # 1D Axis from -10 to 10
        self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(1,), dtype=np.float32)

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

# Initialize Environment
env = LineEnv()

# 2. Model Definition
model = PPO("MlpPolicy", env, verbose=0)

# 3. Training Process
model.learn(total_timesteps=5000)

# 4. Save & Load Model
model.save("ppo_line_agent")
model = PPO.load("ppo_line_agent", env=env)

# 5. Running / Evaluating Model
obs, info = env.reset()
for i in range(20):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

For more detailed code and can directly run with, please refer to [*1D_Axis_Runner*](./code/1D_Axis_Runner/).

## 4. Reinforcement Learning Algorithms

## 5. References

1. [Stable Baselines 3 Repository](https://github.com/DLR-RM/stable-baselines3)
2. [Stable Baselines 3 Document](https://stable-baselines3.readthedocs.io/en/master/)
3. [SB3 Contrib Repository](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
4. [Gymnasium Repository](https://github.com/Farama-Foundation/Gymnasium)
5. [Gymnasium Document](https://gymnasium.farama.org/)
