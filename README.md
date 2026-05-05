# rllearn

Repository and notes of learning reinforcement learning and stable-baseline 3.

## 1. Getting Started

### 1.1 Notes

Currently, all notes will be kept in the `Readme File`.

### 1.2 Codes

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

### 2.1 PyTorch \& NumPy

PyTorch is one of the most popular machine learning computation engine. You can easily define your own neural network structure with it, and it will handle all complex process of the network for you.

As neural network is generally dealing with high dimension vectors, or in other word, matrix calculation, NumPy is frequently seen with PyTorch. It is a package to provide more efficient array and matrix calculation.

### 2.2 Gymnasium

Gymnasium is a standard interface for reinforcement learning environments, which means you can customise your own training scenario by defining your own basing on `gym.Env` with `step` and `reset` function.

### 2.3 Stable Baselines 3 (SB3)

## 3. Stable Baselines 3 and SB3 Contrib

Stable Baselines 3 is a library for reinforcement learning that provides a set of stable and efficient algorithms for training agents. RL with SB3 can start easily and without coding complex RL algorithms.

SB3 Contrib is a repository that contains a collection of contributions to SB3, which are mainly experimental RL code and latest algorithms.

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

#### 3.1.1 Environment

In short, the environment is a wraped world that the RL agent will feel and interact with. Basing on `gym.Env`, you need to define the following factors:

- **Action Space** (`action_space`): What can your RL agent do
- **Observation Space** (`observation_space`): What can your RL agent see
- **Step** function (`step()`): Apply action and update the environment
- **Reset** function (`reset()`): How to initialise and reset the environment every turn

Optionally, you can also define these:
- **Render** (`Render()`): Render the environment to visualise the vision of agent.
- **Close Environment** (`close()`): Would be necessary if using external software
- **Metadata** (`metadata`): Metadata of the environment
- **Environment Spec** (`spec`): Includes information used to initialise the environment with `gym.make`
- **Random Generator** (`np_random`): Usually will be automatically set


##### Space Definition

There are multiple types of spaces that can be used to define action and observation spaces.

These are basic spaces:

> **Discrete**
> 
> `class gymnasium.spaces.Discrete(n: int | integer[Any], seed: int | Generator | None = None, start: int | integer[Any] = 0, dtype: str | type[integer[Any]] = np.int64)`
> 
> Only one discrete value.
> 
> - n: number of elements of space
> - start: the minimal value among elements
> - dtype: type of space (e.g. `int` `np.int64` `np.int32` `np.uint8`)
> - seed: (optional) can use this parameter to set seed for RING sampled from `Dict` space
> 
> **MultiBinary**
> 
> `class gymnasium.spaces.MultiBinary(n: ndarray[tuple[Any, ...], dtype[integer[Any]]] | Sequence[int] | int, seed: int | Generator | None = None)`
>
> Single or multiple binary values.
>
> - n: shape of the space
> - seed: (optional) can use this parameter to set seed for RING sampled from space
>
> **Box**
> 
> `class gymnasium.spaces.Box(low: SupportsFloat | ndarray[tuple[Any, ...], dtype[Any]], high: SupportsFloat | ndarray[tuple, ...], dtype[Any]], shape: Sequence[int] | None = None, dtype: type[floating[Any]] | type[integer[Any]] = np.float32, seed: int | Generator | None = None)`
> 
> A series of continuous (and discrete) vectors or matrix
> Usually used for observation and images
> 
> - low: down limit of space
> - high: upper limit of space
> - shape: can be inferred from low and high array
> - dtype: type of data in the space
> - seed: (optional) seed for random generator
> 
> **Multiple Discrete**
> 
> `class gymnasium.spaces.MultiDiscrete(nvec: ndarray[tuple[Any, ...], dtype[integer[Any]]] | list[int], dtype: str | type[integer[Any]] = np.int64, seed: int | Generator | None = None, start: ndarray[tuple[Any, ...], dtype[integer[Any]]] | list[int] | None = None)`
> 
> Multiple discrete values on multiple axis.
> Usually used for controller action.
> 
> - nvec: counting vector for each axis
> - dtype: type of space, should be certain type of integer
> - seed: (optional) can use this parameter to set seed for RING sampled from `Dict` space
> - start: (optional) minimal value of each axis
> 
> **Text**
> 
> `class gymnasium.spaces.Text(max_length: int, *, min_length: int = 1, charset: frozenset[str] | str = alphanumeric, seed: int | Generator | None = None)`
> 
> Text string
> To pass information, task detail, etc.
> 
> - min_length: minimal length of text (characters)
> - max_length: maximum length of text (characters)
> - charset: character set, English characters and numbers by default
> - seed: seed for random generator

These are more advanced spaces:

> **Dictionary**
> 
> `class gymnasium.spaces.Dict(spaces: None | dict[str, Space] | Sequence[tuple[str, Space]] = None, seed: dict | int | Generator | None = None, **spaces_kwargs: Space)`
> 
> Dictonary of keys and subspace
> For non ordinary space with fixed amount
>
> - spaces: dictionary of space
> - seed: (optional) can use this parameter to set seed for RING sampled from `Dict` space
> - spaces_kwargs: provide space as keyword if `space` is `None`
> 
> **Tuple**
>
> `class gymnasium.spaces.Tuple(spaces: Iterable[Space[Any]], seed: int | Sequence[int] | Generator | None = None)`
> 
> Tuple of subspaces
> For ordinary space with fixed amount
>
> - spaces: spaces participate the tuple
> - seed: (optional) can use this parameter to set seed for PRING sampled from space, making sampling repeatable
>
> **Sequence**
>
> `class gymnasium.spaces.Sequence(space: Space[Any], seed: int | Generator | None = None, stack: bool = False)`
>
> Single subspace with variable instances
> For solid space, or choosing variable amount of actions
>
> - space
> - stack: if is `True`, sample will be stacked
> - seed: (optional) can use this parameter to set seed for RING sampled from space, making sampling repeatable
>
> **Graph**
> 
> Action or Observation basing on graph
> 
> **One Of Possible Subspace**
> 
> Optional action space, so action can be one of N possible action space

##### wrapper

wrapper is a tool to adjust an existing environment without directly changing their original codes. Some environments might already a wrapper.

You can get the environment under the *first* layer of wrapper via `gymnasium.Wrapper.env`. Ultimately, you can get the very original environment without any wrapper via `gymnasium.Wrapper.unwrapped`.

You might expect to apply a wrapper for one or more of following reasons:

- Transform before applying action to base environment
- Transform observation received from base environment
- Transform reward received from base environment

All these requirements can be fulfilled by properly applying your own wrapper basing on `gymnasium.ActionWrapper`, `gymnasium.ObservationWrapper` and `gymnasium.RewardWrapper`. For more complex task, consider `gymnasium.Wrapper` class.

##### Vectorisation

Vectorisation allows you to run multiple environment parallelly to accelerate your training.

A simple approach is to call the `make_vec_env(env, num_envs, seed)`. For more detailed management, you can also manually warp your environment in one thread (`DummyVecEnv`) or in multiple threads (`SubprocVecEnv`). The former is more simple and suitable for simple environment, while the latter will make better use of multiple cores, but have complex inter-thread communication and memory cost.

##### Step

`Env.step(action: ActType) → tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]`

Step function is the function where receive agent's action, update the environment and calculate reward.

Parameters:

- action: Predicted action from RL model

Returns:

- observation: New observation of the updated environment
- reward: Reward after input action
- terminated: Whether the game is done
- truncated: Whether the game is truncated (e.g. exceed the time or step limit)
- info: Additional information

##### Reset

`Env.reset(*, seed: int | None = None, options: dict[str, Any] | None = None) → tuple[ObsType, dict[str, Any]]`

Reset function will be called to initialise and reset the environment when the game is done, and return initial observation and information.

Parameters:

- seed: (Optional) random generator seed
- options: (Optional) additional information for environment reset

Returns:

- observation: Initial observation
- info: Additional information

#### 3.1.2 Model

As SB3 and SB3 Contrib already provides a great variety of RL algorithms, defining basic models are quite easy.

## 4. Reinforcement Learning Algorithms

## 5. References

1. [Stable Baselines 3 Repository](https://github.com/DLR-RM/stable-baselines3)
2. [Stable Baselines 3 Document](https://stable-baselines3.readthedocs.io/en/master/)
3. [SB3 Contrib Repository](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
4. [Gymnasium Repository](https://github.com/Farama-Foundation/Gymnasium)
5. [Gymnasium Document](https://gymnasium.farama.org/)
