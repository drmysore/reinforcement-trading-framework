# Reinforcement Trading Framework

State-of-the-art reinforcement learning framework for algorithmic trading and optimal execution. Implements advanced RL algorithms specifically designed for financial markets including market making, optimal execution, and portfolio optimization.

## Overview

This framework provides production-ready implementations of:
- Deep Q-Networks (DQN) for discrete action trading
- Proximal Policy Optimization (PPO) for continuous control
- Soft Actor-Critic (SAC) for sample-efficient learning
- Multi-Agent RL for market making
- Model-based RL with world models
- Hierarchical RL for multi-scale trading

## Key Features

### Trading Environments
- **OrderExecutionEnv**: Optimal execution with Almgren-Chriss dynamics
- **MarketMakingEnv**: Spread quoting with inventory management
- **PortfolioEnv**: Multi-asset allocation with transaction costs
- **LimitOrderBookEnv**: Full LOB simulation for HFT strategies

### RL Algorithms
- **DQN variants**: Double DQN, Dueling DQN, Rainbow
- **Policy Gradient**: A2C, PPO, TRPO
- **Actor-Critic**: SAC, TD3, DDPG
- **Multi-Agent**: MADDPG, QMIX for competitive markets
- **Model-Based**: Dreamer, MuZero adaptations

### Financial Features
- Realistic transaction cost modeling
- Market impact simulation
- Risk-adjusted reward functions (Sharpe, Sortino)
- Regime-aware training
- Transfer learning across assets

## Installation

```bash
pip install rl-trading-framework

# Development installation
git clone https://github.com/drmysore/reinforcement-trading-framework.git
cd reinforcement-trading-framework
pip install -e ".[dev]"
```

## Quick Start

```python
from rl_trading import PPOAgent, OrderExecutionEnv, Trainer

# Create environment
env = OrderExecutionEnv(
    initial_inventory=10000,
    time_horizon=30,  # minutes
    volatility=0.02,
    impact_coefficient=0.1
)

# Create agent
agent = PPOAgent(
    state_dim=env.observation_space.shape[0],
    action_dim=env.action_space.n,
    hidden_dims=[256, 256],
    learning_rate=3e-4
)

# Train
trainer = Trainer(agent, env)
trainer.train(
    total_timesteps=1_000_000,
    eval_freq=10_000,
    checkpoint_freq=50_000
)

# Evaluate
results = trainer.evaluate(n_episodes=100)
print(f"Average reward: {results['avg_reward']:.2f}")
print(f"Sharpe ratio: {results['sharpe']:.2f}")
print(f"Implementation shortfall: {results['impl_shortfall']:.2f} bps")
```

## Environments

### Order Execution Environment

```python
from rl_trading.environments import OrderExecutionEnv

env = OrderExecutionEnv(
    initial_inventory=10000,
    time_horizon=30,
    volatility=0.02,
    temporary_impact=0.01,
    permanent_impact=0.001,
    risk_aversion=1e-6
)

state = env.reset()
# State: [remaining_inventory, time_remaining, price, volatility, ...]

action = 0.1  # Trade 10% of remaining inventory
next_state, reward, done, info = env.step(action)
```

### Market Making Environment

```python
from rl_trading.environments import MarketMakingEnv

env = MarketMakingEnv(
    tick_size=0.01,
    max_inventory=1000,
    spread_penalty=0.001,
    inventory_penalty=0.0001
)

state = env.reset()
# State: [inventory, mid_price, spread, order_imbalance, ...]

# Action: [bid_offset, ask_offset, bid_size, ask_size]
action = [0.02, 0.02, 100, 100]
next_state, reward, done, info = env.step(action)
```

### Portfolio Environment

```python
from rl_trading.environments import PortfolioEnv

env = PortfolioEnv(
    n_assets=10,
    lookback_window=60,
    transaction_cost=0.001,
    max_weight=0.3
)

state = env.reset()
# State: [returns_history, current_weights, features]

action = np.array([0.1, 0.1, 0.1, ...])  # Target weights
next_state, reward, done, info = env.step(action)
```

## Agents

### PPO Agent

```python
from rl_trading.agents import PPOAgent

agent = PPOAgent(
    state_dim=20,
    action_dim=5,
    hidden_dims=[256, 256],
    learning_rate=3e-4,
    clip_ratio=0.2,
    entropy_coef=0.01,
    value_coef=0.5,
    gae_lambda=0.95
)

action, log_prob, value = agent.act(state)
agent.update(trajectories)
```

### SAC Agent

```python
from rl_trading.agents import SACAgent

agent = SACAgent(
    state_dim=20,
    action_dim=5,
    hidden_dims=[256, 256],
    learning_rate=3e-4,
    alpha=0.2,  # Temperature parameter
    auto_alpha=True,
    tau=0.005
)

action = agent.select_action(state)
agent.update(replay_buffer)
```

## Training

### Basic Training

```python
from rl_trading import Trainer

trainer = Trainer(
    agent=agent,
    env=env,
    eval_env=eval_env,
    log_dir="./logs"
)

trainer.train(
    total_timesteps=1_000_000,
    eval_freq=10_000,
    n_eval_episodes=10,
    checkpoint_freq=50_000
)
```

### Curriculum Learning

```python
from rl_trading.training import CurriculumTrainer

curriculum = [
    {"volatility": 0.01, "impact": 0.005},
    {"volatility": 0.02, "impact": 0.01},
    {"volatility": 0.03, "impact": 0.02}
]

trainer = CurriculumTrainer(agent, env_class, curriculum)
trainer.train(steps_per_stage=100_000)
```

## Performance Benchmarks

Evaluated on historical S&P 500 execution data:

| Algorithm | Impl Shortfall | Sharpe | Training Time |
|-----------|---------------|--------|---------------|
| TWAP | 12.3 bps | - | - |
| Almgren-Chriss | 8.7 bps | - | - |
| DQN | 7.2 bps | 1.8 | 2h |
| PPO | 6.4 bps | 2.1 | 3h |
| SAC | 5.8 bps | 2.3 | 4h |

## Architecture

```
rl_trading/
    agents/         # RL agent implementations
    environments/   # Trading environments
    networks/       # Neural network architectures
    utils/          # Utilities and helpers
```

## License

MIT License

## Author

Dr. Supreeth Mysore

## Citation

```bibtex
@software{mysore2024rl_trading,
  author = {Mysore, Supreeth},
  title = {Reinforcement Trading Framework},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/drmysore/reinforcement-trading-framework}
}
```

## References

- Almgren, R. & Chriss, N. (2001). "Optimal Execution of Portfolio Transactions"
- Nevmyvaka, Y., et al. (2006). "Reinforcement Learning for Optimized Trade Execution"
- Spooner, T., et al. (2018). "Market Making via Reinforcement Learning"
- Zhang, Z., et al. (2020). "Deep Reinforcement Learning for Trading"
