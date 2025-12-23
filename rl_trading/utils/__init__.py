"""
Reinforcement Trading - Utilities

Training utilities, replay buffers, and helpers.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Tuple, Union
from collections import deque
import numpy as np
import torch


class ReplayBuffer:
    """Experience replay buffer for off-policy learning."""

    def __init__(self, capacity: int = 1_000_000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: Union[int, np.ndarray],
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """Add transition to buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample batch of transitions."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states, actions, rewards, next_states, dones = zip(*batch)

        return {
            "states": np.array(states),
            "actions": np.array(actions),
            "rewards": np.array(rewards),
            "next_states": np.array(next_states),
            "dones": np.array(dones, dtype=np.float32)
        }

    def __len__(self) -> int:
        return len(self.buffer)


class RolloutBuffer:
    """Rollout buffer for on-policy learning."""

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        log_prob: float,
        value: float,
        done: bool
    ) -> None:
        """Add transition to buffer."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ) -> Dict[str, np.ndarray]:
        """Compute returns and GAE advantages."""
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones + [False])

        advantages = np.zeros_like(rewards)
        last_gae = 0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae

        returns = advantages + values[:-1]

        return {
            "states": np.array(self.states),
            "actions": np.array(self.actions),
            "log_probs": np.array(self.log_probs),
            "returns": returns,
            "advantages": advantages
        }

    def clear(self) -> None:
        """Clear buffer."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()


class Trainer:
    """Training loop manager."""

    def __init__(
        self,
        agent,
        env,
        eval_env=None,
        log_dir: str = "./logs"
    ):
        self.agent = agent
        self.env = env
        self.eval_env = eval_env or env
        self.log_dir = log_dir

        self.replay_buffer = ReplayBuffer()
        self.rollout_buffer = RolloutBuffer()

        self.total_steps = 0
        self.episode_rewards = []

    def train(
        self,
        total_timesteps: int,
        eval_freq: int = 10_000,
        n_eval_episodes: int = 10,
        checkpoint_freq: int = 50_000,
        batch_size: int = 256,
        learning_starts: int = 1000
    ) -> Dict[str, List[float]]:
        """Train agent.

        Args:
            total_timesteps: Total training steps
            eval_freq: Evaluation frequency
            n_eval_episodes: Episodes per evaluation
            checkpoint_freq: Checkpoint save frequency
            batch_size: Training batch size
            learning_starts: Steps before training starts

        Returns:
            Training metrics
        """
        metrics = {"rewards": [], "losses": [], "eval_rewards": []}

        state = self.env.reset()
        episode_reward = 0

        for step in range(total_timesteps):
            if hasattr(self.agent, "select_action"):
                action = self.agent.select_action(state)
            else:
                action = self.agent.act(state)

            next_state, reward, done, info = self.env.step(action)

            self.replay_buffer.push(state, action, reward, next_state, done)

            episode_reward += reward
            state = next_state

            if done:
                metrics["rewards"].append(episode_reward)
                self.episode_rewards.append(episode_reward)
                episode_reward = 0
                state = self.env.reset()

            if len(self.replay_buffer) > learning_starts:
                batch = self.replay_buffer.sample(batch_size)
                loss_info = self.agent.update(batch)
                metrics["losses"].append(loss_info.get("loss", 0))

            if step % eval_freq == 0 and step > 0:
                eval_results = self.evaluate(n_eval_episodes)
                metrics["eval_rewards"].append(eval_results["avg_reward"])
                print(f"Step {step}: Avg reward = {eval_results['avg_reward']:.2f}")

            self.total_steps += 1

        return metrics

    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate agent.

        Args:
            n_episodes: Number of evaluation episodes

        Returns:
            Evaluation metrics
        """
        rewards = []
        impl_shortfalls = []

        for _ in range(n_episodes):
            state = self.eval_env.reset()
            episode_reward = 0
            done = False

            while not done:
                if hasattr(self.agent, "select_action"):
                    action = self.agent.select_action(state, evaluate=True)
                else:
                    action = self.agent.act(state, training=False) if hasattr(self.agent.act, "__code__") and "training" in self.agent.act.__code__.co_varnames else self.agent.act(state)

                state, reward, done, info = self.eval_env.step(action)
                episode_reward += reward

            rewards.append(episode_reward)
            if "impl_shortfall" in info:
                impl_shortfalls.append(info["impl_shortfall"])

        avg_reward = np.mean(rewards)
        std_reward = np.std(rewards)

        returns = np.diff(rewards) / (np.abs(rewards[:-1]) + 1e-8) if len(rewards) > 1 else [0]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)

        return {
            "avg_reward": avg_reward,
            "std_reward": std_reward,
            "sharpe": sharpe,
            "impl_shortfall": np.mean(impl_shortfalls) if impl_shortfalls else 0
        }


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


__all__ = [
    "ReplayBuffer",
    "RolloutBuffer",
    "Trainer",
    "set_seed"
]
