"""
Reinforcement Trading - RL Agents

Deep reinforcement learning agents for trading.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Tuple, Union
from abc import ABC, abstractmethod
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


class BaseAgent(ABC):
    """Abstract base class for RL agents."""

    def __init__(self, state_dim: int, action_dim: int, device: str = "cuda"):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    @abstractmethod
    def act(self, state: np.ndarray) -> Union[int, np.ndarray]:
        """Select action given state."""
        pass

    @abstractmethod
    def update(self, *args, **kwargs) -> Dict[str, float]:
        """Update agent parameters."""
        pass

    def save(self, path: str) -> None:
        """Save agent to file."""
        pass

    def load(self, path: str) -> None:
        """Load agent from file."""
        pass


class MLP(nn.Module):
    """Multi-layer perceptron."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = "relu"
    ):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DQNAgent(BaseAgent):
    """Deep Q-Network agent with Double DQN and Dueling architecture."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 100,
        double_dqn: bool = True,
        dueling: bool = True,
        device: str = "cuda"
    ):
        super().__init__(state_dim, action_dim, device)

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.double_dqn = double_dqn
        self.update_count = 0

        if dueling:
            self.q_network = DuelingNetwork(state_dim, action_dim, hidden_dims).to(self.device)
            self.target_network = DuelingNetwork(state_dim, action_dim, hidden_dims).to(self.device)
        else:
            self.q_network = MLP(state_dim, action_dim, hidden_dims).to(self.device)
            self.target_network = MLP(state_dim, action_dim, hidden_dims).to(self.device)

        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=learning_rate)

    def act(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return q_values.argmax().item()

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Update Q-network using batch of transitions."""
        states = torch.FloatTensor(batch["states"]).to(self.device)
        actions = torch.LongTensor(batch["actions"]).to(self.device)
        rewards = torch.FloatTensor(batch["rewards"]).to(self.device)
        next_states = torch.FloatTensor(batch["next_states"]).to(self.device)
        dones = torch.FloatTensor(batch["dones"]).to(self.device)

        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.q_network(next_states).argmax(1)
                next_q = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            else:
                next_q = self.target_network(next_states).max(1)[0]

            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = F.mse_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return {"loss": loss.item(), "epsilon": self.epsilon}


class DuelingNetwork(nn.Module):
    """Dueling DQN architecture."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int]):
        super().__init__()

        self.feature = MLP(state_dim, hidden_dims[-1], hidden_dims[:-1])
        self.value = nn.Linear(hidden_dims[-1], 1)
        self.advantage = nn.Linear(hidden_dims[-1], action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = F.relu(self.feature(x))
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class PPOAgent(BaseAgent):
    """Proximal Policy Optimization agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        device: str = "cuda"
    ):
        super().__init__(state_dim, action_dim, device)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs

        self.actor = MLP(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic = MLP(state_dim, 1, hidden_dims).to(self.device)

        self.optimizer = torch.optim.Adam([
            {"params": self.actor.parameters()},
            {"params": self.critic.parameters()}
        ], lr=learning_rate)

    def act(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Select action and return log probability and value."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.actor(state_tensor)
            value = self.critic(state_tensor)

        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value.item()

    def update(self, trajectories: Dict) -> Dict[str, float]:
        """Update policy using collected trajectories."""
        states = torch.FloatTensor(trajectories["states"]).to(self.device)
        actions = torch.LongTensor(trajectories["actions"]).to(self.device)
        old_log_probs = torch.FloatTensor(trajectories["log_probs"]).to(self.device)
        returns = torch.FloatTensor(trajectories["returns"]).to(self.device)
        advantages = torch.FloatTensor(trajectories["advantages"]).to(self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_loss = 0
        for _ in range(self.n_epochs):
            logits = self.actor(states)
            values = self.critic(states).squeeze()

            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(log_probs - old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)

            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                self.max_grad_norm
            )
            self.optimizer.step()
            total_loss += loss.item()

        return {
            "loss": total_loss / self.n_epochs,
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item()
        }


class SACAgent(BaseAgent):
    """Soft Actor-Critic agent for continuous action spaces."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        auto_alpha: bool = True,
        device: str = "cuda"
    ):
        super().__init__(state_dim, action_dim, device)

        self.gamma = gamma
        self.tau = tau
        self.auto_alpha = auto_alpha

        self.actor = GaussianPolicy(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic1 = MLP(state_dim + action_dim, 1, hidden_dims).to(self.device)
        self.critic2 = MLP(state_dim + action_dim, 1, hidden_dims).to(self.device)
        self.target_critic1 = MLP(state_dim + action_dim, 1, hidden_dims).to(self.device)
        self.target_critic2 = MLP(state_dim + action_dim, 1, hidden_dims).to(self.device)

        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=learning_rate
        )

        if auto_alpha:
            self.target_entropy = -action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        """Select action."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if evaluate:
                action, _, _ = self.actor.sample(state_tensor)
            else:
                action, _, _ = self.actor.sample(state_tensor)
        return action.cpu().numpy()[0]

    def act(self, state: np.ndarray) -> np.ndarray:
        """Alias for select_action."""
        return self.select_action(state)

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Update SAC agent."""
        states = torch.FloatTensor(batch["states"]).to(self.device)
        actions = torch.FloatTensor(batch["actions"]).to(self.device)
        rewards = torch.FloatTensor(batch["rewards"]).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(batch["next_states"]).to(self.device)
        dones = torch.FloatTensor(batch["dones"]).unsqueeze(1).to(self.device)

        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            next_q1 = self.target_critic1(torch.cat([next_states, next_actions], dim=1))
            next_q2 = self.target_critic2(torch.cat([next_states, next_actions], dim=1))
            next_q = torch.min(next_q1, next_q2) - self.alpha * next_log_probs
            target_q = rewards + self.gamma * (1 - dones) * next_q

        current_q1 = self.critic1(torch.cat([states, actions], dim=1))
        current_q2 = self.critic2(torch.cat([states, actions], dim=1))
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        new_actions, log_probs, _ = self.actor.sample(states)
        q1 = self.critic1(torch.cat([states, new_actions], dim=1))
        q2 = self.critic2(torch.cat([states, new_actions], dim=1))
        q = torch.min(q1, q2)
        actor_loss = (self.alpha * log_probs - q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp().item()

        for param, target_param in zip(self.critic1.parameters(), self.target_critic1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.critic2.parameters(), self.target_critic2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha
        }


class GaussianPolicy(nn.Module):
    """Gaussian policy for continuous actions."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int],
        log_std_min: float = -20,
        log_std_max: float = 2
    ):
        super().__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.feature = MLP(state_dim, hidden_dims[-1], hidden_dims[:-1])
        self.mean = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std = nn.Linear(hidden_dims[-1], action_dim)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = F.relu(self.feature(state))
        mean = self.mean(features)
        log_std = torch.clamp(self.log_std(features), self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mean, std)
        x = dist.rsample()
        action = torch.tanh(x)
        log_prob = dist.log_prob(x) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, mean


class TD3Agent(SACAgent):
    """Twin Delayed DDPG agent."""

    def __init__(self, *args, policy_delay: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy_delay = policy_delay
        self.update_count = 0


class A2CAgent(PPOAgent):
    """Advantage Actor-Critic agent."""

    def __init__(self, *args, **kwargs):
        kwargs["clip_ratio"] = 1.0
        kwargs["n_epochs"] = 1
        super().__init__(*args, **kwargs)


__all__ = [
    "DQNAgent",
    "PPOAgent",
    "SACAgent",
    "TD3Agent",
    "A2CAgent",
    "BaseAgent"
]
