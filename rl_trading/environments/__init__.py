"""
Reinforcement Trading - Environments

Trading environments implementing OpenAI Gym interface.

Author: Dr. Supreeth Mysore
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import gym
from gym import spaces


@dataclass
class MarketState:
    """Market state representation."""
    price: float
    volatility: float
    spread: float
    volume: float
    order_imbalance: float


class OrderExecutionEnv(gym.Env):
    """Environment for optimal order execution.

    Simulates the problem of executing a large order while
    minimizing market impact and timing risk.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        initial_inventory: int = 10000,
        time_horizon: int = 30,
        volatility: float = 0.02,
        temporary_impact: float = 0.01,
        permanent_impact: float = 0.001,
        risk_aversion: float = 1e-6,
        n_actions: int = 11
    ):
        super().__init__()

        self.initial_inventory = initial_inventory
        self.time_horizon = time_horizon
        self.volatility = volatility
        self.temporary_impact = temporary_impact
        self.permanent_impact = permanent_impact
        self.risk_aversion = risk_aversion
        self.n_actions = n_actions

        self.action_space = spaces.Discrete(n_actions)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8,),
            dtype=np.float32
        )

        self.reset()

    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.inventory = self.initial_inventory
        self.time_remaining = self.time_horizon
        self.price = 100.0
        self.total_cost = 0.0
        self.trades = []

        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step in the environment.

        Args:
            action: Index representing fraction of inventory to trade

        Returns:
            observation, reward, done, info
        """
        trade_fraction = action / (self.n_actions - 1)
        trade_size = int(trade_fraction * self.inventory)

        if trade_size > 0:
            temp_impact = self.temporary_impact * trade_size / 1000
            perm_impact = self.permanent_impact * trade_size / 1000

            execution_price = self.price * (1 + temp_impact)
            self.price *= (1 + perm_impact)

            cost = trade_size * execution_price
            self.total_cost += cost
            self.inventory -= trade_size
            self.trades.append((self.time_remaining, trade_size, execution_price))

        price_change = np.random.normal(0, self.volatility / np.sqrt(self.time_horizon))
        self.price *= (1 + price_change)

        self.time_remaining -= 1

        done = self.time_remaining <= 0 or self.inventory <= 0

        if done and self.inventory > 0:
            forced_execution = self.inventory * self.price * (1 + 0.05)
            self.total_cost += forced_execution
            self.inventory = 0

        reward = self._calculate_reward(trade_size)

        return self._get_observation(), reward, done, self._get_info()

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        return np.array([
            self.inventory / self.initial_inventory,
            self.time_remaining / self.time_horizon,
            self.price / 100.0,
            self.volatility,
            self.total_cost / (self.initial_inventory * 100),
            len(self.trades) / self.time_horizon,
            np.random.normal(0, 0.5),
            np.random.normal(0, 0.1)
        ], dtype=np.float32)

    def _calculate_reward(self, trade_size: int) -> float:
        """Calculate reward based on execution quality."""
        if trade_size == 0:
            return -0.001 * self.inventory / self.initial_inventory

        avg_cost = self.total_cost / (self.initial_inventory - self.inventory + 1)
        benchmark = 100.0

        impl_shortfall = (avg_cost - benchmark) / benchmark
        timing_risk = self.risk_aversion * (self.inventory ** 2) * (self.volatility ** 2)

        return -impl_shortfall - timing_risk

    def _get_info(self) -> Dict:
        """Get additional info."""
        return {
            "inventory": self.inventory,
            "time_remaining": self.time_remaining,
            "total_cost": self.total_cost,
            "n_trades": len(self.trades)
        }


class MarketMakingEnv(gym.Env):
    """Environment for market making with inventory management."""

    def __init__(
        self,
        tick_size: float = 0.01,
        max_inventory: int = 1000,
        spread_penalty: float = 0.001,
        inventory_penalty: float = 0.0001,
        episode_length: int = 1000
    ):
        super().__init__()

        self.tick_size = tick_size
        self.max_inventory = max_inventory
        self.spread_penalty = spread_penalty
        self.inventory_penalty = inventory_penalty
        self.episode_length = episode_length

        self.action_space = spaces.Box(
            low=np.array([0, 0, 0, 0]),
            high=np.array([0.1, 0.1, 1, 1]),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(10,),
            dtype=np.float32
        )

        self.reset()

    def reset(self) -> np.ndarray:
        """Reset environment."""
        self.inventory = 0
        self.mid_price = 100.0
        self.step_count = 0
        self.pnl = 0.0
        self.trades = []

        return self._get_observation()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute market making step.

        Args:
            action: [bid_offset, ask_offset, bid_size_frac, ask_size_frac]
        """
        bid_offset, ask_offset, bid_size_frac, ask_size_frac = action

        bid_price = self.mid_price * (1 - bid_offset)
        ask_price = self.mid_price * (1 + ask_offset)
        bid_size = int(bid_size_frac * self.max_inventory)
        ask_size = int(ask_size_frac * self.max_inventory)

        bid_fill_prob = 0.3 * (1 - bid_offset / 0.1)
        ask_fill_prob = 0.3 * (1 - ask_offset / 0.1)

        if np.random.random() < bid_fill_prob and self.inventory < self.max_inventory:
            fill_size = min(bid_size, self.max_inventory - self.inventory)
            self.inventory += fill_size
            self.pnl -= fill_size * bid_price

        if np.random.random() < ask_fill_prob and self.inventory > -self.max_inventory:
            fill_size = min(ask_size, self.max_inventory + self.inventory)
            self.inventory -= fill_size
            self.pnl += fill_size * ask_price

        price_change = np.random.normal(0, 0.001)
        self.mid_price *= (1 + price_change)

        self.step_count += 1
        done = self.step_count >= self.episode_length

        reward = self._calculate_reward(bid_offset + ask_offset)

        return self._get_observation(), reward, done, self._get_info()

    def _get_observation(self) -> np.ndarray:
        """Get observation."""
        return np.array([
            self.inventory / self.max_inventory,
            self.mid_price / 100.0,
            self.pnl / 10000,
            np.random.normal(0, 0.5),
            np.random.normal(0, 0.1),
            self.step_count / self.episode_length,
            0.01,
            0.02,
            np.random.random(),
            np.random.random()
        ], dtype=np.float32)

    def _calculate_reward(self, spread: float) -> float:
        """Calculate reward."""
        spread_pnl = spread * 100
        inventory_cost = self.inventory_penalty * abs(self.inventory)
        return spread_pnl - inventory_cost

    def _get_info(self) -> Dict:
        return {
            "inventory": self.inventory,
            "pnl": self.pnl,
            "step": self.step_count
        }


class PortfolioEnv(gym.Env):
    """Environment for portfolio optimization."""

    def __init__(
        self,
        n_assets: int = 10,
        lookback_window: int = 60,
        transaction_cost: float = 0.001,
        max_weight: float = 0.3,
        episode_length: int = 252
    ):
        super().__init__()

        self.n_assets = n_assets
        self.lookback_window = lookback_window
        self.transaction_cost = transaction_cost
        self.max_weight = max_weight
        self.episode_length = episode_length

        self.action_space = spaces.Box(
            low=0,
            high=max_weight,
            shape=(n_assets,),
            dtype=np.float32
        )

        obs_dim = n_assets * lookback_window + n_assets + 1
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.reset()

    def reset(self) -> np.ndarray:
        """Reset environment."""
        self.returns_history = np.random.randn(self.lookback_window, self.n_assets) * 0.02
        self.weights = np.ones(self.n_assets) / self.n_assets
        self.portfolio_value = 1.0
        self.step_count = 0

        return self._get_observation()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute portfolio rebalancing step."""
        target_weights = action / (action.sum() + 1e-8)

        turnover = np.abs(target_weights - self.weights).sum()
        transaction_costs = turnover * self.transaction_cost

        returns = np.random.randn(self.n_assets) * 0.02
        portfolio_return = np.dot(target_weights, returns)
        net_return = portfolio_return - transaction_costs

        self.portfolio_value *= (1 + net_return)
        self.weights = target_weights
        self.returns_history = np.vstack([self.returns_history[1:], returns])
        self.step_count += 1

        done = self.step_count >= self.episode_length

        reward = net_return * 100

        return self._get_observation(), reward, done, self._get_info()

    def _get_observation(self) -> np.ndarray:
        """Get observation."""
        return np.concatenate([
            self.returns_history.flatten(),
            self.weights,
            [self.portfolio_value]
        ]).astype(np.float32)

    def _get_info(self) -> Dict:
        return {
            "portfolio_value": self.portfolio_value,
            "weights": self.weights.copy(),
            "step": self.step_count
        }


class LimitOrderBookEnv(gym.Env):
    """Environment with full limit order book simulation."""

    def __init__(
        self,
        n_levels: int = 10,
        max_inventory: int = 1000,
        episode_length: int = 1000
    ):
        super().__init__()

        self.n_levels = n_levels
        self.max_inventory = max_inventory
        self.episode_length = episode_length

        self.action_space = spaces.Discrete(5)

        obs_dim = 4 * n_levels + 4
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.reset()

    def reset(self) -> np.ndarray:
        """Reset environment."""
        self.bid_prices = 100 - np.arange(self.n_levels) * 0.01
        self.ask_prices = 100 + np.arange(self.n_levels) * 0.01
        self.bid_sizes = np.random.randint(100, 1000, self.n_levels)
        self.ask_sizes = np.random.randint(100, 1000, self.n_levels)

        self.inventory = 0
        self.cash = 0
        self.step_count = 0

        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute step.

        Actions:
        0: Hold
        1: Market buy
        2: Market sell
        3: Limit buy at best bid
        4: Limit sell at best ask
        """
        reward = 0

        if action == 1 and self.inventory < self.max_inventory:
            price = self.ask_prices[0]
            self.inventory += 100
            self.cash -= price * 100
            reward = -0.01

        elif action == 2 and self.inventory > -self.max_inventory:
            price = self.bid_prices[0]
            self.inventory -= 100
            self.cash += price * 100
            reward = -0.01

        elif action == 3:
            if np.random.random() < 0.3:
                self.inventory += 100
                self.cash -= self.bid_prices[0] * 100
                reward = 0.005

        elif action == 4:
            if np.random.random() < 0.3:
                self.inventory -= 100
                self.cash += self.ask_prices[0] * 100
                reward = 0.005

        mid_change = np.random.normal(0, 0.001)
        self.bid_prices += mid_change
        self.ask_prices += mid_change

        self.step_count += 1
        done = self.step_count >= self.episode_length

        mid = (self.bid_prices[0] + self.ask_prices[0]) / 2
        pnl = self.cash + self.inventory * mid
        reward += pnl / 10000

        return self._get_observation(), reward, done, self._get_info()

    def _get_observation(self) -> np.ndarray:
        """Get observation."""
        return np.concatenate([
            self.bid_prices,
            self.ask_prices,
            self.bid_sizes / 1000,
            self.ask_sizes / 1000,
            [self.inventory / self.max_inventory,
             self.cash / 10000,
             self.step_count / self.episode_length,
             (self.bid_prices[0] + self.ask_prices[0]) / 200]
        ]).astype(np.float32)

    def _get_info(self) -> Dict:
        mid = (self.bid_prices[0] + self.ask_prices[0]) / 2
        return {
            "inventory": self.inventory,
            "cash": self.cash,
            "pnl": self.cash + self.inventory * mid,
            "step": self.step_count
        }


__all__ = [
    "OrderExecutionEnv",
    "MarketMakingEnv",
    "PortfolioEnv",
    "LimitOrderBookEnv",
    "MarketState"
]
