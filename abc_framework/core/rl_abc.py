"""
Reinforcement-learning-controlled ABC algorithm (experimental)
"""
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from .enhanced_abc import EnhancedABC
from .utils import as_generator


class RLAgent:
    """
    Tabular epsilon-greedy Q-learning agent over a small discrete state space.
    """

    def __init__(self,
                 num_states: int = 25,
                 action_size: int = 3,
                 learning_rate: float = 0.1,
                 discount: float = 0.9,
                 epsilon: float = 0.3,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01,
                 rng=None):
        """
        Initialize the agent.

        Args:
            num_states: Number of discrete states
            action_size: Number of actions
            learning_rate: Q-learning step size
            discount: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Multiplicative epsilon decay per update
            epsilon_min: Lower bound on epsilon
            rng: Seed or Generator
        """
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.rng = as_generator(rng)
        self.q_table = np.zeros((num_states, action_size))

    def get_action(self, state: int) -> int:
        """Epsilon-greedy action; ties among greedy actions are broken at random."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_size))
        values = self.q_table[state]
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def update_q_table(self, state: int, action: int, reward: float, next_state: int):
        """One Q-learning update, then epsilon decay."""
        target = reward + self.discount * self.q_table[next_state].max()
        self.q_table[state, action] += self.learning_rate * (target - self.q_table[state, action])
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class RLABC(EnhancedABC):
    """
    ABC whose employed-bee step size is chosen each cycle by a Q-learning agent.

    Actions: 0 = standard move (phi in [-1, 1]); 1 = exploration (phi scaled by
    ``exploration_factor``); 2 = exploitation (phi scaled by
    ``exploitation_factor``, partner drawn from the best third of sources).
    The reward is the fraction of employed-bee moves that improved their
    source in that cycle. The state combines budget progress and the previous
    cycle's success rate, each in five bins.

    This controller is experimental: no saved benchmark shows it beating
    standard ABC at an equal evaluation budget.
    """

    def __init__(self,
                 num_bees: int,
                 bounds: List[Tuple[float, float]],
                 objective_function,
                 max_iterations: Optional[int] = 100,
                 limit: int = 20,
                 is_minimize: Optional[bool] = None,
                 use_sa: bool = False,
                 sa_params: Optional[Dict[str, Any]] = None,
                 use_pbsa: bool = False,
                 pbsa_interval: int = 10,
                 pbsa_params: Optional[Dict[str, Any]] = None,
                 rl_learning_rate: float = 0.1,
                 rl_epsilon: float = 0.3,
                 exploration_factor: float = 2.0,
                 exploitation_factor: float = 0.5,
                 seed=None,
                 max_evaluations: Optional[int] = None):
        """
        Initialize RL-controlled ABC.

        Args:
            rl_learning_rate: Learning rate of the Q-learning agent
            rl_epsilon: Initial exploration rate of the agent
            exploration_factor: Step-size multiplier for action 1
            exploitation_factor: Step-size multiplier for action 2
            Other arguments are as for EnhancedABC (SA and PBSA are off by default).
        """
        if not 0 < rl_learning_rate <= 1:
            raise ValueError("rl_learning_rate must be in (0, 1]")
        if not 0 <= rl_epsilon <= 1:
            raise ValueError("rl_epsilon must be in [0, 1]")
        if exploration_factor <= 0 or exploitation_factor <= 0:
            raise ValueError("exploration_factor and exploitation_factor must be positive")
        super().__init__(
            num_bees=num_bees, bounds=bounds, objective_function=objective_function,
            max_iterations=max_iterations, limit=limit, is_minimize=is_minimize,
            use_sa=use_sa, sa_params=sa_params, use_pbsa=use_pbsa,
            pbsa_interval=pbsa_interval, pbsa_params=pbsa_params,
            seed=seed, max_evaluations=max_evaluations)
        self.rl_agent = RLAgent(learning_rate=rl_learning_rate, epsilon=rl_epsilon, rng=self.rng)
        self.exploration_factor = exploration_factor
        self.exploitation_factor = exploitation_factor
        self.last_success_rate = 0.5
        self.action_counts = np.zeros(self.rl_agent.action_size, dtype=int)
        self.reward_history = []

    def _progress(self) -> float:
        if self.max_evaluations is not None:
            return self.population.evaluations / self.max_evaluations
        return self.iteration / self.max_iterations

    def _get_current_state(self) -> int:
        """Discrete state: 5 progress bins x 5 success-rate bins."""
        progress_bin = min(int(self._progress() * 5), 4)
        success_bin = min(int(self.last_success_rate * 5), 4)
        return progress_bin * 5 + success_bin

    def _employed_bee_phase(self):
        """Employed phase under one agent-selected strategy, then a Q update."""
        state = self._get_current_state()
        action = self.rl_agent.get_action(state)
        self.action_counts[action] += 1
        improved = 0
        attempted = 0
        try:
            for i in range(self.num_bees):
                phi_scale, partner = 1.0, None
                if action == 1:
                    phi_scale = self.exploration_factor
                elif action == 2:
                    phi_scale = self.exploitation_factor
                    order = np.argsort(self.population.objective_values)
                    if not self.is_minimize:
                        order = order[::-1]
                    top = [j for j in order[:max(2, self.num_bees // 3)] if j != i]
                    partner = int(self.rng.choice(top))
                candidate = self.population.get_neighbor_solution(i, phi_scale, partner)
                objective, _ = self.population.evaluate_solution(candidate)
                candidate, objective = self._enhance_solution(candidate, objective, i)
                attempted += 1
                if self._improves(objective, i):
                    improved += 1
                self.population.update_solution(i, candidate, objective)
        finally:
            if attempted:
                reward = improved / attempted
                self.last_success_rate = reward
                self.reward_history.append(reward)
                self.rl_agent.update_q_table(state, action, reward, self._get_current_state())

    def get_rl_statistics(self) -> Dict[str, Any]:
        """Agent statistics: epsilon, Q-table summary, action counts, rewards."""
        q = self.rl_agent.q_table
        return {
            'epsilon': self.rl_agent.epsilon,
            'q_table_stats': {'mean': float(q.mean()), 'std': float(q.std()),
                              'max': float(q.max()), 'min': float(q.min())},
            'action_preferences': q.mean(axis=0).tolist(),
            'action_counts': self.action_counts.tolist(),
            'mean_reward': float(np.mean(self.reward_history)) if self.reward_history else 0.0,
        }
