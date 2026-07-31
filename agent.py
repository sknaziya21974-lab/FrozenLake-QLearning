import numpy as np
import pandas as pd


class QLearningAgent:
    """
    An agent that learns to navigate the Frozen Lake environment using Q-Learning.
    """
    def __init__(
        self,
        num_states: int,
        num_actions: int,
        learning_rate: float = 0.8,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.999
    ):
        """
        Initializes the Q-Learning Agent.

        Args:
            num_states (int): Number of possible states in the environment.
            num_actions (int): Number of possible actions in the environment.
            learning_rate (float): Learning rate (alpha) - step size for updates.
            discount_factor (float): Discount factor (gamma) - importance of future rewards.
            epsilon_start (float): Starting exploration rate for epsilon-greedy policy.
            epsilon_end (float): Minimum exploration rate.
            epsilon_decay (float): Multiplicative decay factor for epsilon per episode.
        """
        self.num_states = num_states
        self.num_actions = num_actions
        self.lr = learning_rate
        self.discount = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Initialize the Q-table with zeros
        self.q_table = np.zeros((self.num_states, self.num_actions))

    def choose_action(self, state: int, explore: bool = True) -> int:
        """
        Selects an action using the epsilon-greedy policy.

        Args:
            state (int): The current state.
            explore (bool): If True, exploration is enabled. If False, only exploit.

        Returns:
            int: The chosen action (0: Left, 1: Down, 2: Right, 3: Up).
        """
        # Exploration: choose a random action
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        # Exploitation: choose the action with the highest Q-value
        else:
            # If multiple actions have the same max Q-value, break ties randomly
            max_value = np.max(self.q_table[state, :])
            actions_with_max_value = np.flatnonzero(self.q_table[state, :] == max_value)
            return np.random.choice(actions_with_max_value)

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """
        Updates the Q-table using the Temporal Difference (TD) update rule:
        Q(s, a) = Q(s, a) + alpha * [reward + gamma * max(Q(s', a')) * (1 - done) - Q(s, a)]

        Args:
            state (int): The current state.
            action (int): The action taken.
            reward (float): The reward received.
            next_state (int): The resulting next state.
            done (bool): Whether the episode has terminated.
        """
        # Target Q-value
        if done:
            target = reward
        else:
            target = reward + self.discount * np.max(self.q_table[next_state, :])

        # TD update
        self.q_table[state, action] += self.lr * (target - self.q_table[state, action])

    def decay_epsilon(self):
        """
        Decays the exploration rate (epsilon) by multiplying it by the decay factor.
        Ensures epsilon does not drop below the minimum value (epsilon_end).
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save_q_table(self, filepath: str):
        """
        Saves the Q-table to a CSV file.

        Args:
            filepath (str): Path to save the Q-table.
        """
        df = pd.DataFrame(self.q_table)
        df.to_csv(filepath, index=False)
        print(f"Q-table saved to {filepath}")

    def load_q_table(self, filepath: str):
        """
        Loads a Q-table from a CSV file.

        Args:
            filepath (str): Path to the CSV file containing the Q-table.
        """
        df = pd.read_csv(filepath)
        self.q_table = df.to_numpy()
        print(f"Q-table loaded from {filepath}")
