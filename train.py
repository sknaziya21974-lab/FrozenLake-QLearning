import gymnasium as gym
import pandas as pd
from agent import QLearningAgent


def train_agent(
    env: gym.Env,
    agent: QLearningAgent,
    num_episodes: int = 2000,
    max_steps_per_episode: int = 100,
    log_interval: int = 200
) -> pd.DataFrame:
    """
    Trains the Q-Learning Agent in the provided Gymnasium environment.

    Args:
        env (gym.Env): The Gymnasium Frozen Lake environment.
        agent (QLearningAgent): The Q-learning agent to train.
        num_episodes (int): Total number of training episodes.
        max_steps_per_episode (int): Maximum steps allowed per episode.
        log_interval (int): How often to print training progress (in episodes).

    Returns:
        pd.DataFrame: A DataFrame containing training history metrics.
    """
    history = []

    print(f"Starting training for {num_episodes} episodes...")

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0
        steps = 0
        done = False

        for step in range(max_steps_per_episode):
            # Select action
            action = agent.choose_action(state, explore=True)

            # Step in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            done = terminated or truncated

            # Update Q-table
            # FrozenLake gives +1.0 for goal, 0.0 for hole or other steps
            agent.update(state, action, reward, next_state, terminated)

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        # Decay exploration rate (epsilon) after the episode
        agent.decay_epsilon()

        # Track history
        # Success is defined as reaching the goal (reward > 0)
        success = 1.0 if total_reward > 0 else 0.0
        history.append({
            "episode": episode,
            "reward": total_reward,
            "steps": steps,
            "epsilon": agent.epsilon,
            "success": success
        })

        # Log progress
        if episode % log_interval == 0:
            # Calculate recent success rate over the log interval
            recent_history = history[-log_interval:]
            avg_reward = sum(h["reward"] for h in recent_history) / log_interval
            avg_steps = sum(h["steps"] for h in recent_history) / log_interval
            success_rate = (sum(h["success"] for h in recent_history) / log_interval) * 100
            print(
                f"Episode {episode:5d} | "
                f"Success Rate: {success_rate:6.1f}% | "
                f"Avg Steps: {avg_steps:5.1f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    print("Training finished!")
    return pd.DataFrame(history)
