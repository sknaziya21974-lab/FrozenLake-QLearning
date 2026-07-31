import argparse
import os
import gymnasium as gym
from agent import QLearningAgent
from train import train_agent
from plot import plot_learning_curves
from test import test_agent


def main():
    parser = argparse.ArgumentParser(description="QLearning agent for FrozenLake-v1")
    
    # Mode selection
    parser.add_argument(
        "--mode",
        choices=["train", "test", "plot"],
        required=True,
        help="Select whether to train, test, or plot."
    )
    
    # Environment configuration
    parser.add_argument("--map-size", type=str, default="4x4", choices=["4x4", "8x8"], help="Grid size of Frozen Lake")
    parser.add_argument("--slippery", action="store_true", default=False, help="Enable stochastic movement (slippery lake)")
    
    # Training Hyperparameters (None values will use dynamic defaults based on slipperiness)
    parser.add_argument("--episodes", type=int, default=None, help="Number of training episodes")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate (alpha)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor (gamma)")
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Initial exploration rate")
    parser.add_argument("--epsilon-decay", type=float, default=None, help="Epsilon decay rate")
    parser.add_argument("--epsilon-end", type=float, default=0.01, help="Minimum exploration rate")
    parser.add_argument("--max-steps", type=int, default=100, help="Max steps per episode")
    
    # File Paths
    parser.add_argument("--q-table", type=str, default="q_table.csv", help="Filepath to save/load Q-table")
    parser.add_argument("--metrics", type=str, default="training_metrics.csv", help="Filepath to save training metrics")
    parser.add_argument("--plot-file", type=str, default="learning_curves.png", help="Filepath to save the plot image")
    
    # Testing parameters
    parser.add_argument("--test-episodes", type=int, default=5, help="Number of episodes to test the agent")
    parser.add_argument("--no-visual", action="store_true", help="Disable Pygame visual window during testing")

    args = parser.parse_args()

    # Dynamic default setting based on environment slipperiness
    # Slippery environments are much harder and require longer training & slower epsilon decay
    if args.episodes is None:
        args.episodes = 15000 if args.slippery else 2000
    if args.epsilon_decay is None:
        args.epsilon_decay = 0.9998 if args.slippery else 0.998

    # Ensure output files are in a clean state
    if args.mode == "train":
        print("\n--- Configuration Summary ---")
        print(f"Map Size: {args.map_size}")
        print(f"Slippery: {args.slippery}")
        print(f"Episodes: {args.episodes}")
        print(f"Learning Rate (alpha): {args.lr}")
        print(f"Discount Factor (gamma): {args.gamma}")
        print(f"Epsilon Decay: {args.epsilon_decay}")
        print(f"Save Path (Q-Table): {args.q_table}")
        print(f"Save Path (Metrics) : {args.metrics}")
        print("-----------------------------\n")

        # Create training environment
        train_env = gym.make("FrozenLake-v1", map_name=args.map_size, is_slippery=args.slippery)
        
        # Initialize Agent
        agent = QLearningAgent(
            num_states=train_env.observation_space.n,
            num_actions=train_env.action_space.n,
            learning_rate=args.lr,
            discount_factor=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay
        )

        # Train the agent
        history_df = train_agent(
            env=train_env,
            agent=agent,
            num_episodes=args.episodes,
            max_steps_per_episode=args.max_steps,
            log_interval=max(100, args.episodes // 10)
        )
        
        # Save training metrics and Q-table
        history_df.to_csv(args.metrics, index=False)
        agent.save_q_table(args.q_table)
        train_env.close()

    # Generate Plot
    elif args.mode == "plot":
        if os.path.exists(args.metrics):
            print("\nGenerating training plots...")
            plot_learning_curves(
                metrics_filepath=args.metrics,
                output_filepath=args.plot_file,
                window_size=max(1, args.episodes // 20)
            )
        else:
            print(f"Cannot generate plots: '{args.metrics}' does not exist. Did training run?")

    # Test the trained agent
    elif args.mode == "test":
        if os.path.exists(args.q_table):
            test_agent(
                map_size=args.map_size,
                is_slippery=args.slippery,
                q_table_path=args.q_table,
                num_episodes=args.test_episodes,
                visual=not args.no_visual
            )
        else:
            print(f"Cannot test agent: Q-table file '{args.q_table}' does not exist. Train the agent first.")


if __name__ == "__main__":
    main()
