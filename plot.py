import matplotlib.pyplot as plt
import pandas as pd


def plot_learning_curves(
    metrics_filepath: str,
    output_filepath: str = "learning_curves.png",
    window_size: int = 100
):
    """
    Reads training metrics from a CSV file and plots the success rate and steps per episode
    using rolling averages.

    Args:
        metrics_filepath (str): Path to the training metrics CSV.
        output_filepath (str): Path to save the output plot image.
        window_size (int): Rolling window size for moving averages.
    """
    try:
        df = pd.read_csv(metrics_filepath)
    except FileNotFoundError:
        print(f"Error: Metrics file '{metrics_filepath}' not found. Please train the agent first.")
        return

    # Check for empty dataframe
    if df.empty:
        print("Error: Metrics file is empty.")
        return

    # Calculate rolling metrics
    df["rolling_success"] = df["success"].rolling(window=window_size, min_periods=1).mean() * 100
    df["rolling_steps"] = df["steps"].rolling(window=window_size, min_periods=1).mean()

    # Setup the plot style for a premium, clean aesthetic
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # Custom styling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    fig.suptitle("Q-Learning Frozen Lake Training Analysis", fontsize=16, fontweight="bold", y=0.98)

    # Plot 1: Success Rate
    ax1.plot(df["episode"], df["rolling_success"], color="#3f51b5", linewidth=2, label=f"Rolling Success Rate ({window_size} ep)")
    # If the dataset is large, we can plot the raw points as a light scatter or just show the line
    ax1.set_title("Success Rate Over Time", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Episode", fontsize=10)
    ax1.set_ylabel("Success Rate (%)", fontsize=10)
    ax1.set_ylim(-5, 105)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="lower right")

    # Plot 2: Steps per Episode
    ax2.plot(df["episode"], df["rolling_steps"], color="#ff5722", linewidth=2, label=f"Rolling Avg Steps ({window_size} ep)")
    ax2.set_title("Average Steps to Terminate", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Episode", fontsize=10)
    ax2.set_ylabel("Steps", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right")

    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_filepath, dpi=300)
    plt.close()
    print(f"Learning curves successfully saved to {output_filepath}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot Q-Learning Training Metrics")
    parser.add_argument("--metrics", type=str, default="training_metrics.csv", help="Path to training metrics CSV")
    parser.add_argument("--output", type=str, default="learning_curves.png", help="Path to save the plot image")
    parser.add_argument("--window", type=int, default=100, help="Rolling window size")
    args = parser.parse_args()

    plot_learning_curves(args.metrics, args.output, args.window)
