import time
import gymnasium as gym
from agent import QLearningAgent

# Action mappings for printing
ACTION_NAMES = {0: "Left (<)", 1: "Down (v)", 2: "Right (>)", 3: "Up (^)"}


def test_agent(
    map_size: str = "4x4",
    is_slippery: bool = False,
    q_table_path: str = "q_table.csv",
    num_episodes: int = 5,
    visual: bool = True
):
    """
    Loads a trained agent and runs evaluation episodes.
    
    Args:
        map_size (str): Map size ("4x4" or "8x8").
        is_slippery (bool): Whether the environment is slippery.
        q_table_path (str): Path to the saved Q-table CSV.
        num_episodes (int): Number of episodes to run for testing.
        visual (bool): If True, renders the environment visually.
    """
    # Check if pygame is installed for visual rendering
    if visual:
        try:
            import pygame
        except ImportError:
            print("Note: 'pygame' is not installed (likely due to Python 3.14 wheel compatibility).")
            print("Falling back to text-only mode (visual=False).")
            visual = False

    render_mode = "human" if visual else "ansi"
    
    print(f"\n--- Testing Agent (Map: {map_size}, Slippery: {is_slippery}, Visual: {visual}) ---")
    
    try:
        env = gym.make(
            "FrozenLake-v1",
            map_name=map_size,
            is_slippery=is_slippery,
            render_mode=render_mode
        )
    except Exception as e:
        print(f"Failed to create environment with render_mode='{render_mode}': {e}")
        print("Falling back to render_mode=None (no visual rendering)")
        env = gym.make(
            "FrozenLake-v1",
            map_name=map_size,
            is_slippery=is_slippery,
            render_mode=None
        )
        visual = False

    # Instantiate agent and load Q-table
    num_states = env.observation_space.n
    num_actions = env.action_space.n
    agent = QLearningAgent(num_states=num_states, num_actions=num_actions)
    
    try:
        agent.load_q_table(q_table_path)
    except FileNotFoundError:
        print(f"Error: Q-table file '{q_table_path}' not found. Please train the agent first.")
        env.close()
        return

    successes = 0
    total_steps = 0

    for ep in range(1, num_episodes + 1):
        state, _ = env.reset()
        done = False
        steps = 0
        episode_reward = 0
        path = [state]
        actions_taken = []

        print(f"\nEpisode {ep}/{num_episodes}:")

        while not done:
            # Exploit only during testing (explore=False)
            action = agent.choose_action(state, explore=False)
            actions_taken.append(action)

            # Step environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            path.append(state)
            steps += 1

            if visual:
                time.sleep(0.3)  # Slow down execution so humans can follow

        # Print path and actions
        action_seq = " -> ".join([ACTION_NAMES[a] for a in actions_taken])
        state_seq = " -> ".join([str(s) for s in path])
        print(f"  Actions: {action_seq}")
        print(f"  States : {state_seq}")
        
        if episode_reward > 0:
            print(f"  Result : SUCCESS (Reached the Goal in {steps} steps!)")
            successes += 1
        else:
            print(f"  Result : FAILED (Fell into a hole or ran out of steps)")
            
        total_steps += steps

    env.close()

    success_rate = (successes / num_episodes) * 100
    avg_steps = total_steps / num_episodes
    print(f"\n--- Testing Summary ---")
    print(f"Episodes Run: {num_episodes}")
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"Average Steps: {avg_steps:.1f}")
