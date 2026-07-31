import os
import sys
import io
import time
from contextlib import contextmanager
import streamlit as st
import gymnasium as gym
import pandas as pd
import numpy as np

# Import agent and helper functions from local files
from agent import QLearningAgent
from train import train_agent
from plot import plot_learning_curves
from test import test_agent

# Set up standard styles and title configuration
st.set_page_config(
    page_title="Frozen Lake Q-Learning Solver",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom redirect class to capture stdout prints in real-time in Streamlit
class StreamlitRedirect:
    def __init__(self, placeholder):
        self.placeholder = placeholder
        self.buffer = []

    def write(self, text):
        self.buffer.append(text)
        # Limit buffer lines to avoid overflow
        if len(self.buffer) > 1000:
            self.buffer.pop(0)
        self.placeholder.code("".join(self.buffer))

    def flush(self):
        pass

@contextmanager
def st_stdout(placeholder):
    redirector = StreamlitRedirect(placeholder)
    old_stdout = sys.stdout
    sys.stdout = redirector
    try:
        yield
    finally:
        sys.stdout = old_stdout

# Title and introduction
st.title("❄️ Frozen Lake Q-Learning Solver")
st.markdown("""
Welcome to the interactive **Frozen Lake Q-Learning** web application! 
This tool allows you to configure, train, and test an Reinforcement Learning (RL) agent 
to navigate across a frozen lake while avoiding holes.
""")

# Sidebar Configuration
st.sidebar.header("🔧 Environment Settings")

map_size = st.sidebar.selectbox(
    "Map Size", 
    options=["4x4", "8x8"], 
    help="Size of the grid world."
)

slippery = st.sidebar.selectbox(
    "Slippery Ice?", 
    options=[False, True], 
    format_func=lambda x: "Yes (Stochastic / Hard)" if x else "No (Deterministic / Easy)",
    help="If True, the agent has a 1/3 chance of moving in the chosen direction and a 2/3 chance of slipping."
)

st.sidebar.header("⚡ Hyperparameters")

# Dynamic defaults based on slipperiness
default_episodes = 15000 if slippery else 2000
default_decay = 0.9998 if slippery else 0.998

episodes = st.sidebar.number_input(
    "Number of Episodes", 
    min_value=10, 
    max_value=50000, 
    value=default_episodes, 
    step=500,
    help="Total number of episodes to train."
)

epsilon_decay = st.sidebar.number_input(
    "Epsilon Decay Rate", 
    min_value=0.8, 
    max_value=0.9999, 
    value=default_decay, 
    format="%.5f",
    help="Decay factor for exploration rate per episode."
)

learning_rate = st.sidebar.slider(
    "Learning Rate (alpha)", 
    min_value=0.01, 
    max_value=1.0, 
    value=0.1, 
    step=0.05
)

discount_factor = st.sidebar.slider(
    "Discount Factor (gamma)", 
    min_value=0.5, 
    max_value=0.99, 
    value=0.99, 
    step=0.01
)

# File names
q_table_file = "q_table.sidebar.csv"  # We separate workspace files to keep them clean
metrics_file = "training_metrics.sidebar.csv"
plot_file = "learning_curves.sidebar.png"

# We will use dynamic file names based on map and slipperiness settings to avoid collision
prefix = f"lake_{map_size}_{'slippery' if slippery else 'deterministic'}"
q_table_path = f"{prefix}_q_table.csv"
metrics_path = f"{prefix}_metrics.csv"
plot_path = f"{prefix}_plot.png"

# Setup layout tabs
tab_train, tab_plots, tab_evaluate = st.tabs([
    "🏋️ Train Agent", 
    "📈 Performance Curves", 
    "🎯 Test & Q-Table"
])

# -----------------
# TAB 1: TRAINING
# -----------------
with tab_train:
    st.header("Train the Agent")
    st.write("Click below to train a new Q-Learning agent with your custom settings.")
    
    col_btn, _ = st.columns([1, 4])
    
    if col_btn.button("Train Agent", type="primary", use_container_width=True):
        st.info("Training started. Review logs in real-time below:")
        
        # Create environment
        train_env = gym.make("FrozenLake-v1", map_name=map_size, is_slippery=slippery)
        
        # Initialize Agent
        agent = QLearningAgent(
            num_states=train_env.observation_space.n,
            num_actions=train_env.action_space.n,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=epsilon_decay
        )
        
        # Create live console print redirect area
        log_placeholder = st.empty()
        
        with st_stdout(log_placeholder):
            history_df = train_agent(
                env=train_env,
                agent=agent,
                num_episodes=episodes,
                max_steps_per_episode=100,
                log_interval=max(100, episodes // 10)
            )
            
        # Save Q-table and Metrics
        history_df.to_csv(metrics_path, index=False)
        agent.save_q_table(q_table_path)
        train_env.close()
        
        st.success("Training finished successfully! Saved Q-table and training metrics.")
        
        # Auto generate plot after training
        with st.spinner("Generating metrics plot..."):
            plot_learning_curves(
                metrics_filepath=metrics_path,
                output_filepath=plot_path,
                window_size=max(1, episodes // 20)
            )
        st.balloons()

# -----------------
# TAB 2: PLOTS
# -----------------
with tab_plots:
    st.header("Training Analysis & Curves")
    
    if st.button("Show/Refresh Learning Curves", type="secondary"):
        if os.path.exists(metrics_path):
            with st.spinner("Generating plots..."):
                plot_learning_curves(
                    metrics_filepath=metrics_path,
                    output_filepath=plot_path,
                    window_size=max(1, episodes // 20)
                )
        else:
            st.warning("No training metrics file found. Please run training first to generate metrics.")

    # Show plot image if exists
    if os.path.exists(plot_path):
        st.image(plot_path, caption="Success Rate and Steps per Episode (Rolling Window)", use_container_width=True)
    else:
        st.info("Training curves will appear here once you train the agent or click 'Show/Refresh Learning Curves'.")

# -----------------
# TAB 3: EVALUATE & Q-TABLE
# -----------------
def render_grid_html(char_grid, agent_state):
    rows = len(char_grid)
    cols = len(char_grid[0])
    
    # Custom high-quality styling for the grid cards and animations
    html = f"""
    <style>
        .grid-container {{
            display: grid;
            grid-template-columns: repeat({cols}, 1fr);
            gap: 12px;
            max-width: {cols * 85}px;
            margin: 20px auto;
            background-color: #f7f9fc;
            padding: 20px;
            border-radius: 16px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.08);
            border: 1px solid #e1e8ed;
        }}
        .grid-cell {{
            aspect-ratio: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            font-weight: bold;
            border-radius: 10px;
            position: relative;
            transition: all 0.25s ease;
            box-shadow: inset 0 0 6px rgba(0,0,0,0.03);
            border: 2px solid transparent;
        }}
        .cell-S {{
            background-color: #2196f3;
            color: white;
            border-color: #1e88e5;
        }}
        .cell-F {{
            background-color: #e3f2fd;
            color: #0d47a1;
            border-color: #bbdefb;
        }}
        .cell-H {{
            background-color: #37474f;
            color: #ff8a80;
            border-color: #263238;
        }}
        .cell-G {{
            background-color: #ffd54f;
            color: #5d4037;
            border-color: #ffb300;
        }}
        .cell-agent {{
            background-color: #00e676 !important;
            color: #003300 !important;
            border: 3px solid #00c853 !important;
            transform: scale(1.08);
            box-shadow: 0 0 15px rgba(0, 230, 118, 0.6);
            animation: pulse 1.5s infinite;
            z-index: 10;
        }}
        .label {{
            font-size: 11px;
            margin-top: 5px;
            font-weight: 500;
            opacity: 0.85;
        }}
        .agent-emoji {{
            font-size: 26px;
        }}
        @keyframes pulse {{
            0% {{ box-shadow: 0 0 0 0 rgba(0, 230, 118, 0.7); }}
            70% {{ box-shadow: 0 0 0 12px rgba(0, 230, 118, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(0, 230, 118, 0); }}
        }}
    </style>
    <div class="grid-container">
    """
    
    for r in range(rows):
        for c in range(cols):
            state = r * cols + c
            cell_char = char_grid[r][c]
            is_agent = (state == agent_state)
            
            cell_class = f"grid-cell cell-{cell_char}"
            if is_agent:
                cell_class += " cell-agent"
                
            cell_content = ""
            if is_agent:
                cell_content = '<span class="agent-emoji">🤖</span>'
            else:
                if cell_char == 'S':
                    cell_content = 'S'
                elif cell_char == 'G':
                    cell_content = '🏆'
                elif cell_char == 'H':
                    cell_content = '🕳️'
                else:
                    cell_content = '❄️'
            
            label_map = {'S': 'Start', 'F': 'Ice', 'H': 'Hole', 'G': 'Goal'}
            label = label_map.get(cell_char, '')
            if is_agent:
                label = 'Agent'
                
            html += f"""
            <div class="{cell_class}">
                {cell_content}
                <span class="label">{label}</span>
            </div>
            """
            
    html += "</div>"
    return html

with tab_evaluate:
    st.header("Interactive Frozen Lake Visualizer")
    st.markdown("""
    Watch the trained agent traverse the grid world in real-time according to its learned Q-table! 
    Configure the map size and difficulty in the sidebar, ensure you have trained the agent, and run the animation.
    """)
    
    # Check if Q-table exists
    if os.path.exists(q_table_path):
        # Action controls
        col_ctrl1, col_ctrl2 = st.columns([1, 2])
        run_game = col_ctrl1.button("🎮 Run Game Animation", type="primary", use_container_width=True)
        speed = col_ctrl2.slider("Animation Speed (seconds per step)", min_value=0.1, max_value=2.0, value=0.4, step=0.1)
        
        # Animation placeholders
        grid_placeholder = st.empty()
        status_placeholder = st.empty()
        result_placeholder = st.empty()
        
        # Load environment to extract the map grid
        temp_env = gym.make("FrozenLake-v1", map_name=map_size, is_slippery=slippery)
        desc = temp_env.unwrapped.desc
        char_grid = [[c.decode('utf-8') for c in row] for row in desc]
        temp_env.close()
        
        # Render initial grid with agent at start state (0)
        grid_placeholder.markdown(render_grid_html(char_grid, 0), unsafe_allow_html=True)
        status_placeholder.info("System Ready. Click the button above to run the Q-learning agent's route!")
        
        if run_game:
            # Instantiate environment and agent
            env = gym.make("FrozenLake-v1", map_name=map_size, is_slippery=slippery)
            agent = QLearningAgent(num_states=env.observation_space.n, num_actions=env.action_space.n)
            agent.load_q_table(q_table_path)
            
            # Roll out the episode path using Q-table choices
            state, _ = env.reset()
            states = [state]
            actions = []
            done = False
            steps = 0
            max_steps = 100
            
            while not done and steps < max_steps:
                action = agent.choose_action(state, explore=False)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                actions.append(action)
                states.append(next_state)
                state = next_state
                steps += 1
            
            env.close()
            
            # Animate the trajectory step-by-step
            for i, current_s in enumerate(states):
                # Update Grid HTML
                grid_placeholder.markdown(render_grid_html(char_grid, current_s), unsafe_allow_html=True)
                
                # Update step labels
                if i == 0:
                    status_placeholder.markdown("🤖 **Agent starting at the Start (S) state...**")
                else:
                    prev_action = actions[i-1]
                    action_str = {0: "Left (←)", 1: "Down (↓)", 2: "Right (→)", 3: "Up (↑)"}[prev_action]
                    status_placeholder.markdown(f"🚶 **Step {i}**: Taken action **{action_str}** ➔ Reached state **{current_s}**")
                
                time.sleep(speed)
                
            # Final result message evaluation
            last_state = states[-1]
            last_row = last_state // len(char_grid[0])
            last_col = last_state % len(char_grid[0])
            final_char = char_grid[last_row][last_col]
            
            if final_char == 'G':
                result_placeholder.success(f"🏆 **SUCCESS! The agent successfully navigated to the Goal in {len(states)-1} steps!**")
                st.balloons()
            elif final_char == 'H':
                result_placeholder.error(f"🕳️ **FAILED! The agent fell into a hole at state {last_state}!**")
            else:
                result_placeholder.warning("⏱️ **FAILED! The agent exceeded the maximum step limit.**")
                
        st.markdown("---")
        st.subheader("Learned Q-Table")
        st.markdown("""
        The table below shows the expected return ($Q$-value) for each state (row) and action (column).
        **The highlighted cells indicate the action with the maximum value for each state (exploitation policy).**
        """)
        
        # Load and display Q-table
        df_q = pd.read_csv(q_table_path)
        df_q.columns = ["Left (<)", "Down (v)", "Right (>)", "Up (^)"]
        df_q.index.name = "State"
        
        # Display styled dataframe
        st.dataframe(
            df_q.style.highlight_max(axis=1, color="#3a86c8"),
            use_container_width=True
        )
    else:
        st.warning("No saved Q-table found for this map/slipperiness selection. Please train the agent first.")
