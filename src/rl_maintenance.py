"""
rl_maintenance.py
=================
Reinforcement Learning module untuk optimasi jadwal pemeliharaan.
Menggunakan Proximal Policy Optimization (PPO) untuk decision making.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass, field
from collections import deque
import random
import gym
from gym import spaces
import json

logger = logging.getLogger(__name__)


@dataclass
class MaintenanceAction:
    """Struktur action pemeliharaan."""
    action_id: int
    action_name: str
    cost: float
    duration_hours: float
    effectiveness: float  # How much it extends RUL


@dataclass
class MaintenanceState:
    """Struktur state untuk maintenance decision."""
    pump_id: str
    current_rul: int
    condition: str
    vibration_level: float
    temperature: float
    efficiency: float
    days_since_last_maintenance: int
    maintenance_history: List[Dict] = field(default_factory=list)


class PumpMaintenanceEnv(gym.Env):
    """
    Custom Gym environment untuk pump maintenance optimization.
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self,
                 max_rul: int = 125,
                 max_days: int = 365,
                 action_cost_range: Tuple[float, float] = (1000, 10000)):
        """
        Inisialisasi environment.
        
        Parameters:
        -----------
        max_rul : int
            Maximum Remaining Useful Life (days)
        max_days : int
            Maximum simulation days
        action_cost_range : tuple
            Range of maintenance action costs
        """
        super(PumpMaintenanceEnv, self).__init__()
        
        self.max_rul = max_rul
        self.max_days = max_days
        self.action_cost_range = action_cost_range
        
        # Define actions (maintenance types)
        self.actions = [
            MaintenanceAction(0, "do_nothing", 0, 0, 0),
            MaintenanceAction(1, "minor_inspection", 500, 4, 0.05),
            MaintenanceAction(2, "bearing_replacement", 3000, 8, 0.3),
            MaintenanceAction(3, "seal_replacement", 2500, 6, 0.25),
            MaintenanceAction(4, "overhaul", 8000, 24, 0.5),
            MaintenanceAction(5, "major_repair", 15000, 48, 0.8),
        ]
        
        # Observation space: [rul, vibration, temperature, efficiency, days_since_main]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 20, 0, 0]),
            high=np.array([max_rul, 15, 100, 100, max_days]),
            dtype=np.float32
        )
        
        # Action space: discrete
        self.action_space = spaces.Discrete(len(self.actions))
        
        # State
        self.state = None
        self.day = 0
        self.total_cost = 0
        self.failures = 0
        self.successful_maintenances = 0
        
        # Degradation rate (random)
        self.degradation_rate = 0.1
        
        logger.info(f"[RL] Environment initialized: {len(self.actions)} actions")
    
    def reset(self, seed: Optional[int] = None, 
              options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment ke initial state."""
        super().reset(seed=seed)
        
        # Initialize state
        self.state = np.array([
            self.max_rul,  # RUL
            2.0,           # Vibration (mm/s)
            40.0,          # Temperature (°C)
            85.0,          # Efficiency (%)
            0              # Days since last maintenance
        ], dtype=np.float32)
        
        self.day = 0
        self.total_cost = 0
        self.failures = 0
        self.successful_maintenances = 0
        self.degradation_rate = 0.1 + random.random() * 0.2
        
        return self.state, {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute action dan return next state.
        
        Parameters:
        -----------
        action : int
            Action index
            
        Returns:
        --------
        observation, reward, terminated, truncated, info
        """
        maint_action = self.actions[action]
        
        # Calculate reward components
        reward = 0
        
        # 1. Cost penalty (negative reward)
        cost_penalty = -maint_action.cost / 10000  # Normalize
        reward += cost_penalty
        
        # 2. RUL extension (positive reward)
        if action > 0:  # Not do_nothing
            rul_extension = maint_action.effectiveness * self.state[0]
            reward += rul_extension / 100
            
            # Update days since maintenance
            self.state[4] = 0
            
            # Apply effectiveness to RUL
            self.state[0] = min(self.max_rul, self.state[0] + rul_extension)
            
            self.successful_maintenances += 1
        else:
            # Days since maintenance increases
            self.state[4] += 1
        
        # 3. Degradation (natural)
        rul_degradation = self.degradation_rate * (1 + self.state[4] / 30)  # Faster degradation if no maintenance
        self.state[0] = max(0, self.state[0] - rul_degradation)
        
        # 4. Condition changes
        # Vibration increases as RUL decreases
        self.state[1] = 2 + (self.max_rul - self.state[0]) / self.max_rul * 10
        self.state[1] += random.gauss(0, 0.2)
        
        # Temperature increases
        self.state[2] = 40 + (self.max_rul - self.state[0]) / self.max_rul * 30
        self.state[2] += random.gauss(0, 1)
        
        # Efficiency decreases
        self.state[3] = 85 - (self.max_rul - self.state[0]) / self.max_rul * 30
        self.state[3] += random.gauss(0, 1)
        
        # Clamp values
        self.state = np.clip(self.state, 
                            self.observation_space.low, 
                            self.observation_space.high)
        
        # 5. Failure penalty
        if self.state[0] <= 0:
            reward -= 50  # Failure penalty
            self.failures += 1
            terminated = True
        else:
            terminated = False
        
        # 6. Running cost (operational cost)
        reward -= 0.1  # Small cost per day
        
        # 7. Bonus for keeping equipment healthy
        if self.state[0] > 80 and self.state[1] < 5:
            reward += 0.5
        
        # Update day
        self.day += 1
        
        # Check if max days reached
        truncated = self.day >= self.max_days
        
        # Info
        info = {
            'day': self.day,
            'action': maint_action.action_name,
            'cost': maint_action.cost,
            'rul': self.state[0],
            'total_cost': self.total_cost + maint_action.cost,
            'failures': self.failures
        }
        
        self.total_cost += maint_action.cost
        
        return self.state, reward, terminated, truncated, info
    
    def render(self):
        """Render environment state."""
        print(f"Day: {self.day}/{self.max_days}")
        print(f"State: RUL={self.state[0]:.1f}, Vib={self.state[1]:.2f}, "
              f"Temp={self.state[2]:.1f}, Eff={self.state[3]:.1f}, "
              f"DaysMaint={self.state[4]:.0f}")
        print(f"Total Cost: ${self.total_cost:,.0f}, Failures: {self.failures}")


class PPOMaintenanceAgent:
    """
    PPO Agent untuk maintenance optimization.
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.0003,
                 gamma: float = 0.99,
                 epsilon: float = 0.2,
                 value_coef: float = 0.5,
                 entropy_coef: float = 0.01):
        """
        Inisialisasi PPO agent.
        
        Parameters:
        -----------
        state_dim : int
            Dimensi state
        action_dim : int
            Dimensi action
        learning_rate : float
            Learning rate
        gamma : float
            Discount factor
        epsilon : float
            PPO clipping parameter
        value_coef : float
            Value loss coefficient
        entropy_coef : float
            Entropy bonus coefficient
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        
        # Actor and Critic networks
        self.actor = self._build_actor()
        self.critic = self._build_critic()
        
        # Optimizers
        self.actor_optimizer = keras.optimizers.Adam(learning_rate)
        self.critic_optimizer = keras.optimizers.Adam(learning_rate)
        
        # Memory buffer
        self.memory = deque(maxlen=10000)
        
        logger.info(f"[RL] PPO Agent initialized: state_dim={state_dim}, action_dim={action_dim}")
    
    def _build_actor(self) -> keras.Model:
        """Build actor network."""
        inputs = keras.layers.Input(shape=(self.state_dim,))
        x = keras.layers.Dense(64, activation='relu')(inputs)
        x = keras.layers.Dense(64, activation='relu')(x)
        outputs = keras.layers.Dense(self.action_dim, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        return model
    
    def _build_critic(self) -> keras.Model:
        """Build critic network."""
        inputs = keras.layers.Input(shape=(self.state_dim,))
        x = keras.layers.Dense(64, activation='relu')(inputs)
        x = keras.layers.Dense(64, activation='relu')(x)
        outputs = keras.layers.Dense(1)(x)
        
        model = keras.Model(inputs, outputs)
        return model
    
    def get_action(self, state: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Get action dari state.
        
        Parameters:
        -----------
        state : np.ndarray
            Current state
            
        Returns:
        --------
        action : int
            Selected action
        action_probs : np.ndarray
            Action probabilities
        """
        state = state.reshape(1, -1)
        probs = self.actor.predict(state, verbose=0)[0]
        
        # Sample action
        action = np.random.choice(self.action_dim, p=probs)
        
        return action, probs
    
    def update(self, states, actions, old_probs, rewards, dones):
        """
        Update policy menggunakan PPO.
        
        Parameters:
        -----------
        states : np.ndarray
            States
        actions : np.ndarray
            Actions taken
        old_probs : np.ndarray
            Old action probabilities
        rewards : np.ndarray
            Rewards
        dones : np.ndarray
            Done flags
        """
        # Convert to tensors
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        old_probs = tf.convert_to_tensor(old_probs, dtype=tf.float32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        dones = tf.convert_to_tensor(dones, dtype=tf.float32)
        
        # Calculate returns
        returns = []
        discounted_reward = 0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            discounted_reward = reward + self.gamma * discounted_reward * (1 - done)
            returns.insert(0, discounted_reward)
        returns = tf.stack(returns)
        
        # Normalize returns
        returns = (returns - tf.math.reduce_mean(returns)) / (tf.math.reduce_std(returns) + 1e-8)
        
        with tf.GradientTape() as actor_tape, tf.GradientTape() as critic_tape:
            # Get current probabilities
            probs = self.actor(states, training=True)
            probs_actions = tf.reduce_sum(probs * tf.one_hot(actions, self.action_dim), axis=1)
            
            # Ratio
            ratio = tf.exp(probs_actions - old_probs + 1e-8)
            
            # Surrogate loss
            advantages = returns - tf.squeeze(self.critic(states, training=True))
            surr1 = ratio * advantages
            surr2 = tf.clip(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
            actor_loss = -tf.reduce_mean(tf.minimum(surr1, surr2))
            
            # Entropy bonus
            entropy = -tf.reduce_mean(tf.reduce_sum(probs * tf.math.log(probs + 1e-8), axis=1))
            actor_loss -= self.entropy_coef * entropy
            
            # Critic loss
            critic_loss = self.value_coef * tf.reduce_mean(
                tf.square(returns - tf.squeeze(self.critic(states, training=True)))
            )
        
        # Update networks
        actor_grads = actor_tape.gradient(actor_loss, self.actor.trainable_variables)
        critic_grads = critic_tape.gradient(critic_loss, self.critic.trainable_variables)
        
        self.actor_optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))
        self.critic_optimizer.apply_gradients(zip(critic_grads, self.critic.trainable_variables))
        
        return {
            'actor_loss': float(actor_loss),
            'critic_loss': float(critic_loss),
            'entropy': float(entropy)
        }
    
    def save(self, path: str):
        """Save model weights."""
        self.actor.save_weights(f"{path}_actor.h5")
        self.critic.save_weights(f"{path}_critic.h5")
        logger.info(f"[RL] Model saved to: {path}")
    
    def load(self, path: str):
        """Load model weights."""
        self.actor.load_weights(f"{path}_actor.h5")
        self.critic.load_weights(f"{path}_critic.h5")
        logger.info(f"[RL] Model loaded from: {path}")


def train_maintenance_agent(env: PumpMaintenanceEnv,
                          agent: PPOMaintenanceAgent,
                          episodes: int = 100,
                          update_interval: int = 10) -> Dict:
    """
    Train maintenance agent.
    
    Parameters:
    -----------
    env : PumpMaintenanceEnv
        Environment
    agent : PPOMaintenanceAgent
        Agent
    episodes : int
        Number of episodes
    update_interval : int
        Update interval
        
    Returns:
    --------
    training_info : dict
        Training information
    """
    print("=" * 60)
    print("TRAINING MAINTENANCE AGENT")
    print("=" * 60)
    
    episode_rewards = []
    episode_costs = []
    episode_failures = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # Get action
            action, probs = agent.get_action(state)
            
            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store in memory
            agent.memory.append({
                'state': state,
                'action': action,
                'reward': reward,
                'prob': probs[action],
                'done': done
            })
            
            state = next_state
            total_reward += reward
        
        # Update agent periodically
        if (episode + 1) % update_interval == 0 and len(agent.memory) > 0:
            # Sample from memory
            batch = random.sample(agent.memory, min(64, len(agent.memory)))
            
            states = np.array([b['state'] for b in batch])
            actions = np.array([b['action'] for b in batch])
            old_probs = np.array([b['prob'] for b in batch])
            rewards = np.array([b['reward'] for b in batch])
            dones = np.array([b['done'] for b in batch]).astype(float)
            
            loss_info = agent.update(states, actions, old_probs, rewards, dones)
        
        episode_rewards.append(total_reward)
        episode_costs.append(env.total_cost)
        episode_failures.append(env.failures)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_cost = np.mean(episode_costs[-10:])
            print(f"Episode {episode+1}/{episodes}: Avg Reward={avg_reward:.2f}, "
                  f"Avg Cost=${avg_cost:,.0f}, Failures={episode_failures[-1]}")
    
    return {
        'episode_rewards': episode_rewards,
        'episode_costs': episode_costs,
        'episode_failures': episode_failures
    }


def evaluate_agent(env: PumpMaintenanceEnv,
                  agent: PPOMaintenanceAgent,
                  episodes: int = 10) -> Dict:
    """
    Evaluate trained agent.
    
    Parameters:
    -----------
    env : PumpMaintenanceEnv
        Environment
    agent : PPOMaintenanceAgent
        Trained agent
    episodes : int
        Number of evaluation episodes
        
    Returns:
    --------
    results : dict
        Evaluation results
    """
    print("\n" + "=" * 60)
    print("EVALUATING AGENT")
    print("=" * 60)
    
    total_rewards = []
    total_costs = []
    total_failures = []
    action_counts = {i: 0 for i in range(len(env.actions))}
    
    for episode in range(episodes):
        state, _ = env.reset()
        done = False
        
        while not done:
            action, _ = agent.get_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            action_counts[action] += 1
        
        total_rewards.append(info.get('day', 0) * 10 - env.total_cost)
        total_costs.append(env.total_cost)
        total_failures.append(env.failures)
    
    results = {
        'avg_reward': np.mean(total_rewards),
        'avg_cost': np.mean(total_costs),
        'failure_rate': np.mean(total_failures),
        'action_distribution': {env.actions[i].action_name: count/episodes 
                              for i, count in action_counts.items()}
    }
    
    print(f"Average Reward: {results['avg_reward']:.2f}")
    print(f"Average Cost: ${results['avg_cost']:,.0f}")
    print(f"Failure Rate: {results['failure_rate']:.2%}")
    print("Action Distribution:")
    for action, count in results['action_distribution'].items():
        print(f"  {action}: {count:.1%}")
    
    return results


def run_maintenance_optimization(episodes: int = 100) -> Dict:
    """
    Run full maintenance optimization pipeline.
    
    Parameters:
    -----------
    episodes : int
        Training episodes
        
    Returns:
    --------
    results : dict
        Results
    """
    # Create environment
    env = PumpMaintenanceEnv()
    
    # Create agent
    agent = PPOMaintenanceAgent(
        state_dim=5,  # [rul, vibration, temperature, efficiency, days]
        action_dim=len(env.actions)
    )
    
    # Train
    training_info = train_maintenance_agent(env, agent, episodes=episodes)
    
    # Evaluate
    eval_results = evaluate_agent(env, agent, episodes=10)
    
    # Save model
    agent.save("output/maintenance_agent")
    
    return {
        'training': training_info,
        'evaluation': eval_results
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Run optimization
    results = run_maintenance_optimization(episodes=50)
    
    print("\n" + "=" * 60)
    print("MAINTENANCE OPTIMIZATION COMPLETED")
    print("=" * 60)
    print(f"Final Average Cost: ${results['evaluation']['avg_cost']:,.0f}")
    print(f"Failure Rate: {results['evaluation']['failure_rate']:.2%}")
