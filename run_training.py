import sys
import os
import yaml
import torch
import numpy as np
from corporate_network_env import CorporateNetworkEnv
from dqn_agent import DQNAgent
from metrics import AdversarialMetrics
import time

class AdversarialTrainer:
    def __init__(self, config_path: str = "network_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        with open("training_config.yaml", 'r') as f:
            self.training_config = yaml.safe_load(f)
        
        # Initialize environment
        self.env = CorporateNetworkEnv(config_path, render_mode=None)
        
        # Initialize both agents
        self.defender_agent = DQNAgent(
            state_size=self.env.observation_space.shape[0],
            action_size=self.env.defender_action_space.n,
            config=self.training_config['training'],
            name="Defender"
        )
        
        # Attacker with different hyperparameters
        attacker_config = self.training_config['training'].copy()
        attacker_config.update(self.training_config['adversarial'])
        
        self.attacker_agent = DQNAgent(
            state_size=self.env.observation_space.shape[0],
            action_size=self.env.attacker_action_space.n,
            config=attacker_config,
            name="Attacker"
        )
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        self.total_episodes = self.training_config['training']['total_episodes']
        self.metrics = AdversarialMetrics()
        
        print("🎯 Adversarial Training System Initialized!")
        print(f"🔵 Defender Actions: {self.env.defender_action_space.n}")
        print(f"🔴 Attacker Actions: {self.env.attacker_action_space.n}")
    
    def train_adversarial(self):
        print(f"\n🚀 Starting Adversarial Training for {self.total_episodes} episodes...")
        start_time = time.time()
        
        for episode in range(self.total_episodes):
            state, info = self.env.reset()
            episode_defender_reward = 0
            episode_attacker_reward = 0
            steps = 0
            
            terminated = False
            truncated = False
            
            while not (terminated or truncated):
                # Both agents choose actions
                defender_action = self.defender_agent.act(state)
                attacker_action = self.attacker_agent.act(state)
                
                # Environment step
                next_state, defender_reward, attacker_reward, terminated, truncated, info = self.env.step(
                    defender_action, attacker_action
                )
                
                # Store experiences
                self.defender_agent.remember(state, defender_action, defender_reward, next_state, terminated)
                self.attacker_agent.remember(state, attacker_action, -defender_reward, next_state, terminated)
                
                # Learn
                defender_loss = self.defender_agent.learn()
                attacker_loss = self.attacker_agent.learn()
                
                episode_defender_reward += defender_reward
                episode_attacker_reward += -defender_reward
                state = next_state
                steps += 1
            
            # Record metrics
            episode_metrics = {
                'defender_rewards': episode_defender_reward,
                'attacker_rewards': episode_attacker_reward,
                'defender_epsilon': self.defender_agent.epsilon,
                'attacker_epsilon': self.attacker_agent.epsilon,
                'nodes_compromised': len(info.get('compromised_nodes', [])),
                'episode_length': steps
            }
            self.metrics.record_episode(episode_metrics)
            
            # Log progress
            if episode % 100 == 0:
                elapsed = time.time() - start_time
                avg_defender = np.mean(self.metrics.episode_metrics['defender_rewards'][-100:]) if episode > 0 else episode_defender_reward
                avg_attacker = np.mean(self.metrics.episode_metrics['attacker_rewards'][-100:]) if episode > 0 else episode_attacker_reward
                
                print(f"📊 Episode {episode}: "
                      f"Defender {episode_defender_reward:.1f} (avg: {avg_defender:.1f}), "
                      f"Attacker {episode_attacker_reward:.1f} (avg: {avg_attacker:.1f}), "
                      f"ε={self.defender_agent.epsilon:.3f}")
        
        # Save final models and results
        self.defender_agent.save("models/defender_final.pth")
        self.attacker_agent.save("models/attacker_final.pth")
        self.metrics.plot_training_progress("results/training_results.png")
        
        total_time = time.time() - start_time
        print(f"\n✅ Training Completed in {total_time/60:.1f} minutes!")
        print("💾 Models saved to 'models/' directory")
        print("📊 Results saved to 'results/' directory")

def main():
    print("🛡️  Autonomous Intrusion Response System")
    print("=" * 50)
    
    try:
        trainer = AdversarialTrainer("network_config.yaml")
        trainer.train_adversarial()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()