import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import os

class AdversarialMetrics:
    def __init__(self):
        self.episode_metrics = defaultdict(list)
    
    def record_episode(self, episode_data: dict):
        for key, value in episode_data.items():
            self.episode_metrics[key].append(value)
    
    def plot_training_progress(self, save_path: str = None):
        if not self.episode_metrics['defender_rewards']:
            print("⚠️  No data available for plotting")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        episodes = range(len(self.episode_metrics['defender_rewards']))
        
        # Plot 1: Rewards
        ax1.plot(episodes, self.episode_metrics['defender_rewards'], 'b-', alpha=0.7, label='Defender')
        ax1.plot(episodes, self.episode_metrics['attacker_rewards'], 'r-', alpha=0.7, label='Attacker')
        
        # Moving averages
        window = min(50, len(episodes) // 4)
        if window > 1:
            defender_ma = np.convolve(self.episode_metrics['defender_rewards'], 
                                    np.ones(window)/window, mode='valid')
            attacker_ma = np.convolve(self.episode_metrics['attacker_rewards'], 
                                    np.ones(window)/window, mode='valid')
            
            ax1.plot(range(window-1, len(episodes)), defender_ma, 'b-', linewidth=2, 
                   label=f'Defender (MA{window})')
            ax1.plot(range(window-1, len(episodes)), attacker_ma, 'r-', linewidth=2, 
                   label=f'Attacker (MA{window})')
        
        ax1.set_title('Adversarial Rewards Over Time')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Epsilon decay
        ax2.plot(episodes, self.episode_metrics['defender_epsilon'], 'b-', label='Defender ε')
        ax2.plot(episodes, self.episode_metrics['attacker_epsilon'], 'r-', label='Attacker ε')
        ax2.set_title('Exploration Rate Decay')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Epsilon')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Nodes compromised
        ax3.plot(episodes, self.episode_metrics['nodes_compromised'], 'g-')
        ax3.set_title('Nodes Compromised Over Time')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Compromised Nodes')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Episode length
        ax4.plot(episodes, self.episode_metrics['episode_length'], 'purple')
        ax4.set_title('Episode Length')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Steps')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Plot saved to {save_path}")
        
        plt.show()