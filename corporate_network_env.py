import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import yaml
from network_topology import NetworkTopology

class CorporateNetworkEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, config_path: str = "network_config.yaml", render_mode: str = None):
        super().__init__()
        
        self.config_path = config_path
        self.topology = NetworkTopology(config_path)
        self.render_mode = render_mode
        
        env_config = self.topology.config['environment']
        self.max_steps = env_config['max_steps']
        self.initial_compromised = env_config['initial_compromised']
        
        self.num_nodes = len(self.topology.get_all_nodes())
        
        # Defender actions: [no_op, monitor, isolate, patch, block] × nodes
        self.defender_action_space = spaces.Discrete(self.num_nodes * 5 + 1)
        
        # Attacker actions: [no_op, scan, exploit, move, persist] × nodes  
        self.attacker_action_space = spaces.Discrete(self.num_nodes * 5 + 1)
        
        # Observation: [compromised, defended, criticality, security_level] × nodes
        self.observation_space = spaces.Box(
            low=0, high=5, shape=(self.num_nodes * 4,), dtype=np.float32
        )
        
        # Game state
        self.compromised_nodes = set()
        self.defended_nodes = set()
        self.monitored_nodes = set()
        self.attacker_position = None
        self.current_step = 0
        self.successful_attacks = 0
        self.successful_defenses = 0
        
        self.reset()
        
        print("🎮 Corporate Network Environment Ready!")
    
    def _get_obs(self) -> np.ndarray:
        return self.topology.get_network_state_vector()
    
    def _get_info(self) -> Dict[str, Any]:
        return {
            "compromised_nodes": list(self.compromised_nodes),
            "defended_nodes": list(self.defended_nodes),
            "attacker_position": self.attacker_position,
            "current_step": self.current_step,
            "successful_attacks": self.successful_attacks,
            "successful_defenses": self.successful_defenses
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        # Reset network state
        for node in self.topology.get_all_nodes():
            self.topology.update_node_state(node, compromised=False, defended=False)
        
        # Initialize compromised nodes
        self.compromised_nodes = set(self.initial_compromised)
        for node in self.initial_compromised:
            self.topology.update_node_state(node, compromised=True)
        
        # Reset tracking variables
        self.defended_nodes = set()
        self.monitored_nodes = set()
        self.attacker_position = self.initial_compromised[0] if self.initial_compromised else None
        self.current_step = 0
        self.successful_attacks = 0
        self.successful_defenses = 0
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, info
    
    def _defender_action_to_params(self, action: int) -> Tuple[str, str]:
        if action == 0:  # No operation
            return "no_op", None
        
        action -= 1
        action_type_idx = action // self.num_nodes
        node_idx = action % self.num_nodes
        
        action_types = ["monitor", "isolate", "patch", "block", "honeypot"]
        nodes = self.topology.get_all_nodes()
        
        if node_idx < len(nodes):
            return action_types[action_type_idx], nodes[node_idx]
        else:
            return "no_op", None
    
    def _attacker_action_to_params(self, action: int) -> Tuple[str, str]:
        if action == 0:  # No operation
            return "no_op", None
        
        action -= 1
        action_type_idx = action // self.num_nodes
        node_idx = action % self.num_nodes
        
        action_types = ["scan", "exploit", "move", "persist", "exfiltrate"]
        nodes = self.topology.get_all_nodes()
        
        if node_idx < len(nodes):
            return action_types[action_type_idx], nodes[node_idx]
        else:
            return "no_op", None
    
    def _execute_defender_action(self, action: int) -> Tuple[float, str]:
        action_type, target_node = self._defender_action_to_params(action)
        reward = 0.0
        
        reward_config = self.topology.config['environment']['rewards']
        
        if action_type == "no_op":
            reward = -0.1
            
        elif action_type == "monitor" and target_node:
            self.monitored_nodes.add(target_node)
            reward = 0.1
            
        elif action_type == "isolate" and target_node:
            if target_node in self.compromised_nodes:
                self.compromised_nodes.remove(target_node)
                reward = reward_config['successful_defense']
                self.successful_defenses += 1
            else:
                reward = reward_config['false_positive']
            
            self.defended_nodes.add(target_node)
            self.topology.update_node_state(target_node, defended=True)
            
        elif action_type == "patch" and target_node:
            if target_node in self.compromised_nodes:
                self.compromised_nodes.remove(target_node)
                reward = reward_config['successful_defense'] * 0.7
                self.successful_defenses += 1
            
            self.defended_nodes.add(target_node)
            self.topology.update_node_state(target_node, defended=True)
            
        elif action_type == "block" and target_node:
            reward = reward_config['prevented_attack'] * 0.5
            self.defended_nodes.add(target_node)
            self.topology.update_node_state(target_node, defended=True)
        
        return reward, f"Defender: {action_type} {target_node}"
    
    def _execute_attacker_action(self, action: int) -> Tuple[float, str]:
        action_type, target_node = self._attacker_action_to_params(action)
        reward = 0.0
        
        if action_type == "no_op":
            reward = -0.1
            
        elif action_type == "scan" and target_node:
            reward = 0.1
            
        elif action_type == "exploit" and target_node:
            if target_node not in self.defended_nodes:
                success_prob = 0.7  # Base success probability
                if np.random.random() < success_prob:
                    self.compromised_nodes.add(target_node)
                    self.topology.update_node_state(target_node, compromised=True)
                    self.attacker_position = target_node
                    
                    criticality = self.topology.get_criticality_value(target_node)
                    reward = 0.8 * criticality
                    self.successful_attacks += 1
                else:
                    reward = -0.2
            else:
                reward = -0.3
                
        elif action_type == "exfiltrate" and target_node:
            if target_node in self.compromised_nodes and self.topology.get_criticality_value(target_node) >= 3.0:
                criticality = self.topology.get_criticality_value(target_node)
                reward = 2.0 * criticality
        
        return reward, f"Attacker: {action_type} {target_node}"
    
    def step(self, defender_action: int, attacker_action: int) -> Tuple[np.ndarray, float, float, bool, bool, Dict]:
        defender_reward, defender_desc = self._execute_defender_action(defender_action)
        attacker_reward, attacker_desc = self._execute_attacker_action(attacker_action)
        
        self.current_step += 1
        
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        # Check for critical breach
        critical_assets = self.topology.get_critical_assets()
        if any(asset in self.compromised_nodes for asset in critical_assets):
            if "database_server" in self.compromised_nodes:
                terminated = True
                defender_reward += self.topology.config['environment']['rewards']['critical_breach']
        
        obs = self._get_obs()
        info = self._get_info()
        info.update({
            "defender_action_description": defender_desc,
            "attacker_action_description": attacker_desc
        })
        
        return obs, defender_reward, attacker_reward, terminated, truncated, info