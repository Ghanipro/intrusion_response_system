import yaml
import numpy as np
from typing import List, Dict

class NetworkTopology:
    def __init__(self, config_path: str = "network_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.nodes = []
        self.node_attributes = {}
        self.subnets = {}
        self.security_levels = {"low": 0, "medium": 1, "high": 2}
        
        self._initialize_topology()
    
    def _initialize_topology(self):
        """Initialize the corporate network topology"""
        print("🏗️ Initializing Network Topology...")
        
        for subnet in self.config['network']['topology']['subnets']:
            subnet_nodes = []
            for node in subnet['nodes']:
                self.nodes.append(node)
                self.node_attributes[node] = {
                    'subnet': subnet['name'],
                    'criticality': subnet['criticality'],
                    'security_level': subnet['security_level'],
                    'services': subnet['services'],
                    'compromised': False,
                    'defended': False
                }
                subnet_nodes.append(node)
            
            self.subnets[subnet['name']] = subnet_nodes
            print(f"  📡 {subnet['name'].upper()}: {subnet_nodes}")
        
        print("✅ Network topology initialized successfully!")
    
    def get_critical_assets(self) -> List[str]:
        """Get list of critical assets that need protection"""
        critical_assets = []
        for node, attrs in self.node_attributes.items():
            if attrs['criticality'] in ['high', 'critical']:
                critical_assets.append(node)
        return critical_assets
    
    def get_security_level_value(self, node: str) -> float:
        """Get numerical security level value"""
        security_str = self.node_attributes[node]['security_level']
        return self.security_levels.get(security_str, 0)
    
    def get_criticality_value(self, node: str) -> float:
        """Get numerical criticality value"""
        criticality_map = {"low": 1.0, "medium": 2.0, "high": 3.0, "critical": 5.0}
        return criticality_map.get(self.node_attributes[node]['criticality'], 1.0)
    
    def update_node_state(self, node: str, compromised: bool = None, defended: bool = None):
        """Update the state of a network node"""
        if compromised is not None:
            self.node_attributes[node]['compromised'] = compromised
        if defended is not None:
            self.node_attributes[node]['defended'] = defended
    
    def get_network_state_vector(self) -> np.ndarray:
        """Get numerical representation of network state"""
        state_vector = []
        
        for node in self.nodes:
            attrs = self.node_attributes[node]
            state_vector.extend([
                1.0 if attrs['compromised'] else 0.0,
                1.0 if attrs['defended'] else 0.0,
                self.get_criticality_value(node),
                self.get_security_level_value(node)
            ])
        
        return np.array(state_vector, dtype=np.float32)
    
    def get_all_nodes(self) -> List[str]:
        return self.nodes
    
    def get_subnet_nodes(self, subnet: str) -> List[str]:
        return self.subnets.get(subnet, [])