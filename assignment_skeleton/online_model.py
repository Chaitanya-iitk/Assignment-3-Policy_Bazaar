import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ContinualBench"))
from continual_bench.envs import ContinualBenchEnv
from ppo_env_wrapper import ContinualBenchGymnasiumWrapper


class online_model(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(online_model, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.input_dim = state_dim + action_dim
        self.task = 6
        self.features =300
        self.bins = 9
        self.cutoff = 0.1
        self.horizon = 15
        self.N = 500
        self.iterations = 3
        self.regu = 0.005
        self.P = np.random.normal(0, 1.0 / np.sqrt(self.input_dim), (self.d, self.input_dim))
        self.D = self.bins* self.features
        self.A = np.zeros((self.D, self.D))
        self.B = np.zeros((self.D, self.state_dim))
        self.W = np.zeros((self.D, self.state_dim))

    def sigmoid(self,x):
        return 1/(1+ np.exp(np.clip(-x, -50, 50)))
    def sparse_model(self, state, action):
        x = np.concatenate((state, action), axis = 0)
        proj = self.sigmoid(np.dot(self.P ,x))
        scaled_proj = proj * (self.lambda_bins - 1)
        lower_bins = np.floor(scaled_proj).astype(int)
        upper_bins = np.maximum(lower_bins+1, self.lambda_bins - 1)
        upper_weights = scaled_proj - lower_bins
        lower_weights = 1 - upper_weights
        feature_idx = np.arange(self.features)
        upper_idx = feature_idx*self.bins + upper_bins
        lower_idx = feature_idx*self.bins + lower_bins
        phi = np.zeros(self.D)
        phi[upper_idx] = upper_weights
        phi[lower_idx] = lower_weights
        active_idx = np.concatenate([upper_idx, lower_idx])
        return phi, active_idx
    def updates(self, state, action, next_state):
        phi, active_idx = self.sparse_model(state,action)
        y = next_state - state
        phi_slice = phi[active_idx]
        self.A[np.ix_(active_idx,active_idx)] += np.outer(phi_slice, phi_slice)
        self.B[active_idx, :] += np.dot(phi_slice, y[np.newaxis, :])
        inactive_idx = np.setdiff1d(np.arange(self.D), active_idx)

        A_ss = self.A[np.ix_(active_idx, active_idx)]
        B_s = self.B[active_idx, :]
        # Compute standard cross-correlation adjustment from inactive network parameters
        if len(inactive_idx) > 0:
            A_s_sbar = self.A[np.ix_(active_idx, inactive_idx)]
            W_sbar = self.W[inactive_idx, :]
            target_adjustment = B_s - np.dot(A_s_sbar, W_sbar)
        else:
            target_adjustment = B_s
            
        # Analytically solve for localized sub-weights instantly
        reg_I = self.regu * np.eye(len(active_idx))
        self.W[active_idx, :] = np.linalg.solve(A_ss + reg_I, target_adjustment)
    def predict (self, state, action):
        phi, _ = self.sparse_model(state,action)
        delta = np.dot(self.W.T, phi)
        new_state = state + delta
if __name__ == "__main__":
    print("Testing custom PPO on ContinualBench 'faucet' task...")
    
    # 1. Initialize ContinualBenchEnv with render_mode='rgb_array' and a seed.
    base_env = ContinualBenchEnv(render_mode="rgb_array", seed=42)
    
    # 2. Set the task to 'faucet'
    base_env.set_task("faucet")
    
    # 3. Wrap the env in ContinualBenchGymnasiumWrapper
    env = ContinualBenchGymnasiumWrapper(base_env, "faucet")
    
    print("Starting Training...")
    # UNCOMMENT ONCE IMPLEMENTED:
    # agent = train_ppo_example(env, total_timesteps=4096, num_steps=2048, batch_size=64, n_epochs=4)
    print("Test finished successfully (uncomment training call when implemented).")