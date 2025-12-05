import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import os
import subprocess
import sys
from env import PandaPickAndPlaceEnv

def make_env(rank, seed=0):
    def _init():
        env = PandaPickAndPlaceEnv(render_mode="rgb_array", image_size=64)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init

def main():
    # 1. Run Calibration
    print("Running calibration...")
    try:
        # Run in a separate process to ensure clean state
        subprocess.check_call([sys.executable, "calibrate_env.py"])
        print("Calibration passed!")
    except subprocess.CalledProcessError:
        print("Calibration failed! Aborting training.")
        sys.exit(1)

    # 2. Setup Directories
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 3. Create Environment
    # Use DummyVecEnv for simplicity and stability with PyBullet
    # Use DummyVecEnv for simplicity and stability
    num_cpu = 1
    env = DummyVecEnv([make_env(i) for i in range(num_cpu)])
    
    # 4. Define Model (SAC)
    # Optimized for CPU / Quick Test
    model = SAC(
        "MultiInputPolicy", 
        env, 
        verbose=1,
        buffer_size=10000, # Reduced buffer
        learning_starts=1000, # Start learning sooner
        batch_size=32, # Smaller batch
        ent_coef='auto',
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        tensorboard_log=log_dir,
        policy_kwargs=dict(net_arch=[256, 256]), # Restored larger network for GPU
        device='auto' # Will use CUDA if available
    )
    
    print(f"Training using device: {model.device}")
    
    # 5. Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=2000,
        save_path='./checkpoints/',
        name_prefix='panda_sac'
    )
    
    # 6. Train
    total_timesteps = 5000 # Increased as requested
    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps, 
        callback=checkpoint_callback,
        log_interval=10
    )
    
    # 7. Save final model
    model.save("panda_sac_final")
    print("Training finished. Model saved.")

if __name__ == "__main__":
    main()
