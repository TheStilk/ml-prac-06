import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
import pybullet as p
import time
import imageio
from env import PandaPickAndPlaceEnv

def evaluate(model_path, num_episodes=10, record_video=False):
    # Create env in human render mode for visualization
    env = PandaPickAndPlaceEnv(render_mode="human", image_size=64)
    
    model = SAC.load(model_path)
    
    success_count = 0
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        step = 0
        episode_reward = 0
        frames = []
        
        print(f"Episode {episode+1} starts...")
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            episode_reward += reward
            step += 1
            
            if record_video and episode < 3: # Record first 3 episodes
                # Capture frame
                img = p.getCameraImage(320, 240, renderer=p.ER_BULLET_HARDWARE_OPENGL)[2]
                img = np.reshape(img, (240, 320, 4))
                img = img[:, :, :3]
                frames.append(img)
            
            # Check success condition (lifted ball)
            ball_pos = p.getBasePositionAndOrientation(env.ball)[0]
            if ball_pos[2] > 0.2:
                # We can consider this a success if it happens at any point, 
                # or we can check at the end. The reward gives bonus for lift.
                # Let's count success if at the end of episode (or when done) ball is high.
                pass
                
            if step >= 100:
                truncated = True
                
        # Check final status
        ball_pos = p.getBasePositionAndOrientation(env.ball)[0]
        is_success = ball_pos[2] > 0.2
        if is_success:
            success_count += 1
            print(f"  SUCCESS! Reward: {episode_reward:.2f}")
        else:
            print(f"  FAILURE. Reward: {episode_reward:.2f}")
            
        if record_video and len(frames) > 0:
            imageio.mimsave(f"episode_{episode+1}.gif", frames, fps=10)
            
    success_rate = success_count / num_episodes
    print(f"\nSuccess Rate: {success_rate * 100:.1f}%")
    env.close()
    return success_rate

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="panda_sac_final", help="Path to model")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    args = parser.parse_args()
    
    evaluate(args.model, args.episodes, record_video=True)
