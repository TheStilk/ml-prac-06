import gymnasium as gym
import numpy as np
import pybullet as p
import time
import sys
import cv2
from env import PandaPickAndPlaceEnv

def test_physics(env):
    print("Testing Physics Stability...")
    obs, _ = env.reset()
    ball_pos_start = p.getBasePositionAndOrientation(env.ball)[0]
    
    # Wait for a few seconds
    for _ in range(100):
        p.stepSimulation()
        if env.render_mode == "human":
            time.sleep(1./240.)
            
    ball_pos_end = p.getBasePositionAndOrientation(env.ball)[0]
    
    # Check if ball fell through table or flew away
    z_diff = abs(ball_pos_start[2] - ball_pos_end[2])
    if z_diff > 0.05:
        print(f"FAIL: Ball moved significantly in Z axis: {z_diff:.4f}m")
        return False
    
    if ball_pos_end[2] < 0:
        print(f"FAIL: Ball fell below table level: {ball_pos_end[2]:.4f}m")
        return False
        
    print("PASS: Physics Stability")
    return True

def test_gripper(env):
    print("Testing Gripper...")
    env.reset()
    
    # Open gripper
    print("  Opening gripper...")
    for _ in range(50):
        env.step([0, 0, 0, -1]) # Open
    
    # Check finger distance (approximate)
    # Joints 9 and 10
    j9 = p.getJointState(env.panda, 9)[0]
    j10 = p.getJointState(env.panda, 10)[0]
    width_open = j9 + j10
    
    # Close gripper
    print("  Closing gripper...")
    for _ in range(50):
        env.step([0, 0, 0, 1]) # Close
        
    j9 = p.getJointState(env.panda, 9)[0]
    j10 = p.getJointState(env.panda, 10)[0]
    width_closed = j9 + j10
    
    print(f"  Width Open: {width_open:.4f}, Width Closed: {width_closed:.4f}")
    
    if width_closed >= width_open:
        print("FAIL: Gripper did not close")
        return False
        
    print("PASS: Gripper")
    return True

def test_reachability(env):
    print("Testing Reachability...")
    env.reset()
    
    # Try to reach the ball position
    ball_pos = p.getBasePositionAndOrientation(env.ball)[0]
    print(f"  Target Ball Pos: {ball_pos}")
    
    # Simple P-controller to move EE to ball
    for _ in range(200):
        ee_pos = p.getLinkState(env.panda, 11)[0]
        dx = ball_pos[0] - ee_pos[0]
        dy = ball_pos[1] - ee_pos[1]
        dz = (ball_pos[2] + 0.05) - ee_pos[2] # Target slightly above ball
        
        action = [dx*10, dy*10, dz*10, -1] # Open gripper
        env.step(action)
        
    ee_pos = p.getLinkState(env.panda, 11)[0]
    dist = np.linalg.norm(np.array(ball_pos) - np.array(ee_pos))
    print(f"  Final Distance: {dist:.4f}m")
    
    if dist > 0.1:
        print("FAIL: Could not reach ball position")
        return False
        
    print("PASS: Reachability")
    return True

def test_camera(env):
    print("Testing Camera...")
    obs, _ = env.reset()
    img = obs["image"]
    
    # Check if image is not all black
    if np.mean(img) < 5:
        print("FAIL: Image is too dark (average pixel value < 5)")
        return False
        
    # Check dimensions
    if img.shape != (84, 84, 3):
        print(f"FAIL: Incorrect image shape: {img.shape}")
        return False
        
    # Save debug image
    cv2.imwrite("debug_cam.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("  Saved debug_cam.png")
    
    print("PASS: Camera")
    return True

def test_reset(env):
    print("Testing Reset Consistency...")
    positions = []
    for i in range(5):
        env.reset(seed=i)
        ball_pos = p.getBasePositionAndOrientation(env.ball)[0]
        positions.append(ball_pos)
        print(f"  Reset {i}: Ball Pos {ball_pos}")
        
        # Check for immediate collision/explosion
        for _ in range(10):
            p.stepSimulation()
        
        ball_pos_after = p.getBasePositionAndOrientation(env.ball)[0]
        if np.linalg.norm(np.array(ball_pos) - np.array(ball_pos_after)) > 0.1:
             print(f"FAIL: Ball flew away immediately after reset {i}")
             return False
             
    # Check variance
    positions = np.array(positions)
    std_dev = np.std(positions, axis=0)
    print(f"  Position Std Dev: {std_dev}")
    
    if np.all(std_dev == 0):
        print("WARNING: Ball position is identical across resets (check seeding)")
        # Not necessarily a fail if seed is fixed, but we want randomness usually
        
    print("PASS: Reset Consistency")
    return True

def main():
    # Initialize env with GUI for visual verification
    env = PandaPickAndPlaceEnv(render_mode="human", image_size=84)
    
    checks = [
        test_physics,
        test_gripper,
        test_reachability,
        test_camera,
        test_reset
    ]
    
    all_passed = True
    for check in checks:
        try:
            if not check(env):
                all_passed = False
                print(f"Check {check.__name__} FAILED")
                break
        except Exception as e:
            print(f"Check {check.__name__} CRASHED: {e}")
            all_passed = False
            break
            
    env.close()
    
    if all_passed:
        print("\nALL CHECKS PASSED. Environment is ready for training.")
        sys.exit(0)
    else:
        print("\nCALIBRATION FAILED.")
        sys.exit(1)

if __name__ == "__main__":
    main()
