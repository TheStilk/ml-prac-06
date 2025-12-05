import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
import cv2
import time
import math

class PandaPickAndPlaceEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, render_mode=None, image_size=84):
        super(PandaPickAndPlaceEnv, self).__init__()
        self.render_mode = render_mode
        self.image_size = image_size
        
        # Action space: dx, dy, dz, gripper (0-1)
        self.action_space = gym.spaces.Box(
            low=np.array([-1, -1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )
        
        # Observation space: RGB image + Joint states (optional, but good for RL)
        # We'll use a Dict space
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(low=0, high=255, shape=(image_size, image_size, 3), dtype=np.uint8),
            "proprio": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(7+2,), dtype=np.float32) # 7 joints + 2 gripper
        })

        if self.render_mode == "human":
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)
            
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        
        self.panda = None
        self.table = None
        self.ball = None
        self.ball_radius = 0.025
        
        # Camera settings - Top Down View
        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0.5, 0, 0.8], # High above table
            cameraTargetPosition=[0.5, 0, 0], # Looking at table center
            cameraUpVector=[0, 1, 0] # Y is up in image
        )
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=1.0, nearVal=0.1, farVal=100.0
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        
        # Load plane and table
        p.loadURDF("plane.urdf")
        self.table = p.loadURDF("table/table.urdf", basePosition=[0.5, 0, -0.63], globalScaling=1.0)
        
        # Load Panda
        self.panda = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, basePosition=[0, 0, 0])
        
        # Reset joints to home position
        home_joints = [0, -math.pi/4, 0, -3*math.pi/4, 0, math.pi/2, math.pi/4, 0.04, 0.04]
        for i, angle in enumerate(home_joints):
            p.resetJointState(self.panda, i, angle)
            
        # Spawn ball
        x = np.random.uniform(0.4, 0.6)
        y = np.random.uniform(-0.15, 0.15)
        z = 0.1 # Spawn higher to avoid collision with table
        
        visual_shape_id = p.createVisualShape(shapeType=p.GEOM_SPHERE, radius=self.ball_radius, rgbaColor=[1, 0, 0, 1])
        collision_shape_id = p.createCollisionShape(shapeType=p.GEOM_SPHERE, radius=self.ball_radius)
        
        self.ball = p.createMultiBody(
            baseMass=0.1,
            baseCollisionShapeIndex=collision_shape_id,
            baseVisualShapeIndex=visual_shape_id,
            basePosition=[x, y, z]
        )

        # Target Marker (Visual only)
        target_visual_id = p.createVisualShape(shapeType=p.GEOM_SPHERE, radius=self.ball_radius, rgbaColor=[0, 1, 0, 0.3])
        self.target_marker = p.createMultiBody(
            baseVisualShapeIndex=target_visual_id,
            basePosition=[x, y, 0.25] # Target height
        )
        
        # Let physics settle
        for _ in range(50):
            p.stepSimulation()
            
        return self._get_obs(), {}

    def step(self, action):
        # Action: dx, dy, dz, gripper
        # Scale action
        dx, dy, dz, gripper_ctrl = action
        scale = 0.05
        dx *= scale
        dy *= scale
        dz *= scale
        
        # Get current EE position
        ee_state = p.getLinkState(self.panda, 11)
        current_pos = ee_state[0]
        current_orn = ee_state[1]
        
        new_pos = [current_pos[0] + dx, current_pos[1] + dy, current_pos[2] + dz]
        
        # Inverse Kinematics
        joint_poses = p.calculateInverseKinematics(self.panda, 11, new_pos, current_orn)
        
        # Apply joint controls (excluding gripper for now)
        for i in range(7):
            p.setJointMotorControl2(self.panda, i, p.POSITION_CONTROL, joint_poses[i])
            
        # Gripper control
        # Indices 9 and 10 are gripper fingers
        gripper_target = 0.04 if gripper_ctrl < 0 else 0.0
        p.setJointMotorControl2(self.panda, 9, p.POSITION_CONTROL, gripper_target)
        p.setJointMotorControl2(self.panda, 10, p.POSITION_CONTROL, gripper_target)
        
        p.stepSimulation()
        if self.render_mode == "human":
            time.sleep(1./240.)
            
        obs = self._get_obs()
        reward = self._get_reward()
        terminated = False
        truncated = False # We'll handle max steps in wrapper or training loop
        
        return obs, reward, terminated, truncated, {}

    def _get_obs(self):
        # Camera
        img = p.getCameraImage(self.image_size, self.image_size, self.view_matrix, self.proj_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL)[2]
        img = np.reshape(img, (self.image_size, self.image_size, 4))
        img = img[:, :, :3] # RGB
        
        # Proprioception
        joint_states = p.getJointStates(self.panda, range(9))
        joint_angles = [state[0] for state in joint_states]
        
        return {
            "image": img,
            "proprio": np.array(joint_angles, dtype=np.float32)
        }

    def _get_reward(self):
        # Calculate reward
        ball_pos = p.getBasePositionAndOrientation(self.ball)[0]
        ee_pos = p.getLinkState(self.panda, 11)[0]
        
        distance = np.linalg.norm(np.array(ball_pos) - np.array(ee_pos))
        
        reward = -0.01 # Step penalty
        reward -= distance # Distance penalty
        
        # Contact bonus
        # Check contact points
        contact = p.getContactPoints(self.panda, self.ball)
        if len(contact) > 0:
            reward += 1.0
            
        # Lift bonus
        if ball_pos[2] > 0.2:
            reward += 2.0
            
        return reward

    def close(self):
        p.disconnect()
