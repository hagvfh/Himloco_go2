from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class LITE3RoughCfg( LeggedRobotCfg ):
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.40] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
              # ---------------- front left (FL) ----------------
            'FL_HipX_joint':  0.0,   # hip ab/ad
            'FL_HipY_joint': -0.8,   # hip flex/ext (thigh)
            'FL_Knee_joint':  1.6,   # knee (calf)

            # ---------------- front right (FR) ----------------
            'FR_HipX_joint':  0.0,
            'FR_HipY_joint': -0.8,
            'FR_Knee_joint':  1.6,

            # ---------------- hind left (HL) == Go1 RL ----------------
            'HL_HipX_joint':  0.0,
            'HL_HipY_joint': -0.8,
            'HL_Knee_joint':  1.6,

            # ---------------- hind right (HR) == Go1 RR ----------------
            'HR_HipX_joint':  0.0,
            'HR_HipY_joint': -0.8,
            'HR_Knee_joint':  1.6,   

            # 'FL_hip_joint': 0.1,   # [rad]
            # 'RL_hip_joint': 0.1,   # [rad]
            # 'FR_hip_joint': -0.1 ,  # [rad]
            # 'RR_hip_joint': -0.1,   # [rad]

            # 'FL_thigh_joint': 0.8,     # [rad]
            # 'RL_thigh_joint': 1.,   # [rad]
            # 'FR_thigh_joint': 0.8,     # [rad]
            # 'RR_thigh_joint': 1.,   # [rad]

            # 'FL_calf_joint': -1.5,   # [rad]
            # 'RL_calf_joint': -1.5,    # [rad]
            # 'FR_calf_joint': -1.5,  # [rad]
            # 'RR_calf_joint': -1.5,    # [rad]
        }

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 30.}
        damping = {'joint': 1.}
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        hip_reduction = 0.5  # scales HipX joints down to an effective 0.125
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/lite3/urdf/lite3.urdf'
        name = "lite3"
        foot_name = "FOOT"
        penalize_contacts_on = ["THIGH", "SHANK"]
        terminate_after_contacts_on = ["TORSO"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
  
    class rewards( LeggedRobotCfg.rewards ):
        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 1. # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.35 #0.37
        max_contact_force = 100. # forces above this value are penalized
        clearance_height_target = 0.09 #-0.20
        feet_height_target = 0.05
        class scales( LeggedRobotCfg.rewards.scales ):
            termination = -0.0
            tracking_lin_vel = 1.0 #1.5
            tracking_ang_vel = 0.6 #0.8
            base_height = -1.0 
                       
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -0.2

            dof_acc = -2.5e-7
            joint_power = -2.5e-5
            power_distribution = 0.0

            feet_height = -0.0
            foot_clearance = -0.08
            feet_air_time = 0.1 #0.2

            action_rate = -0.01
            smoothness = -0.01
            hip_pos = -0.3
            joint_deviation = -0.05
            foot_mirror = -0.0

            

            collision = -0.5
            feet_stumble = -1.2 #-1.0
            foot_slide = -0.05
            stand_still = -0.0 #-0.05

            torques = -0.0
            dof_vel = -0.0
            dof_pos_limits = -0.0 #-0.2
            dof_vel_limits = -0.0 #-0.05
            torque_limits =  -0.0 #-0.03

class LITE3RoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'rough_lite3'

  
