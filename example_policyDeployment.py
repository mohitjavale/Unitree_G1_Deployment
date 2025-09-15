from g1_interface import G1_Interface
from g1_mujoco_interface import G1_Mj_Interface
import sys
import numpy as np
import torch
import time

# init interface
# g1 = G1_Interface(network_interface='enp2s0')
g1 = G1_Mj_Interface()

# init boot 
# enters zero torque state, press up to move to to default pos, press start to continue 
g1.hanger_boot_sequence()

# can change kp, kd, default_pos, etc as per polic requirements here

# policy stuff
def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation

ang_vel_scale = 0.25
dof_pos_scale = 1.0
dof_vel_scale = 0.05
action_scale = 0.25
cmd_scale = [2.0, 2.0, 0.25]
max_cmd = [0.8, 0.5, 1.57]
num_actions = 12
num_obs = 47
control_dt = 0.02

counter = 0
cmd = np.array([0.0, 0.0, 0.0])
policy_action = np.zeros(num_actions, dtype=np.float32)

policy = torch.jit.load('/home/mohitjavale/unitree_rl_gym/logs/g1/exported/policies/policy_lstm_1.pt')

while True:

    
    # get states
    dof_pos, dof_vel, dof_acc, dof_tau, root_quat, root_ang_vel = g1.get_proprioceptive_state()

    # compute obs
    counter += 1
    gravity_orientation = get_gravity_orientation(root_quat)
    dof_pos_obs = (dof_pos - g1.default_dof_pos) * dof_pos_scale
    dof_vel_obs = dof_vel * dof_vel_scale
    ang_vel_obs = np.array(root_ang_vel) * ang_vel_scale
    period = 0.8
    count = counter * control_dt
    phase = count % period / period
    sin_phase_obs = np.sin(2 * np.pi * phase)
    cos_phase_obs = np.cos(2 * np.pi * phase)
    cmd[0] = g1.rc.ly
    cmd[1] = g1.rc.lx * -1
    cmd[2] = g1.rc.rx * -1

    obs = np.zeros(num_obs, dtype=np.float32)
    obs[:3] = ang_vel_obs
    obs[3:6] = gravity_orientation
    obs[6:9] = cmd * cmd_scale * max_cmd
    obs[9 : 9 + num_actions] = dof_pos_obs[:12]
    obs[9 + num_actions : 9 + num_actions * 2] = dof_vel_obs[:12]
    obs[9 + num_actions * 2 : 9 + num_actions * 3] = policy_action
    obs[9 + num_actions * 3] = sin_phase_obs
    obs[9 + num_actions * 3 + 1] = cos_phase_obs

    obs_tensor = torch.from_numpy(obs).unsqueeze(0)
    policy_action = policy(obs_tensor).detach().numpy().squeeze()

    action = np.concatenate([policy_action, np.zeros(17)])    
    target_dof_pos = g1.default_dof_pos + action * action_scale

    # send cmd
    g1.set_custom_cmd(pos=target_dof_pos)
    g1.send_cmd()
    time.sleep(control_dt)
    # import ipdb; ipdb.set_trace()

    # E-Stop if select is pressed
    if g1.rc.button.select == 1:
        g1.set_damping_cmd()
        g1.send_cmd()
        sys.exit()
