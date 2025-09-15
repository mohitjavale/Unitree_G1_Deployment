from g1_interface import G1_Interface
from g1_mujoco_interface import G1_Mj_Interface
import sys
import numpy as np
import torch
import time

# init interface
# g1 = G1_Interface(network_interface='enp2s0') # for actual robot
g1 = G1_Mj_Interface() # for mujoco sim

# init boot 
# enters zero torque state, press up to move to to default pos, press start to continue 
g1.hanger_boot_sequence()

# can change kp, kd, default_pos, etc as per polic requirements here
recording_file = np.load('state_action_data.npz')
recorded_actions = recording_file['actions']
control_dt = 0.02
counter = 0    

g1.default_dof_kp = [40, 100, 40, 100, 28, 28, # left_leg
                    40, 100, 40, 100, 28, 28, # right_leg
                    28, 28, 40, # waist
                    14, 14, 14, 14, 14, 16, 16, # left_hand
                    14, 14, 14, 14, 14, 16, 16, # right_hand
                    ]

g1.default_dof_kd = [2.5, 6.3, 2.5, 6.3, 2, 2, # left_leg
                    2.6, 6.3, 2.5, 6.3, 2, 2, # right_leg
                    2, 2, 2.5, # waist
                    1, 1, 1, 1, 1, 1, 1, # left_hand
                    1, 1, 1, 1, 1, 1, 1, # right_hand
                    ]

g1.effort_limit_sim =   [88, 139, 88, 139, 50, 50, # left_leg
                        88, 139, 88, 139, 50, 50, # right_leg
                        50, 50, 88, # waist
                        25, 25, 25, 25, 25, 5, 5, # left_hand
                        25, 25, 25, 25, 25, 5, 5, # right_hand
                        ]


while True:

    counter += 1

    action = recorded_actions[counter, 0, :]

    # target_dof_pos = action
    actions_scale = 0.25 * np.array(g1.effort_limit_sim)/np.array(g1.default_dof_kp)
    # target_dof_pos = action * actions_scale
    target_dof_pos = g1.default_dof_pos + action * actions_scale
    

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
