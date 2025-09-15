import numpy as np
import time

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.utils.crc import CRC

import mujoco
import mujoco.viewer
import threading
import time
import numpy as np
from pathlib import Path

import sys



import struct

import pinocchio



class G1_Mj_Interface:   

    class G1JointIndex:
        LeftHipPitch = 0
        LeftHipRoll = 1
        LeftHipYaw = 2
        LeftKnee = 3
        LeftAnklePitch = 4
        LeftAnkleB = 4
        LeftAnkleRoll = 5
        LeftAnkleA = 5
        RightHipPitch = 6
        RightHipRoll = 7
        RightHipYaw = 8
        RightKnee = 9
        RightAnklePitch = 10
        RightAnkleB = 10
        RightAnkleRoll = 11
        RightAnkleA = 11
        WaistYaw = 12
        WaistRoll = 13  # NOTE: INVALID for g1 23dof/29dof with waist locked
        WaistA = 13  # NOTE: INVALID for g1 23dof/29dof with waist locked
        WaistPitch = 14  # NOTE: INVALID for g1 23dof/29dof with waist locked
        WaistB = 14  # NOTE: INVALID for g1 23dof/29dof with waist locked
        LeftShoulderPitch = 15
        LeftShoulderRoll = 16
        LeftShoulderYaw = 17
        LeftElbow = 18
        LeftWristRoll = 19
        LeftWristPitch = 20  # NOTE: INVALID for g1 23dof
        LeftWristYaw = 21  # NOTE: INVALID for g1 23dof
        RightShoulderPitch = 22
        RightShoulderRoll = 23
        RightShoulderYaw = 24
        RightElbow = 25
        RightWristRoll = 26
        RightWristPitch = 27  # NOTE: INVALID for g1 23dof
        RightWristYaw = 28  # NOTE: INVALID for g1 23dof

  
        def __init__(self):
            self.lx = 0
            self.ly = 0
            self.rx = 0
            self.ry = 0
            self.button_data = [0] * 16
            self.button = self.Button()

        def set(self, data):
            # wireless_remote
            keys = struct.unpack("H", data[2:4])[0]
            for i in range(16):
                self.button_data[i] = (keys & (1 << i)) >> i
            self.lx = struct.unpack("f", data[4:8])[0]
            self.rx = struct.unpack("f", data[8:12])[0]
            self.ry = struct.unpack("f", data[12:16])[0]
            self.ly = struct.unpack("f", data[20:24])[0]
            self.button.R1 = self.button_data[0]
            self.button.L1 = self.button_data[1]
            self.button.start = self.button_data[2]
            self.button.select = self.button_data[3]
            self.button.R2 = self.button_data[4]
            self.button.L2 = self.button_data[5]
            self.button.F1 = self.button_data[6]
            self.button.F2 = self.button_data[7]
            self.button.A = self.button_data[8]
            self.button.B = self.button_data[9]
            self.button.X = self.button_data[10]
            self.button.Y = self.button_data[11]
            self.button.up = self.button_data[12]
            self.button.right = self.button_data[13]
            self.button.down = self.button_data[14]
            self.button.left = self.button_data[15]

        class Button:
            R1 = 0
            L1 = 0
            start = 0
            select = 0
            R2 = 0
            L2 = 0
            F1 = 0
            F2 = 0
            A = 0
            B = 0
            X = 0
            Y = 0
            up = 0
            right = 0
            down = 0
            left = 0    

        class KeyMap:
            R1 = 0
            L1 = 1
            start = 2
            select = 3
            R2 = 4
            L2 = 5
            F1 = 6
            F2 = 7
            A = 8
            B = 9
            X = 10
            Y = 11
            up = 12
            right = 13
            down = 14
            left = 15

    class RemoteController:
        def __init__(self):
            self.lx = 0
            self.ly = 0
            self.rx = 0
            self.ry = 0
            self.button_data = [0] * 16
            self.button = self.Button()
            self.button.R1 = 0
            self.button.L1 = 0
            self.button.start = 0
            self.button.select = 0
            self.button.R2 = 0
            self.button.L2 = 0
            self.button.F1 = 0
            self.button.F2 = 0
            self.button.A = 0
            self.button.B = 0
            self.button.X = 0
            self.button.Y = 0
            self.button.up = 0
            self.button.right = 0
            self.button.down = 0
            self.button.left = 0

        class Button:
            R1 = 0
            L1 = 0
            start = 0
            select = 0
            R2 = 0
            L2 = 0
            F1 = 0
            F2 = 0
            A = 0
            B = 0
            X = 0
            Y = 0
            up = 0
            right = 0
            down = 0
            left = 0    

        class KeyMap:
            R1 = 0
            L1 = 1
            start = 2
            select = 3
            R2 = 4
            L2 = 5
            F1 = 6
            F2 = 7
            A = 8
            B = 9
            X = 10
            Y = 11
            up = 12
            right = 13
            down = 14
            left = 15

    def __init__(self) -> None:     

        
        # init mujoco
        self.g1_xml_path = str(Path(__file__, '../g1_description/g1_29dof_mod.xml').resolve())
        self.MjModel = mujoco.MjModel.from_xml_path(self.g1_xml_path)
        self.MjData = mujoco.MjData(self.MjModel)
        self.running = True
        self.lock = threading.Lock()
        self.t = threading.Thread(target=self.mj_thread, daemon=True)
        self.t.start()   
        time.sleep(0.1) # let gl window open

        # defaults
        self.num_dof=29
        # self.num_dof=12
        # self.num_dof=23
        self.default_dof_kp = [100, 100, 100, 150, 40, 40, # left_leg
                            100, 100, 100, 150, 40, 40, # right_leg
                            300, 300, 300, # waist
                            100, 100, 50, 50, 20, 20, 20, # left_hand
                            100, 100, 50, 50, 20, 20, 20, # right_hand
                            ]
        self.default_dof_kd = [2, 2, 2, 4, 2, 2, # left_leg
                            2, 2, 2, 4, 2, 2, # right_leg
                            3, 3, 3, # waist
                            2, 2, 2, 2, 1, 1, 1, # left_hand
                            2, 2, 2, 2, 1, 1, 1, # right_hand
                            ]
        self.default_dof_pos = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, # left_leg
                                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, # right_leg
                                0.0, 0.0, 0.0, # waist
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_hand
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_hand
                                ]
        self.default_dof_vel = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_leg
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_leg
                                0.0, 0.0, 0.0, # waist
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_hand
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_hand
                                ]
        self.default_dof_tau = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_leg
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_leg
                                0.0, 0.0, 0.0, # waist
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_hand
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_hand
                                ]

        # init low_cmd
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_cmd.mode_machine = 0
        self.low_cmd.mode_pr = 0
        size = len(self.low_cmd.motor_cmd)
        for i in range(size):
            self.low_cmd.motor_cmd[i].mode = 1 # enable motos
            self.low_cmd.motor_cmd[i].q = 0
            self.low_cmd.motor_cmd[i].qd = 0
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

        # init pinnochio
        self.pinModel = pinocchio.buildModelFromUrdf('/home/mohitjavale/g1_deploy/g1_description/g1_29dof.urdf')

        self.rc = self.RemoteController()

    def mj_thread(self):
        # blocking
        # self.viewer = mujoco.viewer.launch(self.MjModel, self.MjData)  # blocks until window closes

        self.viewer = mujoco.viewer.launch_passive(self.MjModel, self.MjData)
        while threading.main_thread().is_alive() and self.viewer.is_running():
            step_start = time.time()
            dof_pos, dof_vel, dof_acc, dof_tau, root_quat, root_ang_vel = self.get_proprioceptive_state()
            dof_pos = np.array(dof_pos)
            dof_vel = np.array(dof_vel)
            target_dof_pos = np.array([self.sent_low_cmd.motor_cmd[i].q for i in range(self.num_dof)] )
            target_dof_vel = np.array([self.sent_low_cmd.motor_cmd[i].qd for i in range(self.num_dof)] )
            kp = np.array([self.sent_low_cmd.motor_cmd[i].kp for i in range(self.num_dof)] )
            kd = np.array([self.sent_low_cmd.motor_cmd[i].kd for i in range(self.num_dof)] )
            calculated_torque = (target_dof_pos - dof_pos) * kp + (target_dof_vel - dof_vel) * kd

            with self.lock:
                self.MjData.ctrl = calculated_torque
            mujoco.mj_step(self.MjModel, self.MjData)  # step physics
            self.viewer.sync()  # update viewer
            time_until_next_step = self.MjModel.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
        self.running = False
        self.viewer.close()
    
    def get_proprioceptive_state(self):
        with self.lock:
            dof_pos = self.MjData.qpos[7:]  # cube x, y, z
            dof_vel = self.MjData.qvel[6:]
            dof_acc = self.MjData.qacc[6:]
            dof_tau = (self.MjData.qfrc_actuator + self.MjData.qfrc_passive + self.MjData.qfrc_bias + self.MjData.qfrc_constraint)[6:]
            root_quat = self.MjData.qpos[3:7]
            root_ang_vel = self.MjData.qvel[3:6]
        return dof_pos, dof_vel, dof_acc, dof_tau, root_quat, root_ang_vel
    
    def send_cmd(self):
        self.sent_low_cmd = self.low_cmd
   
    def set_custom_cmd(self, pos=None, vel=None, kp=None, kd=None, tau=None):
        pos = self.default_dof_pos if pos is None else pos
        vel = self.default_dof_vel if vel is None else vel
        kp = self.default_dof_kp if kp is None else kp
        kd = self.default_dof_kd if kd is None else kd
        tau = self.default_dof_tau if tau is None else tau
        for i in range(self.num_dof):
            self.low_cmd.motor_cmd[i].q = pos[i]
            self.low_cmd.motor_cmd[i].qd = vel[i]
            self.low_cmd.motor_cmd[i].kp = kp[i]
            self.low_cmd.motor_cmd[i].kd = kd[i]
            self.low_cmd.motor_cmd[i].tau = tau[i]
    
    def set_zero_torque_cmd(self):
        for i in range(len(self.low_cmd.motor_cmd)):
            self.low_cmd.motor_cmd[i].q = 0
            self.low_cmd.motor_cmd[i].qd = 0
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    def set_damping_cmd(self):
        for i in range(len(self.low_cmd.motor_cmd)):
            self.low_cmd.motor_cmd[i].q = 0
            self.low_cmd.motor_cmd[i].qd = 0
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 8
            self.low_cmd.motor_cmd[i].tau = 0    
    
    def set_default_pos_cmd(self):
        for i in range(self.num_dof):
            self.low_cmd.motor_cmd[i].q = self.default_dof_pos[i]
            self.low_cmd.motor_cmd[i].qd = 0
            self.low_cmd.motor_cmd[i].kp = self.default_dof_kp[i]
            self.low_cmd.motor_cmd[i].kd = self.default_dof_kd[i]
            self.low_cmd.motor_cmd[i].tau = 0

    def hanger_boot_sequence(self):
        with self.lock:
            # import ipdb; ipdb.set_trace()
            mujoco.mj_resetData(self.MjModel, self.MjData)
            self.MjData.qpos[2] = 0.893


    def get_fk(self, pos):
        pass



       


  

if __name__ == "__main__": 

    g1 = G1_Mj_Interface()

    g1.hanger_boot_sequence()

    while True:
        dof_pos, dof_vel, dof_acc, dof_tau, root_quat, root_ang_vel = g1.get_proprioceptive_state()
        time.sleep(0.01)
        g1.set_default_pos_cmd()
        # g1.set_zero_torque_cmd()
        # g1.set_damping_cmd()
        g1.send_cmd()

    #     if g1.rc.button.select == 1:
    #         sys.exit()






