import numpy as np
import time

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.utils.crc import CRC

import sys



import struct



class G1_Interface:

    class MotorMode:
        PR = 0  # Series Control for Pitch/Roll Joints
        AB = 1  # Parallel Control for A/B Joints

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

    def __init__(self, network_interface) -> None:
        
        # Initialize DDS communication
        ChannelFactoryInitialize(0, network_interface)

        # init standard params
        self.rc = self.RemoteController()
        self.mode_pr_ = self.MotorMode.PR
        self.mode_machine_ = 0
        self.default_control_dt = 0.02
        self.num_dof = 29
        self.default_dof_kp = np.array([100, 100, 100, 150, 40, 40, # left_leg
                            100, 100, 100, 150, 40, 40, # right_leg
                            300, 300, 300, # waist
                            100, 100, 50, 50, 20, 20, 20, # left_hand
                            100, 100, 50, 50, 20, 20, 20, # right_hand
                            ])
        self.default_dof_kd = np.array([2, 2, 2, 4, 2, 2, # left_leg
                            2, 2, 2, 4, 2, 2, # right_leg
                            3, 3, 3, # waist
                            2, 2, 2, 2, 1, 1, 1, # left_hand
                            2, 2, 2, 2, 1, 1, 1, # right_hand
                            ])
        self.default_dof_pos = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, # left_leg
                                -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, # right_leg
                                0.0, 0.0, 0.0, # waist
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_hand
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_hand
                                ])
        self.default_dof_vel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_leg
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_leg
                                0.0, 0.0, 0.0, # waist
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_hand
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_hand
                                ])
        self.default_dof_tau = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_leg
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_leg
                                0.0, 0.0, 0.0, # waist
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # left_hand
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # right_hand
                                ])

        # init msg types
        self.low_state = unitree_hg_msg_dds__LowState_()
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()

        self.lowcmd_publisher_ = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher_.Init()

        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateHandler, 10)

        # wait for the subscriber to receive data
        while self.low_state.tick == 0:
            time.sleep(self.default_control_dt)
        print("Successfully connected to the robot.")

        # init cmd (need to update mode_machine after receiving state?)
        self.low_cmd.mode_machine = self.mode_machine_
        self.low_cmd.mode_pr = self.mode_pr_
        size = len(self.low_cmd.motor_cmd)
        for i in range(size):
            self.low_cmd.motor_cmd[i].mode = 1 # enable motos
            self.low_cmd.motor_cmd[i].q = 0
            self.low_cmd.motor_cmd[i].qd = 0
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    def LowStateHandler(self, msg: LowState_):
        self.low_state = msg
        self.mode_machine_ = self.low_state.mode_machine
        self.rc.set(self.low_state.wireless_remote)

    def send_cmd(self):
        self.low_cmd.crc = CRC().Crc(self.low_cmd)
        self.lowcmd_publisher_.Write(self.low_cmd)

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

    def zero_torque_state(self):
        print("Enter zero torque state.")
        print("Waiting for the start signal...")
        while self.rc.button_data[self.rc.KeyMap.start] != 1:            
            self.set_zero_torque_cmd()
            self.send_cmd()
            time.sleep(self.default_control_dt)

    def move_to_default_pos(self):
        print("Moving to default pos.")
        # move time 2s
        total_time = 2
        num_step = int(total_time / self.default_control_dt)
       
        # record the current pos
        init_dof_pos = [self.low_state.motor_state[i].q for i in range(self.num_dof)]
        
        # move to default pos
        for t in range(num_step):
            alpha = t / num_step
            for i in range(self.num_dof):
                self.low_cmd.motor_cmd[i].q = init_dof_pos[i] * (1 - alpha) + self.default_dof_pos[i] * alpha
                self.low_cmd.motor_cmd[i].qd = 0
                self.low_cmd.motor_cmd[i].kp = self.default_dof_kp[i]
                self.low_cmd.motor_cmd[i].kd = self.default_dof_kd[i]
                self.low_cmd.motor_cmd[i].tau = 0
            self.send_cmd()
            time.sleep(self.default_control_dt)

    def hanger_boot_sequence(self):
        print('Entered zero torque state')
        print('Ensure robot is hanging off the ground, and limbs are not tangled.')
        print("Press 'up' to move to default position")
        while self.rc.button.up != 1:
            self.set_zero_torque_cmd()
            self.send_cmd()
            time.sleep(self.default_control_dt)

        self.move_to_default_pos()
        print('Holding default pos')
        print('Lower robot to operational height.')
        print("Press 'start' to move to finish boot sequence and continue")
        while self.rc.button.start != 1:
            self.set_default_pos_cmd()
            self.send_cmd()
            time.sleep(self.default_control_dt)
        


    def get_proprioceptive_state(self):
        self.dof_pos = np.array([self.low_state.motor_state[i].q for i in range(self.num_dof)])
        self.dof_vel = np.array([self.low_state.motor_state[i].dq for i in range(self.num_dof)])
        self.dof_acc = np.array([self.low_state.motor_state[i].ddq for i in range(self.num_dof)])
        self.dof_tau = np.array([self.low_state.motor_state[i].tau_est for i in range(self.num_dof)])
        self.root_quat = np.array(self.low_state.imu_state.quaternion) # w,x,y,z
        self.root_ang_vel = np.array(self.low_state.imu_state.gyroscope)
        return self.dof_pos, self.dof_vel, self.dof_acc, self.dof_tau, self.root_quat, self.root_ang_vel

    

    

if __name__ == "__main__": 

    g1 = G1_Interface(network_interface='enp2s0')

    g1.hanger_boot_sequence()

    while True:
        dof_pos, dof_vel, dof_acc, dof_tau, root_quat, root_ang_vel = g1.get_proprioceptive_state()
        g1.set_damping_cmd()
        g1.send_cmd()

        if g1.rc.button.select == 1:
            sys.exit()





