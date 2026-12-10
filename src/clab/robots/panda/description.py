"""Ordered names and frames of the Franka Emika Panda robot model."""

JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "finger_joint1",
    "finger_joint2",
)
ARM_JOINTS = JOINTS[:7]
FINGER_JOINTS = JOINTS[7:]
ROOT_BODY = "link0"
EE_BODY = "link7"
FINGER_BODIES = ("left_finger", "right_finger")
RIGID_BODIES = (
    "link0",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "hand",
    "left_finger",
    "right_finger",
)
COLLISION_GEOMS = (
    "link0_collision",
    "link1_collision",
    "link2_collision",
    "link3_collision",
    "link4_collision",
    "link5_0_collision",
    "link5_1_collision",
    "link5_2_collision",
    "link6_collision",
    "link7_collision",
    "hand_collision",
    "left_finger_collision",
    "left_finger_pad_1_collision",
    "left_finger_pad_2_collision",
    "left_finger_pad_3_collision",
    "left_finger_pad_4_collision",
    "left_finger_pad_5_collision",
    "right_finger_collision",
    "right_finger_pad_1_collision",
    "right_finger_pad_2_collision",
    "right_finger_pad_3_collision",
    "right_finger_pad_4_collision",
    "right_finger_pad_5_collision",
)
FINGER_ACTUATORS = tuple(f"{joint}_position" for joint in FINGER_JOINTS)
# Fingertip pad center in link7 frame (hand at z=0.107 + fingertip pad at z=0.1029)
GRASP_OFFSET = (0.0, 0.0, 0.2099)
# Hand +Y closing axis expressed in link7 frame (hand is rotated -45 deg around Z)
GRIPPER_CLOSING_AXIS = (0.70710678, 0.70710678, 0.0)

HOME = (0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.7854, 0.04, 0.04)
GRASP_SITE = "grasp_point"
BASE_X_OFFSET = -0.10  # Shift Panda base 10 cm back so workspace [0.2, 0.5] is in sweet spot
