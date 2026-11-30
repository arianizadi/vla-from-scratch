"""The AR4 rig as the simulation assumes it: every value here is a guess, not a measurement, kept in one place so that
measured values replace them in one edit (lab notebook, "Moving to the AR4", unmeasured assumptions).

  WORKSPACE_SHIFT   the work area (the plant's stand, the objects' area) moved this far along the robot's x from the
                    Panda's layout: the plant's stand 45 cm in front of the base, where joint 1 near zero points the
                    arm (square to the base's front).
  FRONT_CAMERA_*    the front camera: the Panda's, moved with the work area (no real camera's pose was measured).
  GRIPPER_CLOSE_S   seconds the servo gripper takes from fully open to shut.
  READY             deployment: the real arm starts at its home pose (pointing to the side); a scripted move takes it to
                    the ready pose in front (the home posture turned on joint 1 toward the work area, arm.Arm.q_front)
                    and the policy is handed the arm there. Training data and evaluations start from random poses in
                    front instead (expert.random_start); eval.py --ready_start runs the scripted move.
"""

WORKSPACE_SHIFT = -0.10  # metres along x
FRONT_CAMERA_POS = (1.05, -0.55, 0.62)  # metres, world (the robot's base frame)
FRONT_CAMERA_AIM = (0.32, 0.0, 0.10)  # the point it looks at
FRONT_CAMERA_FOVY = 45.0  # degrees
GRIPPER_CLOSE_S = 0.4
READY_JOINT_SPEED = 0.8  # rad/s of the scripted move from home to the ready pose
