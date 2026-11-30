"""The AR4 rig as the simulation assumes it: every value here is a guess, not a measurement, kept in one place so that
measured values replace them in one edit (lab notebook, "Moving to the AR4", unmeasured assumptions).

  WORKSPACE_SHIFT   the work area (the plant's stand, the objects' area) moved this far along the robot's x from the
                    Panda's layout: the plant's stand 45 cm in front of the base, where joint 1 near zero points the
                    arm (square to the base's front).
  FRONT_CAMERA_*    the front camera: the Panda's, moved with the work area (no real camera's pose was measured).
  PICK_CAMERA_*     the front camera on the pick-up tasks: nearer the objects (the same camera, framed for small
                    objects; the plant tasks keep FRONT_CAMERA_*).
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
# the pick-up tasks' front camera: closer to the objects' area, so that the 20 mm objects are about 10 pixels across at
# 224 (from the plant's camera, 1 m off, they were 4 to 6, and the first policies closed a median 45 mm from them)
PICK_CAMERA_POS = (0.80, -0.38, 0.48)
PICK_CAMERA_AIM = (0.40, 0.0, 0.0)
PICK_CAMERA_FOVY = 42.0
GRIPPER_CLOSE_S = 0.4
READY_JOINT_SPEED = 0.8  # rad/s of the scripted move from home to the ready pose

# The renderer's near clip plane in metres (the AR4 scenes; the Panda's keep MuJoCo's default, about 5 cm). Not an
# unmeasured guess like the rest of this file: a real camera sees everything in front of its lens, and the wrist camera
# comes within 2 to 5 cm of the bench at every grip. Collections made before it (until 2026-11-30) drew the floor
# through the bench in those wrist frames.
NEAR_CLIP_M = 0.002
