# Annin Robotics AR4 (MK3) with the AR4 servo gripper

The meshes in `meshes/` are copied without modification from
`annin_ar4_description/meshes/ar4_mk3/` and `.../ar4_gripper/` in
[ar4_ros_driver](https://github.com/ycheng517/ar4_ros_driver), revision
`4b88db1c924515f7ce343105d46a637ecf2d7659`. That repository's MIT license
(Copyright (c) 2021 Dexter Ong) is in `LICENSE`.

`ar4.xml` is a hand transcription of the same package's URDF macros into MJCF:

| From | What |
|---|---|
| `urdf/ar_macro.xacro` | link frames, joint axes, masses and inertias |
| `config/mk3.yaml` | joint limits (MK3) |
| `urdf/ar_gripper_macro.xacro` | gripper base, two slide jaws (14 mm each), the mimic coupling |

Changes made for simulation:

- **Position actuators.** The real arm's controller takes joint targets, so the
  sim does too. The gains are set by feel, not measured.
- **Self-contact.** Links collide with the world and with each other, except the
  pairs whose convex hulls overlap (the base and link 1 by 10 cm, and so on: the
  `<contact><exclude>` list).
- **Gripper.** Each jaw's finger face is a box pad (`left_jaw_pad`,
  `right_jaw_pad`: 5 x 18 x 21 mm, measured from the jaw meshes, which are drawn
  only). One actuator, `gripper`, takes a command in 0..1, 0 = open (28.8 mm),
  1 = shut, as the simulation's AR4 interface expects (`sim/pickup/robot.py`).
  The second jaw follows through an equality constraint. The force limit of 12 N
  is assumed, not measured.
- **Additions.** A `tcp` site 61.2 mm out from the flange (3 mm behind the
  fingertips), a generic `wrist` camera, and a `home` keyframe (the tool pointing
  straight down 30 cm in front of the base, 20 cm up: a generic pose).

The joint frame is the URDF's, not a real arm's firmware frame: joint angles from
this model do not transfer to a real AR4. It is no longer the default: the real
arm's calibrated model, in its firmware frame, is (`../../ar4_calibrated/`). Use
this stand-in with `PICKUP_ARM_XML=sim/pickup/assets/third_party/annin_ar4/ar4.xml`,
or point `PICKUP_ARM_XML` at a model of your own arm with the same names (see
`sim/pickup/robot.py`).
