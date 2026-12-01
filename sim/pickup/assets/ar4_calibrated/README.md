# The real AR4's calibrated model (the default AR4)

`ar4.xml` is the Annin AR4 MK3 with its servo gripper and the R2 wrist-camera mount, as calibrated on the real arm
this project deploys to. Its joint frame is **the arm's firmware frame**: joint angles from this model (radians here)
are the real arm's numbers (degrees on the arm), with no sign flip or offset. `sim/pickup/robot.py` loads it by default
(`PICKUP_ARM_XML` overrides it).

| | |
|---|---|
| `ar4.xml` | the default: jaw pads over the full jaw face (21 mm deep, 5 x 20 mm) |
| `ar4_pads6mm.xml` | the same arm with 6 mm pads on the fingertips' last 6 mm (the first AR4 collections were drawn with it; they replay only with this file) |
| `meshes/` | link, motor, cover and gripper meshes; `meshes/wrist_mount_r2/` the wrist-camera mount (adapter, bracket, camera and connector envelopes) |

Calibration values in the model (firmware frame, degrees): joint ranges J1 -170..170, J2 -38.2..90, J3 -56..180,
J4 -170..170, J5 -125..88, J6 0..325 (J6 measured from its limit switch); the `home` keyframe -95, 35, 15, 0, 40, 200
(the arm pointing to the side, clear of the work area; deployment moves it to the ready pose in front, `rig.py`
READY). The wrist camera (`wrist`, fovy 51) sits where the R2 mount holds it. The joint ranges come from the real
arm's step-per-degree calibration; joint signs of J2, J3, J5 and J6 and J6's offset are not yet verified on the arm
(the bench check is in the real-arm test plan).

Actuator gains, the gripper's force limit and the jaws' travel timing are simulation settings, not measurements.
The model name is `ar4_mk3_calibrated`; collections record the file's SHA-256 (`rerender.py` checks it).

## Licences

- The arm and gripper meshes derive from `annin_ar4_description` in
  [ar4_ros_driver](https://github.com/ycheng517/ar4_ros_driver) (MIT, Copyright (c) 2021 Dexter Ong:
  `LICENSE-ar4_ros_driver`); the gripper meshes are byte-identical to that package's, the arm's are split into
  link, motor and cover parts.
- The R2 wrist-camera mount meshes (`meshes/wrist_mount_r2/`) were drawn for this arm by its owners and are published
  here with their permission under this repository's licence.

The upstream stand-in (`../third_party/annin_ar4/`, the URDF's joint frame, not a real arm's) stays available:
`PICKUP_ARM_XML=sim/pickup/assets/third_party/annin_ar4/ar4.xml`.
