"""MuJoCo's renderer on the CPU (Mesa's llvmpipe through EGL's surfaceless platform), for machines whose GPUs are
busy: the replay and the alignment check then need no GPU. Call use_software_gl() before anything imports mujoco's
renderer (it sets the EGL vendor to Mesa for this process)."""

import os

MESA_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
EGL_PLATFORM_SURFACELESS_MESA = 0x31DD


def use_software_gl():
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = MESA_VENDOR
    os.environ["EGL_PLATFORM"] = "surfaceless"
    os.environ.setdefault("LP_NUM_THREADS", "2")  # llvmpipe would start a thread per core
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    import mujoco.egl as megl
    from OpenGL import EGL

    def surfaceless():
        display = EGL.eglGetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA, EGL.EGL_DEFAULT_DISPLAY, None)
        EGL.eglInitialize(display, None, None)
        return display

    megl.create_initialized_egl_device_display = surfaceless


def blender_env(device, gpu=None):
    """The environment for a Blender process: on the CPU no GPU visible (Cycles would otherwise probe every GPU of
    the machine, 48 s and a context on each), on a GPU only that one."""
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if device != "CPU" and gpu is None:
        raise ValueError("name the GPU to render on")
    env["CUDA_VISIBLE_DEVICES"] = "" if device == "CPU" else str(gpu)
    return env
