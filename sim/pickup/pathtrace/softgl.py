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


def gpu_uuid(index):
    """The UUID of the GPU nvidia-smi numbers `index` (CUDA's own numbering skips a GPU that has faulted, so an
    index in CUDA_VISIBLE_DEVICES can name another GPU or none; a UUID cannot)."""
    import subprocess

    if str(index).startswith("GPU-"):
        return str(index)
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout
    for line in out.splitlines():
        i, uuid = (x.strip() for x in line.split(","))
        if i == str(index):
            return uuid
    raise ValueError(f"no GPU {index}")


def blender_env(device, gpu=None):
    """The environment for a Blender process: on the CPU no GPU visible (Cycles would otherwise probe every GPU of
    the machine, 48 s and a context on each), on a GPU only that one (by UUID)."""
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if device != "CPU" and gpu is None:
        raise ValueError("name the GPU to render on")
    env["CUDA_VISIBLE_DEVICES"] = "" if device == "CPU" else gpu_uuid(gpu)
    # Cycles' OptiX kernels are compiled by the driver once and kept in its cache; the default cache (256 MB, shared
    # with every CUDA program of the account) evicts them, and each Blender process then compiles for minutes
    env.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))
    env.setdefault("OPTIX_CACHE_MAXSIZE", str(8 << 30))
    if os.environ.get("PATHTRACE_CUDA_CACHE"):
        env["CUDA_CACHE_PATH"] = os.environ["PATHTRACE_CUDA_CACHE"]
    return env


NO_THP = (
    "import ctypes, os, sys; ctypes.CDLL('libc.so.6').prctl(41, 1, 0, 0, 0); os.execv(sys.argv[1], sys.argv[1:])"
)


def no_thp(cmd):
    """`cmd` run with transparent huge pages off (prctl PR_SET_THP_DISABLE, inherited, no privileges needed).
    Blender's allocator asks for huge pages; on a machine whose memory is fragmented the kernel then compacts memory
    at every fault: a bare `blender -b` took 150 s, all of it in the kernel, and the render processes spent 93% of
    their time there with the GPU idle. Without huge pages it starts in 0.6 s."""
    import sys

    return [sys.executable, "-I", "-c", NO_THP, *cmd]
