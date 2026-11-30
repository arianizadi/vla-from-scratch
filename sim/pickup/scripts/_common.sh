# Shared setup for the pickup-sim scripts. Sourced, not executed.
#
# By default everything runs in the repository's uv environment:
#     uv sync --group preprocessing --group sim
#
# Overrides (environment variables):
#   PICKUP_FOUNDRY_PYTHON  interpreter for training, preprocessing and the policy server
#                          (default: .venv/bin/python). May be a command with arguments, for
#                          example a container launcher: PICKUP_FOUNDRY_PYTHON="my-launcher python".
#   PICKUP_SIM_PYTHON      interpreter for the simulator side (default: same as above).
#   PICKUP_ROOT            repository path as PICKUP_FOUNDRY_PYTHON sees it (default: the repository
#                          root; set it when that interpreter runs in a container).
#   PICKUP_CPU_THREADS     CPU threads per process (default 4), see below.
#   PICKUP_GPU             GPU index, as nvidia-smi numbers them, for both compute and rendering.
#                          Use it on multi-GPU machines to run several jobs side by side, or to keep
#                          a job off GPU 0. It sets CUDA_VISIBLE_DEVICES to that GPU's UUID, so the
#                          index means what nvidia-smi shows even when a faulty GPU drops out of
#                          CUDA's count. MuJoCo 4 renders on the first CUDA-visible device, so
#                          rendering follows. The raw EGL device order can
#                          differ from nvidia-smi's, so do not set MUJOCO_EGL_DEVICE_ID by hand
#                          unless you have checked which GPU it maps to.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

if [ -n "${PICKUP_FOUNDRY_PYTHON:-}" ]; then
  read -r -a foundry_python <<< "$PICKUP_FOUNDRY_PYTHON"
elif [ -x .venv/bin/python ]; then
  foundry_python=("$PWD/.venv/bin/python")
else
  echo "No .venv found. Run: uv sync --group preprocessing --group sim   (or set PICKUP_FOUNDRY_PYTHON)" >&2
  exit 1
fi
if [ -n "${PICKUP_SIM_PYTHON:-}" ]; then
  read -r -a sim_python <<< "$PICKUP_SIM_PYTHON"
else
  sim_python=("${foundry_python[@]}")
fi
root=${PICKUP_ROOT:-$PWD}

export MUJOCO_GL=${MUJOCO_GL:-egl}

# CPU threads per process (PICKUP_CPU_THREADS, default 4). Numerical libraries start one thread per
# core by default. On a many-core machine that is hundreds of mostly spinning threads per process,
# and a dozen policy servers are enough to saturate it. The work here is GPU-bound or
# single-threaded, so a few threads lose nothing.
threads=${PICKUP_CPU_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$threads} MKL_NUM_THREADS=${MKL_NUM_THREADS:-$threads}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$threads} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-$threads}
if [ -n "${PICKUP_GPU:-}" ]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  # By UUID: when one GPU drops out of CUDA (a hardware fault), CUDA numbers the rest again and an index past it names
  # the next GPU, or none. A UUID (or anything nvidia-smi does not resolve) is passed through as it is.
  uuid=$(nvidia-smi --query-gpu=uuid -i "$PICKUP_GPU" --format=csv,noheader 2>/dev/null | grep -m1 '^GPU-')
  export CUDA_VISIBLE_DEVICES=${uuid:-$PICKUP_GPU}
fi
