#!/usr/bin/env bash
# Sets up headless Vulkan + SAPIEN + MPLib + RoboTwin 2.0 simulator assets (NO CuRobo required!)
set -euo pipefail

WORK_DIR="/content/jepa_work"
RT_DIR="$WORK_DIR/RoboTwin"

echo "[EVAL_SETUP] Installing Vulkan runtime & SAPIEN/MPLib..."
apt-get update -qq
apt-get install -y -qq libvulkan1 mesa-vulkan-drivers vulkan-tools libgl1 libglib2.0-0 ffmpeg

# Ensure NVIDIA headless Vulkan ICD exists for SAPIEN on Colab A100
mkdir -p /etc/vulkan/icd.d /usr/share/vulkan/icd.d
if [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
  cat <<'EOF' > /etc/vulkan/icd.d/nvidia_icd.json
{
    "file_format_version" : "1.0.0",
    "ICD": {
        "library_path": "libGLX_nvidia.so.0",
        "api_version" : "1.3"
    }
}
EOF
fi
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json

pip install -q sapien mplib gymnasium transforms3d open3d trimesh toppra imageio imageio-ffmpeg

if [ ! -d "$RT_DIR" ]; then
  git clone --depth 1 https://github.com/RoboTwin-Platform/RoboTwin.git "$RT_DIR"
fi

echo "[EVAL_SETUP] Verifying headless SAPIEN Vulkan render..."
python3 -c "
import sapien
scene = sapien.Scene()
scene.set_timestep(1/100)
scene.add_ground(0)
scene.set_ambient_light([0.5, 0.5, 0.5])
cam = scene.add_camera('test', 256, 256, 1.0, 0.01, 100.0)
scene.update_render()
cam.take_picture()
rgba = cam.get_picture('Color')
print('SAPIEN HEADLESS RENDER OK! shape=', rgba.shape, 'mean=', float(rgba.mean()))
"
