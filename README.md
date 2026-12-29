<p align="center">
  <img src="icons/cuboid-surround-sphere.png" alt="Surround Vision logo" width="120">
</p>

<h1 align="center">Surround Vision for ROS 2</h1>

<p align="center">
  <strong>Real-time 360° surround view for vehicles and robots.</strong><br>
  Four fisheye cameras in, one interactive 3D scene out, on any OpenGL GPU.
</p>

<p align="center">
  <a href="https://docs.ros.org/en/jazzy/"><img alt="ROS 2 Jazzy" src="https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white"></a>
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white">
  <img alt="OpenGL 3.3 core" src="https://img.shields.io/badge/OpenGL-3.3%20core-5586A4?logo=opengl&logoColor=white">
  <img alt="CUDA not required" src="https://img.shields.io/badge/CUDA-not%20required-2ea44f">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-blue"></a>
  <a href="https://github.com/JeyP4/SurroundVisionROS2/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/JeyP4/SurroundVisionROS2?logo=github"></a>
</p>

<p align="center">
  <a href="https://discourse.openrobotics.org/t/ros-news-for-the-week-of-january-12th-2026/51866#:~:text=SurroundVisionROS2%3A%20Vehicle%20surround%2Dview%20stack"><img alt="Featured in ROS News" src="https://img.shields.io/badge/Featured%20in-ROS%20News-22314E?style=for-the-badge&logo=ros&logoColor=white"></a>
  <a href="https://www.linkedin.com/posts/jaiprkash_surroundvision-surroundcam-ros2-activity-7415036287465988096-GUQP"><img alt="LinkedIn launch post: 65K+ impressions, 700+ reactions" src="https://img.shields.io/badge/LinkedIn-65K%2B%20impressions%20%C2%B7%20700%2B%20reactions-0A66C2?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#camera-calibration">Calibration</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#controls">Controls</a> ·
  <a href="#recognition">Recognition</a>
</p>

https://github.com/user-attachments/assets/86f12873-8ef3-4b9e-bac3-4688c6c7f0d1

Surround Vision fuses four fisheye cameras into a single 3D scene around a textured model of your vehicle, and lets you orbit that scene live. It grew out of vehicle teleoperation research at **Politecnico di Milano**, where a remote driver has to understand everything around the vehicle at a glance. Since its release it has been featured in **[ROS News](#recognition)** on Open Robotics Discourse, and its launch post has drawn more than **65,000 impressions** on LinkedIn.

It runs on ordinary hardware: an OpenGL 3.3 GPU from any vendor and a CPU JPEG decoder, with no CUDA anywhere in the build. A bundled demo bag takes you from `git clone` to a running view in a few minutes.

## Why Surround Vision

| | |
|:--|:--|
| **See everything at once** | Front, left, right and rear feeds are projected onto a 3D bowl around the vehicle, so an operator reads one scene instead of four video tiles. |
| **Runs on hardware you already have** | Rendering needs only OpenGL 3.3, and decoding runs on the CPU with libturbojpeg. AMD, Intel and NVIDIA GPUs all work. |
| **Calibrate without a checkerboard** | Camera poses are solved from a handful of measured 3D points in the overlap between neighbouring cameras, with a minimum of three points per overlap. |
| **Try it before wiring anything** | A recorded demo bag and a textured vehicle model ship with the repository. |
| **Free to build on** | Apache-2.0 licensed and configured entirely through YAML, with no code changes needed to adapt topics or models. |

### Where it fits

The project started with remote driving, and the same pipeline applies to any platform that carries a ring of wide-angle cameras:

- **Teleoperation and remote driving**, where the operator needs full situational awareness from a single view.
- **Low-speed manoeuvring and parking** for cars, shuttles and delivery vehicles.
- **Mobile, agricultural, construction and legged robots** that work close to people and obstacles.
- **Offline review** of recorded multi-camera bags during development and debugging.

## Features

- **No NVIDIA GPU is required.** Any GPU with OpenGL 3.3 support will do, including AMD and Intel graphics.
- Real-time stitched surround view on a 3D bowl (flat ground rising into curved walls), with a textured, lit 3D vehicle model at the centre.
- Free virtual camera with orbit, pan, zoom, roll, auto-revolve and fullscreen.
- Works with either `sensor_msgs/msg/Image` (raw) or `sensor_msgs/msg/CompressedImage` (JPEG) inputs, selectable per camera.
- TurboJPEG-accelerated decoding with automatic OpenCV fallback when a stream is corrupted.
- Two optional auxiliary feeds (cabin and ground cameras) rendered as panels inside the scene.
- Marker-free extrinsic calibration with RViz visualisation and reprojection-error overlays.
- Standalone OBJ viewer node for inspecting vehicle meshes.
- Configuration-first: topics, decoding modes, window settings and file paths all live in YAML.

## How It Works

```mermaid
flowchart LR
    CAM["4 fisheye cameras<br/>raw or JPEG topics"] --> DEC["Decode<br/>libturbojpeg, OpenCV fallback"]
    DEC --> UND["Undistort<br/>fisheye model, cached remap tables"]
    UND --> TEX["Upload<br/>one GPU texture per camera"]
    CAL["Calibration YAML<br/>intrinsics + extrinsics"] --> BOWL["3D bowl mesh<br/>per-vertex camera mapping"]
    TEX --> REN["OpenGL 3.3 renderer"]
    BOWL --> REN
    MODEL["Vehicle model<br/>textured OBJ"] --> REN
    REN --> VIEW["Interactive 360° view"]
```

1. **Ingest.** Each camera has its own subscription with best-effort QoS. Raw topics skip straight to step 3.
2. **Decode.** JPEG frames are decoded with libturbojpeg. If a frame fails to decode, the node falls back to OpenCV for that frame.
3. **Undistort.** Frames are rectified with the OpenCV fisheye model. The remap tables are computed once at start-up from the calibration file, so the per-frame cost is a single `cv::remap`.
4. **Project.** The scene is a bowl: a flat ground disc (8 m radius by default) that curves up into walls (5 m high at 15 m). At start-up every mesh vertex is assigned to the camera that sees it best, scored by viewing direction and distance from the image centre, using the calibrated intrinsics and extrinsics.
5. **Render.** A dedicated render thread uploads only the camera textures that changed, draws the bowl and the vehicle model with GLSL 3.30 shaders, and paces the loop at roughly 60 FPS.

<table>
<tr>
<td align="center"><img src="camera_calibration/front.jpg" alt="Front camera frame" width="200"><br><sub>Front</sub></td>
<td align="center"><img src="camera_calibration/left.jpg" alt="Left camera frame" width="200"><br><sub>Left</sub></td>
<td align="center"><img src="camera_calibration/right.jpg" alt="Right camera frame" width="200"><br><sub>Right</sub></td>
<td align="center"><img src="camera_calibration/rear.jpg" alt="Rear camera frame" width="200"><br><sub>Rear</sub></td>
</tr>
</table>

<sub>Input: raw fisheye frames from the four cameras. Output: the stitched 3D view shown in the video above.</sub>

## Quick Start

**Requirements:** Ubuntu 24.04 with ROS 2 Jazzy, and a GPU with OpenGL 3.3 support.

```bash
# Clone into your workspace
cd ~/ros2_ws/src
git clone https://github.com/JeyP4/SurroundVisionROS2.git

# Install runtime dependencies
sudo apt update
sudo apt install -y \
    libopencv-dev \
    libyaml-cpp-dev \
    libglew-dev \
    libglm-dev \
    libassimp-dev \
    libturbojpeg0-dev \
    libglfw3-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    ros-jazzy-cv-bridge \
    ros-jazzy-sensor-msgs

# Build
cd ~/ros2_ws
colcon build --packages-select surround_vision --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

### Demo Run (compressed sample bag)

```bash
# Terminal 1: loop the bundled demo bag
ros2 bag play -l ~/ros2_ws/src/SurroundVisionROS2/sample_bag

# Terminal 2: start the surround view
ros2 launch surround_vision surround_vision_rover.launch.py
```

The launch file loads `config/surround_vision_compressed.yaml` by default, which subscribes to the `/v4l2/compressed` topics and enables the TurboJPEG decoding path.

### Sample Bag

A short demo bag is included so you can validate the package without any hardware:

```bash
ros2 bag info sample_bag/
```
```
Files:             sample_bag_0.mcap
Duration:          2.69 s
Messages:          176
Topics:            /frontCamera/v4l2/compressed
                   /leftCamera/v4l2/compressed
                   /rightCamera/v4l2/compressed
                   /rearCamera/v4l2/compressed
                   /insideCamera/v4l2/compressed
                   /groundCamera/v4l2/compressed
```

## ROS 2 Nodes

| Node | Executable | Purpose |
|------|------------|---------|
| `surround_vision_node` | `surround_vision_node` | Main compositor: camera ingestion, undistortion, bowl projection, surround-view rendering, 3D model overlay. |
| `fast_image_republisher` | `fast_image_republisher` | High-throughput JPEG decoding and republishing built around libturbojpeg. Reads `/<name>Camera/v4l2/compressed` and publishes `/<name>Camera/image`, which is ideal for replaying legacy JPEG bags. |
| `obj_viewer_node` | `obj_viewer_node` | Lightweight OpenGL viewer to inspect the vehicle OBJ, with orbit controls, an axes overlay and parameterised camera defaults. |

### Launch Files

| Launch file | Starts |
|-------------|--------|
| `surround_vision_rover.launch.py` | `surround_vision_node` with the selected YAML preset. |
| `fast_republisher.launch.py` | `fast_image_republisher` for all six camera streams. |
| `obj_viewer.launch.py` | `obj_viewer_node` with `config/obj_viewer.yaml`. |
| `camera_calibration.launch.py` | The extrinsic calibration script, RViz and `robot_state_publisher`. |

## Configuration

Two YAML configuration presets are provided:

- `config/surround_vision_compressed.yaml` expects JPEG (`sensor_msgs/msg/CompressedImage`) topics.
- `config/surround_vision_raw.yaml` uses raw `sensor_msgs/msg/Image` topics instead.

Each camera exposes a topic and a transport:

```yaml
front_camera.topic: "/frontCamera/v4l2/compressed"   # or "/frontCamera/image"
front_camera.transport: "compressed"                 # or "raw"
```

Switching between raw and compressed streams is as simple as editing the YAML or supplying an alternative file:

```bash
ros2 launch surround_vision surround_vision_rover.launch.py \
  config:=/path/to/surround_vision_raw.yaml
```

### Launch Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `config` | `config/surround_vision_compressed.yaml` | Parameter file for `surround_vision_node`. |
| `use_sim_time` | `false` | Use the simulation clock. |
| `log_level` | `info` | Logging level passed to `surround_vision_node`. |

### Node Parameters

`<camera>` is one of `front_camera`, `left_camera`, `right_camera`, `rear_camera`, `inside_camera` or `ground_camera`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `<camera>.topic` | See presets | Input topic. An empty topic disables the optional `inside_camera` and `ground_camera` feeds. |
| `<camera>.transport` | Follows `use_compressed_images` | `compressed` or `raw`. |
| `use_compressed_images` | `false` | Default transport for cameras that do not set one. |
| `camera_config_path` | Packaged `config/camerasParam.yaml` | Camera intrinsics and extrinsics. |
| `model_path` | Packaged `models/smartCar/smartCar.obj` | Vehicle model to render at the centre of the scene. |
| `windowed_x`, `windowed_y` | `0`, `400` | Window position when not fullscreen. |
| `windowed_width`, `windowed_height` | `480`, `400` | Window size when not fullscreen. |
| `icon_path` | Packaged `icons/cuboid-surround-sphere.png` | Window icon (PNG). |

## Camera Calibration

Surround-view accuracy is tied to **intrinsic** and **extrinsic** calibration quality. This package includes a **unified marker-free calibration system** that simplifies extrinsic parameter estimation for multi-camera setups.

<p align="center">
  <img src="camera_calibration/calibrationResults.jpg" alt="Calibrated camera frustums and calibration points around the vehicle in RViz" width="720"><br>
  <sub>Calibrated camera frustums and the measured calibration points, visualised in RViz.</sub>
</p>

### Extrinsic Calibration System

The calibration workflow in `camera_calibration/` offers:

- **No checkerboard required**: use simple 3D point measurements from overlapping camera fields of view.
- **Flexible and scalable**: a minimum of 3 points per set, with more points improving accuracy.
- **Visual validation**: debug overlays and RViz visualisation show calibration quality.
- **Automated workflow**: a single launch command performs calibration and saves the results.

**[Detailed Calibration Guide →](camera_calibration/README.md)**

The calibration system uses four point sets (FL, FR, RL, RR) corresponding to the overlapping fields of view between adjacent cameras. Measure the 3D coordinates of identifiable points and their corresponding image pixel coordinates, then run the calibration:

```bash
ros2 launch surround_vision camera_calibration.launch.py
```

Results are written to `config/camerasParam_extrinsic.yaml`, which has the same format as `config/camerasParam.yaml`. Point `camera_config_path` at it to use the new calibration.

By default the calibration reads its inputs from, and writes its results to, the installed package directory, so rebuild after editing `config/calibration_points.yaml`. To work directly in your source checkout instead, build with `--symlink-install` or pass the checkout as `package_dir`:

```bash
ros2 launch surround_vision camera_calibration.launch.py \
  package_dir:=$HOME/ros2_ws/src/SurroundVisionROS2
```

> [!NOTE]
> The calibration launch also starts RViz 2 and `robot_state_publisher`, which both ship with `ros-jazzy-desktop`. The solver works with the OpenCV 4.6 that Ubuntu 24.04 provides.

All coordinates use the vehicle frame: **X forward, Y left, Z up**, with the origin at the rear-axle centre projected onto the ground.

For intrinsic calibration, use standard OpenCV checkerboard methods or your preferred calibration pipeline. Replace the intrinsics in `config/camerasParam.yaml` with your own before running extrinsic calibration.

## Controls

**Surround viewer**

| Input | Action |
|-------|--------|
| Left drag | Orbit around the vehicle |
| Middle drag | Pan |
| Right drag or scroll | Zoom |
| <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> | Orbit (pitch and yaw) |
| <kbd>Q</kbd> / <kbd>E</kbd> | Roll |
| Arrow keys | Pan |
| <kbd>Z</kbd> / <kbd>X</kbd> | Zoom in / out |
| <kbd>Space</kbd> | Start auto-revolve around the vehicle (any manual orbit or pan stops it) |
| <kbd>F</kbd> | Toggle fullscreen |

**OBJ viewer**

| Input | Action |
|-------|--------|
| Left drag | Orbit |
| Right drag | Pan |
| Scroll | Zoom |
| <kbd>R</kbd> | Reset camera |

## Dependencies at a Glance

- ROS 2 Jazzy (`rclcpp`, `sensor_msgs`, `cv_bridge`)
- OpenGL 3.3+, GLEW, GLFW, GLM
- OpenCV
- yaml-cpp
- assimp
- libturbojpeg (optional but strongly recommended)
- bundled headers: `tiny_obj_loader`, `stb_image`

Consult `CMakeLists.txt` if you are packaging for another platform or need additional compiler flags.

## Repository Layout

```
config/                 # YAML presets (topics, window defaults, camera parameters, calibration points)
camera_calibration/     # Extrinsic calibration system (see README.md inside)
launch/                 # Launch files for the viewer, republisher, OBJ viewer and calibration
models/smartCar/        # Default vehicle OBJ + textures
sample_bag/             # Demo bag
rviz/, urdf/            # RViz layout and vehicle URDF used by the calibration workflow
include/                # Image decoder, rectilinear warper, bundled tiny_obj_loader and stb_image
src/
  surround_vision_node.cpp
  image_decoder.cpp
  fast_image_republisher_optimized.cpp
  obj_viewer_node.cpp
```

## Tips & Troubleshooting

- **Non-JPEG data on compressed topics** → The decoder logs and skips the frame, falling back to OpenCV only when TurboJPEG fails. Verify your camera driver publishes valid JPEG payloads.
- **Raw topics** → Switch the YAML transport to `raw`; the node automatically skips JPEG checks and consumes `sensor_msgs/msg/Image`.
- **Rendering issues** → Ensure you have an OpenGL 3.3 compatible driver and run with a local display (`ssh -X` for remote sessions).
- **Model alignment** → Adjust scale/orientation in your OBJ or update the parameter file if you replace `smartCar`.

## Recognition

- **Featured in ROS News.** SurroundVisionROS2 was listed in [ROS News for the Week of January 12th, 2026](https://discourse.openrobotics.org/t/ros-news-for-the-week-of-january-12th-2026/51866#:~:text=SurroundVisionROS2%3A%20Vehicle%20surround%2Dview%20stack), the weekly community roundup published on Open Robotics Discourse. Thank you to Open Robotics and the ROS community.
- **65,000+ impressions on LinkedIn.** The [launch post](https://www.linkedin.com/posts/jaiprkash_surroundvision-surroundcam-ros2-activity-7415036287465988096-GUQP) drew more than 700 reactions and 30 reposts from the robotics community (figures as of December 2026).
- **Rooted in research.** The project was born from the need to visualise a multi-camera surround view in real time during vehicle teleoperation research at Politecnico di Milano.

## Citation

If Surround Vision supports your research, please cite it:

```bibtex
@software{prakash_surround_vision_ros2,
  author = {Jai Prakash},
  title  = {Surround Vision for ROS 2: Real-Time Multi-Camera Surround View},
  year   = {2025},
  url    = {https://github.com/JeyP4/SurroundVisionROS2}
}
```

## Author & Maintainer

**[Jai Prakash](https://www.linkedin.com/in/jaiprkash/)**

Open an issue for bugs and feature requests, or reach out on LinkedIn for collaborations and questions about the pipeline. If Surround Vision is useful in your work, a ⭐ on the repository helps other roboticists find it.

---

**License:** [Apache-2.0](LICENSE)
