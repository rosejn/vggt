# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VGGT (Visual Geometry Grounded Transformer) is a feed-forward neural network for 3D scene reconstruction from images. It can infer camera parameters, depth maps, point maps, and 3D point tracks from one or multiple views within seconds.

## Common Development Commands

```bash
# Install core dependencies
pip install -r requirements.txt

# Install demo dependencies (for visualization)
pip install -r requirements_demo.txt

# Install as editable package
pip install -e .

# Run basic reconstruction with COLMAP export
python demo_colmap.py --scene_dir=/path/to/scene/

# Run with bundle adjustment
python demo_colmap.py --scene_dir=/path/to/scene/ --use_ba

# Launch interactive Gradio demo
python demo_gradio.py

# Launch 3D viewer demo
python demo_viser.py --image_folder /path/to/images/

# Run Jupyter notebook examples
jupyter notebook example.ipynb
```

## Architecture Overview

The VGGT model consists of four main components:

1. **Aggregator** (`vggt/models/aggregator.py`): Applies alternating-attention over input frames using Vision Transformer backbone
2. **Camera Head** (`vggt/heads/camera_head.py`): Predicts camera parameters (extrinsic/intrinsic) with iterative refinement
3. **Depth Head** (`vggt/heads/dpt_head.py`): Predicts depth maps using DPT architecture
4. **Point Head** (`vggt/heads/dpt_head.py`): Predicts 3D world coordinates for each pixel
5. **Track Head** (`vggt/heads/track_head.py`): Predicts point tracks across frames

### Key Modules

- **Vision Transformer Layers** (`vggt/layers/`): Core transformer components including attention, MLP, patch embedding
- **Geometry Utils** (`vggt/utils/geometry.py`): 3D geometry operations and coordinate transformations  
- **Pose Encoding** (`vggt/utils/pose_enc.py`): Camera pose representation and conversion utilities
- **Load Functions** (`vggt/utils/load_fn.py`): Image preprocessing and loading utilities
- **Dependencies** (`vggt/dependency/`): External dependencies for tracking, distortion correction, and COLMAP integration

## Model Usage Patterns

### Basic Inference
```python
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

model = VGGT.from_pretrained("facebook/VGGT-1B")
images = load_and_preprocess_images(image_names)
predictions = model(images)
```

### Component-wise Inference
```python
# Process through aggregator
aggregated_tokens_list, ps_idx = model.aggregator(images)

# Get camera parameters
pose_enc = model.camera_head(aggregated_tokens_list)[-1]
extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])

# Get depth and point maps
depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images, ps_idx)
point_map, point_conf = model.point_head(aggregated_tokens_list, images, ps_idx)

# Track points
track_list, vis_score, conf_score = model.track_head(aggregated_tokens_list, images, ps_idx, query_points)
```

## Input/Output Specifications

- **Input Images**: RGB images in range [0,1], typically resized to 518x518
- **Scene Structure**: Images should be in `scene_dir/images/` directory
- **Output Format**: COLMAP format (cameras.bin, images.bin, points3D.bin) saved to `scene_dir/sparse/`
- **Coordinate System**: OpenCV convention (camera-to-world transformation)

## Performance Considerations

- Use `torch.cuda.amp.autocast()` with bfloat16/float16 for faster inference
- Enable gradient checkpointing with `model.train()` to reduce memory usage
- Flash Attention 3 provides better performance than Flash Attention 2
- Memory usage scales with number of input frames (see benchmarks in README)

## Web Service

A BlackSheep-based web service is available for remote 3D reconstruction:

```bash
# Start the service
python service.py

# Or with uvicorn directly
uvicorn service:app --host 0.0.0.0 --port 8000
```

### Service Endpoints

- `GET /health` - Health check and model status
- `POST /reconstruct` - Reconstruct from image URLs or base64 data
- `POST /reconstruct_files` - Reconstruct from multipart file uploads
- `GET /download/{reconstruction_id}/{filename}` - Download results

### Service Features

- **Multiple Input Methods**: URLs, base64 encoded images, multipart file uploads
- **OpenGL Convention**: Camera poses converted to OpenGL convention for NeRF Studio compatibility
- **Outputs**: Point cloud PLY files and transforms.json for NeRF Studio
- **Automatic Cleanup**: Temporary files managed automatically

### Example Client Usage

```python
from client_example import VGGTClient

client = VGGTClient("http://localhost:8000")
result = client.reconstruct_from_files(["img1.jpg", "img2.jpg"])
client.download_file(result['reconstruction_id'], 'point_cloud.ply', 'output.ply')
```

## Integration Points

- **Gaussian Splatting**: COLMAP outputs work directly with gsplat
- **Bundle Adjustment**: Use `--use_ba` flag for improved reconstruction accuracy
- **Masking**: Set unwanted pixels to 0 or 1 (reflective surfaces, sky, water)
- **Single-view**: Model works on single images despite being trained on multi-view data
- **NeRF Studio**: transforms.json format compatible with NeRF Studio workflows