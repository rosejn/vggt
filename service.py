#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import base64
import io
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import List, Optional, Union
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import requests
import trimesh
from blacksheep import Application, Request, Response, json as json_response, get, post

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images_square
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from visual_util import predictions_to_glb

# Configure CUDA settings
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

app = Application()

# Global model instance
model = None
device = None
dtype = None


def opencv_to_opengl(extrinsic_matrix):
    """
    Convert camera extrinsic matrix from OpenCV convention to OpenGL convention.
    
    OpenCV: +X right, +Y down, +Z forward (into scene)
    OpenGL: +X right, +Y up, +Z backward (out of scene)
    
    Args:
        extrinsic_matrix: (4, 4) camera-to-world transformation matrix in OpenCV convention
        
    Returns:
        (4, 4) camera-to-world transformation matrix in OpenGL convention
    """
    # Convert from COLMAP's camera coordinate system (OpenCV) to OpenGL
    c2w = extrinsic_matrix.copy()
    c2w[0:3, 1:3] *= -1  # Flip Y and Z axes
    c2w = c2w[np.array([0, 2, 1, 3]), :]  # Swap Y and Z rows
    c2w[2, :] *= -1  # Flip the new Z row
    return c2w


def create_transforms_json(extrinsic_matrices, intrinsic_matrices, image_names, image_width, image_height):
    """
    Create transforms.json file in NeRF Studio format with OpenGL convention.
    
    Args:
        extrinsic_matrices: (N, 4, 4) camera-to-world matrices in OpenCV convention
        intrinsic_matrices: (N, 3, 3) camera intrinsic matrices
        image_names: List of image filenames
        image_width: Width of images
        image_height: Height of images
        
    Returns:
        Dict containing transforms.json data
    """
    frames = []
    
    # Use first camera's intrinsics for global parameters (assuming all cameras have similar intrinsics)
    first_intrinsic = intrinsic_matrices[0]
    global_fx, global_fy = first_intrinsic[0, 0], first_intrinsic[1, 1]
    global_cx, global_cy = first_intrinsic[0, 2], first_intrinsic[1, 2]
    
    for i, (extrinsic, intrinsic, img_name) in enumerate(zip(extrinsic_matrices, intrinsic_matrices, image_names)):
        # Convert to OpenGL convention
        c2w_opengl = opencv_to_opengl(extrinsic)
        
        frame = {
            "file_path": f"images/{img_name}",
            "transform_matrix": c2w_opengl.tolist()
        }
        frames.append(frame)
    
    transforms_data = {
        "camera_model": "OPENCV",
        "fl_x": float(global_fx),
        "fl_y": float(global_fy),
        "cx": float(global_cx),
        "cy": float(global_cy),
        "w": int(image_width),
        "h": int(image_height),
        "ply_file_path": "point_cloud.ply",
        "frames": frames
    }
    
    return transforms_data


def run_vggt_inference(images_tensor, resolution=518):
    """
    Run VGGT inference on a batch of images.
    
    Args:
        images_tensor: (N, 3, H, W) tensor of images in [0, 1] range
        resolution: Target resolution for VGGT (default 518)
        
    Returns:
        Tuple of (extrinsic_matrices, intrinsic_matrices, depth_maps, depth_confidence)
    """
    assert len(images_tensor.shape) == 4
    assert images_tensor.shape[1] == 3

    # Resize to VGGT resolution
    images_resized = F.interpolate(images_tensor, size=(resolution, resolution), mode="bilinear", align_corners=False)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            images_batch = images_resized[None]  # Add batch dimension
            aggregated_tokens_list, ps_idx = model.aggregator(images_batch)

        # Predict cameras
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_batch.shape[-2:])
        
        # Predict depth maps
        depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images_batch, ps_idx)

    # Convert to numpy
    extrinsic = extrinsic.squeeze(0).cpu().numpy()
    intrinsic = intrinsic.squeeze(0).cpu().numpy()
    depth_map = depth_map.squeeze(0).cpu().numpy()
    depth_conf = depth_conf.squeeze(0).cpu().numpy()
    
    return extrinsic, intrinsic, depth_map, depth_conf


def create_point_cloud(depth_maps, depth_conf, extrinsic_matrices, intrinsic_matrices, images, conf_threshold=5.0):
    """
    Create point cloud from depth maps and camera parameters.
    
    Args:
        depth_maps: (N, H, W) depth maps
        depth_conf: (N, H, W) depth confidence
        extrinsic_matrices: (N, 4, 4) camera-to-world matrices
        intrinsic_matrices: (N, 3, 3) camera intrinsic matrices
        images: (N, H, W, 3) RGB images in [0, 1] range
        conf_threshold: Minimum confidence threshold for points
        
    Returns:
        trimesh.PointCloud object
    """
    # Unproject depth maps to 3D points
    # Convert 4x4 extrinsic matrices to 3x4 format expected by geometry function
    extrinsic_3x4 = extrinsic_matrices[:, :3, :4]
    points_3d = unproject_depth_map_to_point_map(
        depth_maps, 
        extrinsic_3x4, 
        intrinsic_matrices
    )
    
    # Create confidence mask
    conf_mask = depth_conf >= conf_threshold
    
    # Limit number of points for memory efficiency
    max_points = 100000
    total_valid_points = np.sum(conf_mask)
    if total_valid_points > max_points:
        # Randomly sample points while respecting confidence threshold
        valid_indices = np.where(conf_mask)
        sample_indices = np.random.choice(len(valid_indices[0]), max_points, replace=False)
        
        new_mask = np.zeros_like(conf_mask, dtype=bool)
        for i in sample_indices:
            new_mask[valid_indices[0][i], valid_indices[1][i], valid_indices[2][i]] = True
        conf_mask = new_mask
    
    # Extract valid points and colors
    valid_points = points_3d[conf_mask]
    valid_colors = (images[conf_mask] * 255).astype(np.uint8)
    
    return trimesh.PointCloud(vertices=valid_points, colors=valid_colors)


def create_glb_scene(extrinsic_matrices, intrinsic_matrices, depth_maps, depth_conf, images, 
                     conf_thres=50.0, show_cam=True, prediction_mode="Depthmap and Camera Branch"):
    """
    Create GLB scene from VGGT predictions.
    
    Args:
        extrinsic_matrices: (N, 4, 4) camera-to-world matrices (numpy)
        intrinsic_matrices: (N, 3, 3) camera intrinsic matrices (numpy)
        depth_maps: (N, H, W) depth maps (numpy)
        depth_conf: (N, H, W) depth confidence (numpy)
        images: (N, H, W, 3) RGB images in [0, 1] range (numpy)
        conf_thres: Confidence threshold percentage (0-100)
        show_cam: Whether to show camera positions
        prediction_mode: Prediction mode for GLB generation
        
    Returns:
        trimesh.Scene object
    """
    # Unproject depth maps to world points (function expects numpy arrays)
    # Convert 4x4 extrinsic matrices to 3x4 format expected by geometry function
    extrinsic_3x4 = extrinsic_matrices[:, :3, :4]
    world_points_from_depth = unproject_depth_map_to_point_map(
        depth_maps, 
        extrinsic_3x4, 
        intrinsic_matrices
    )
    
    # Prepare predictions dictionary for GLB generation
    predictions = {
        "world_points_from_depth": world_points_from_depth,
        "depth_conf": depth_conf,
        "images": images,
        "extrinsic": extrinsic_matrices[:, :3, :4]  # Convert 4x4 to 3x4 format expected by visual_util
    }
    
    # Generate GLB scene
    glb_scene = predictions_to_glb(
        predictions,
        conf_thres=conf_thres,
        filter_by_frames="All",
        mask_black_bg=False,
        mask_white_bg=False,
        show_cam=show_cam,
        mask_sky=False,
        target_dir=None,
        prediction_mode=prediction_mode
    )
    
    return glb_scene


async def load_image_from_url(url: str) -> Image.Image:
    """Load image from URL."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert('RGB')


def load_image_from_base64(base64_str: str) -> Image.Image:
    """Load image from base64 string."""
    image_data = base64.b64decode(base64_str)
    return Image.open(io.BytesIO(image_data)).convert('RGB')


def initialize_model():
    """Initialize the VGGT model."""
    global model, device, dtype
    
    # Set device and dtype
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    
    print(f"Initializing VGGT model on {device} with dtype {dtype}")
    
    # Load model
    model = VGGT()
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))
    model.eval()
    model = model.to(device)
    
    print("VGGT model loaded successfully")


@app.on_start
async def on_start():
    """Initialize model on startup."""
    initialize_model()


@get("/")
async def home():
    """Health check endpoint."""
    return json_response({"status": "ok", "message": "VGGT 3D Reconstruction Service"})


@get("/health")
async def health():
    """Health check endpoint."""
    return json_response({"status": "healthy", "model_loaded": model is not None})


@post("/reconstruct")
async def reconstruct(request: Request):
    """
    Main reconstruction endpoint.
    
    Accepts JSON with:
    - images_urls: List of image URLs
    - images_base64: List of base64 encoded images  
    - generate_glb (optional): Boolean to generate GLB file (default: False)
    - glb_options (optional): Dict with GLB generation options:
      - conf_thres: Confidence threshold 0-100 (default: 50.0)
      - show_cam: Show camera positions (default: True)
      - prediction_mode: "Depthmap and Camera Branch" or "Pointmap Branch" (default: "Depthmap and Camera Branch")
    - For multipart form data, use /reconstruct_files endpoint
    
    Returns:
    - point_cloud_url: URL to download PLY file
    - transforms_url: URL to download transforms.json
    - glb_url: URL to download GLB file (if generate_glb=True)
    - reconstruction_id: Unique ID for this reconstruction
    """
    try:
        data = await request.json()
        
        # Create temporary directory for this reconstruction
        reconstruction_id = str(uuid.uuid4())
        temp_dir = Path(tempfile.gettempdir()) / "vggt_reconstructions" / reconstruction_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        images = []
        image_names = []
        
        # Load images from URLs
        if "images_urls" in data:
            for i, url in enumerate(data["images_urls"]):
                img = await load_image_from_url(url)
                images.append(img)
                image_names.append(f"image_{i:04d}.jpg")
        
        # Load images from base64
        elif "images_base64" in data:
            for i, b64_str in enumerate(data["images_base64"]):
                img = load_image_from_base64(b64_str)
                images.append(img)
                image_names.append(f"image_{i:04d}.jpg")
        
        else:
            return json_response({"error": "No images provided. Use 'images_urls' or 'images_base64'"}, status=400)
        
        if len(images) == 0:
            return json_response({"error": "No valid images provided"}, status=400)
        
        # Save images to temp directory
        images_dir = temp_dir / "images"
        images_dir.mkdir(exist_ok=True)
        
        for img, name in zip(images, image_names):
            img.save(images_dir / name)
        
        # Convert images to tensors
        image_paths = [str(images_dir / name) for name in image_names]
        images_tensor, original_coords = load_and_preprocess_images_square(image_paths, 518)
        images_tensor = images_tensor.to(device)
        
        print(f"Processing {len(images)} images for reconstruction {reconstruction_id}")
        
        # Run VGGT inference
        extrinsic_matrices, intrinsic_matrices, depth_maps, depth_conf = run_vggt_inference(images_tensor)
        
        # Create point cloud
        images_np = images_tensor.cpu().numpy().transpose(0, 2, 3, 1)  # (N, H, W, 3)
        point_cloud = create_point_cloud(depth_maps, depth_conf, extrinsic_matrices, intrinsic_matrices, images_np)
        
        # Save point cloud
        ply_path = temp_dir / "point_cloud.ply"
        point_cloud.export(str(ply_path))
        
        # Create GLB scene if requested
        glb_url = None
        if data.get("generate_glb", False):
            glb_options = data.get("glb_options", {})
            conf_thres = glb_options.get("conf_thres", 50.0)
            show_cam = glb_options.get("show_cam", True)
            prediction_mode = glb_options.get("prediction_mode", "Depthmap and Camera Branch")
            
            glb_scene = create_glb_scene(
                extrinsic_matrices, intrinsic_matrices, depth_maps, depth_conf, images_np,
                conf_thres=conf_thres, show_cam=show_cam, prediction_mode=prediction_mode
            )
            
            # Save GLB file
            glb_path = temp_dir / "scene.glb"
            glb_scene.export(str(glb_path))
            glb_url = f"/download/{reconstruction_id}/scene.glb"
        
        # Create transforms.json
        # Note: Using original image dimensions from the first image
        img_width, img_height = images[0].size
        transforms_data = create_transforms_json(
            extrinsic_matrices, intrinsic_matrices, image_names, 
            img_width, img_height
        )
        
        # Save transforms.json
        transforms_path = temp_dir / "transforms.json"
        with open(transforms_path, 'w') as f:
            json.dump(transforms_data, f, indent=2)
        
        response_data = {
            "reconstruction_id": reconstruction_id,
            "point_cloud_url": f"/download/{reconstruction_id}/point_cloud.ply",
            "transforms_url": f"/download/{reconstruction_id}/transforms.json",
            "num_images": len(images),
            "num_points": len(point_cloud.vertices) if hasattr(point_cloud, 'vertices') else 0,
            "message": "Reconstruction completed successfully"
        }
        
        if glb_url:
            response_data["glb_url"] = glb_url
            
        return json_response(response_data)
        
    except Exception as e:
        print(f"Error in reconstruction: {str(e)}")
        return json_response({"error": str(e)}, status=500)


@post("/reconstruct_files")
async def reconstruct_files(request: Request):
    """
    Reconstruction endpoint for multipart file uploads.
    
    Accepts multipart form data with:
    - images: Multiple image files
    
    Returns:
    - point_cloud_url: URL to download PLY file
    - transforms_url: URL to download transforms.json
    - glb_url: URL to download GLB file (always generated with default options)
    - reconstruction_id: Unique ID for this reconstruction
    """
    try:
        # Create temporary directory for this reconstruction
        reconstruction_id = str(uuid.uuid4())
        temp_dir = Path(tempfile.gettempdir()) / "vggt_reconstructions" / reconstruction_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        images_dir = temp_dir / "images"
        images_dir.mkdir(exist_ok=True)
        
        # Read multipart form data
        form = await request.multipart()
        image_files = []
        image_names = []
        
        async for part in form:
            if part.name == "images":
                # Save uploaded file
                filename = part.filename or f"image_{len(image_files):04d}.jpg"
                file_path = images_dir / filename
                
                with open(file_path, 'wb') as f:
                    async for chunk in part:
                        f.write(chunk)
                
                image_files.append(str(file_path))
                image_names.append(filename)
        
        if len(image_files) == 0:
            return json_response({"error": "No image files provided"}, status=400)
        
        # Load and process images
        images_tensor, original_coords = load_and_preprocess_images_square(image_files, 518)
        images_tensor = images_tensor.to(device)
        
        print(f"Processing {len(image_files)} uploaded images for reconstruction {reconstruction_id}")
        
        # Run VGGT inference
        extrinsic_matrices, intrinsic_matrices, depth_maps, depth_conf = run_vggt_inference(images_tensor)
        
        # Create point cloud
        images_np = images_tensor.cpu().numpy().transpose(0, 2, 3, 1)  # (N, H, W, 3)
        point_cloud = create_point_cloud(depth_maps, depth_conf, extrinsic_matrices, intrinsic_matrices, images_np)
        
        # Save point cloud
        ply_path = temp_dir / "point_cloud.ply"
        point_cloud.export(str(ply_path))
        
        # Check for GLB generation parameters in form data
        # Note: For multipart uploads, GLB options would need to be sent as form fields
        # For now, we'll default to generating GLB with default options
        # This could be enhanced to read form parameters
        glb_scene = create_glb_scene(
            extrinsic_matrices, intrinsic_matrices, depth_maps, depth_conf, images_np,
            conf_thres=50.0, show_cam=True, prediction_mode="Depthmap and Camera Branch"
        )
        
        # Save GLB file
        glb_path = temp_dir / "scene.glb"
        glb_scene.export(str(glb_path))
        
        # Get image dimensions from first image
        first_img = Image.open(image_files[0])
        img_width, img_height = first_img.size
        
        # Create transforms.json
        transforms_data = create_transforms_json(
            extrinsic_matrices, intrinsic_matrices, image_names,
            img_width, img_height
        )
        
        # Save transforms.json
        transforms_path = temp_dir / "transforms.json"
        with open(transforms_path, 'w') as f:
            json.dump(transforms_data, f, indent=2)
        
        return json_response({
            "reconstruction_id": reconstruction_id,
            "point_cloud_url": f"/download/{reconstruction_id}/point_cloud.ply",
            "transforms_url": f"/download/{reconstruction_id}/transforms.json",
            "glb_url": f"/download/{reconstruction_id}/scene.glb",
            "num_images": len(image_files),
            "num_points": len(point_cloud.vertices) if hasattr(point_cloud, 'vertices') else 0,
            "message": "Reconstruction completed successfully"
        })
        
    except Exception as e:
        print(f"Error in file reconstruction: {str(e)}")
        return json_response({"error": str(e)}, status=500)


@get("/download/{reconstruction_id}/{filename}")
async def download_file(reconstruction_id: str, filename: str):
    """Download reconstruction results."""
    try:
        temp_dir = Path(tempfile.gettempdir()) / "vggt_reconstructions" / reconstruction_id
        file_path = temp_dir / filename
        
        if not file_path.exists():
            return json_response({"error": "File not found"}, status=404)
        
        # Determine content type
        if filename.endswith('.ply'):
            content_type = 'application/octet-stream'
        elif filename.endswith('.json'):
            content_type = 'application/json'
        elif filename.endswith('.glb'):
            content_type = 'model/gltf-binary'
        else:
            content_type = 'application/octet-stream'
        
        with open(file_path, 'rb') as f:
            content = f.read()
        
        return Response(
            content,
            headers={
                'Content-Type': content_type,
                'Content-Disposition': f'attachment; filename="{filename}"',
                'Content-Length': str(len(content))
            }
        )
        
    except Exception as e:
        print(f"Error downloading file: {str(e)}")
        return json_response({"error": str(e)}, status=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)