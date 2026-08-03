#!/usr/bin/env python3
"""
VGGT Ray Remote Interface

This module provides a Ray remote interface for the VGGT model, allowing it to run
in an isolated environment while exposing key functionality to the main application.

The remote interface supports:
- Processing sets of RGB tensor images
- Configurable output selection (cameras, point maps, depth maps, 3D tracks)
- Proper device management and memory cleanup
- Error handling and graceful degradation

Example usage:
    >>> import ray
    >>> ray.init()
    >>> vggt_remote = VGGTRemote.remote()
    >>> results = ray.get(vggt_remote.process_images.remote(
    ...     images, return_cameras=True, return_depth=True
    ... ))
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
import tempfile

import ray
import torch
import numpy as np
from PIL import Image

# Add VGGT to path
sys.path.insert(0, str(Path(__file__).parent))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images_square
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


@ray.remote(num_gpus=1)
class VGGTRemote:
    """Ray remote class for VGGT model processing.

    This class encapsulates the VGGT model in an isolated environment,
    providing a clean interface for processing images and extracting
    various outputs like camera parameters, depth maps, and 3D points.
    """

    def __init__(self):
        """Initialize the VGGT model."""
        self.model = None
        self.device = None
        self.dtype = None
        self._setup_model()

    def _setup_model(self):
        """Initialize the VGGT model with appropriate device settings."""
        try:
            # Configure CUDA settings for optimal performance
            if torch.cuda.is_available():
                torch.backends.cudnn.enabled = True
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False

                self.device = torch.device('cuda')
                self.dtype = torch.bfloat16
            else:
                self.device = torch.device('cpu')
                self.dtype = torch.float32

            # Load the VGGT model
            print(f"Loading VGGT model on device: {self.device}")
            self.model = VGGT.from_pretrained("facebook/vggt", torch_dtype=self.dtype)
            self.model = self.model.to(self.device)
            self.model.eval()

            print("VGGT model loaded successfully")

        except Exception as e:
            print(f"Error setting up VGGT model: {e}")
            raise

    def process_images(
        self,
        images: List[torch.Tensor],
        return_cameras: bool = True,
        return_point_maps: bool = False,
        return_depth_maps: bool = False,
        return_3d_tracks: bool = False,
        image_size: int = 512
    ) -> Dict[str, Any]:
        """Process a set of RGB images and return requested outputs.

        Args:
            images: List of RGB tensors with shape (3, H, W) or (H, W, 3)
            return_cameras: Whether to return camera parameters
            return_point_maps: Whether to return 2D point maps
            return_depth_maps: Whether to return depth maps
            return_3d_tracks: Whether to return 3D point tracks
            image_size: Target size for processing (images will be resized)

        Returns:
            Dictionary containing requested outputs:
            - 'cameras': Camera intrinsics and extrinsics if requested
            - 'point_maps': 2D point maps if requested
            - 'depth_maps': Depth maps if requested
            - '3d_tracks': 3D point tracks if requested
        """
        try:
            if not images:
                raise ValueError("No images provided")

            # Prepare images for processing
            processed_images = self._prepare_images(images, image_size)

            # Run VGGT inference
            with torch.no_grad():
                predictions = self.model(processed_images)

            # Extract requested outputs
            results = {}

            if return_cameras:
                results['cameras'] = self._extract_cameras(predictions)

            if return_depth_maps:
                results['depth_maps'] = self._extract_depth_maps(predictions)

            if return_point_maps:
                results['point_maps'] = self._extract_point_maps(predictions)

            if return_3d_tracks:
                results['3d_tracks'] = self._extract_3d_tracks(predictions)

            return results

        except Exception as e:
            print(f"Error processing images: {e}")
            return {'error': str(e)}

    def _prepare_images(self, images: List[torch.Tensor], target_size: int) -> torch.Tensor:
        """Prepare and preprocess images for VGGT processing.

        Args:
            images: List of RGB tensors
            target_size: Target square size for processing

        Returns:
            Preprocessed tensor ready for VGGT
        """
        # Save images to temporary files for VGGT's preprocessing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_paths = []

            for i, img_tensor in enumerate(images):
                # Convert tensor to PIL Image
                if img_tensor.dim() == 3:
                    if img_tensor.shape[0] == 3:  # (3, H, W)
                        img_array = img_tensor.permute(1, 2, 0).cpu().numpy()
                    else:  # (H, W, 3)
                        img_array = img_tensor.cpu().numpy()
                else:
                    raise ValueError(f"Invalid image tensor shape: {img_tensor.shape}")

                # Ensure values are in [0, 255] range
                if img_array.max() <= 1.0:
                    img_array = (img_array * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)

                # Save as temporary file
                img_pil = Image.fromarray(img_array)
                temp_path = Path(temp_dir) / f"img_{i:04d}.png"
                img_pil.save(temp_path)
                temp_paths.append(str(temp_path))

            # Use VGGT's preprocessing function
            processed_images = load_and_preprocess_images_square(
                temp_paths,
                size=target_size,
                device=self.device,
                dtype=self.dtype
            )

            return processed_images

    def _extract_cameras(self, predictions: Dict) -> Dict[str, torch.Tensor]:
        """Extract camera parameters from VGGT predictions.

        Args:
            predictions: VGGT model predictions

        Returns:
            Dictionary containing camera intrinsics and extrinsics
        """
        try:
            # Extract pose encoding from predictions
            if 'pose_encoding' in predictions:
                pose_encoding = predictions['pose_encoding']

                # Convert to camera parameters
                extrinsics, intrinsics = pose_encoding_to_extri_intri(pose_encoding)

                return {
                    'intrinsics': intrinsics.cpu(),
                    'extrinsics': extrinsics.cpu()
                }
            else:
                print("Warning: No pose encoding found in predictions")
                return {}

        except Exception as e:
            print(f"Error extracting cameras: {e}")
            return {}

    def _extract_depth_maps(self, predictions: Dict) -> torch.Tensor:
        """Extract depth maps from VGGT predictions.

        Args:
            predictions: VGGT model predictions

        Returns:
            Depth maps tensor
        """
        try:
            if 'depth' in predictions:
                return predictions['depth'].cpu()
            elif 'depth_maps' in predictions:
                return predictions['depth_maps'].cpu()
            else:
                print("Warning: No depth information found in predictions")
                return torch.empty(0)

        except Exception as e:
            print(f"Error extracting depth maps: {e}")
            return torch.empty(0)

    def _extract_point_maps(self, predictions: Dict) -> torch.Tensor:
        """Extract 2D point maps from VGGT predictions.

        Args:
            predictions: VGGT model predictions

        Returns:
            Point maps tensor
        """
        try:
            # Try to extract depth first, then convert to point maps
            depth_maps = self._extract_depth_maps(predictions)
            if depth_maps.numel() > 0:
                # Get camera parameters
                cameras = self._extract_cameras(predictions)
                if cameras and 'intrinsics' in cameras:
                    # Convert depth to point maps using camera intrinsics
                    point_maps = []
                    for i, depth_map in enumerate(depth_maps):
                        if i < len(cameras['intrinsics']):
                            point_map = unproject_depth_map_to_point_map(
                                depth_map, cameras['intrinsics'][i]
                            )
                            point_maps.append(point_map)

                    if point_maps:
                        return torch.stack(point_maps)

            print("Warning: Could not generate point maps")
            return torch.empty(0)

        except Exception as e:
            print(f"Error extracting point maps: {e}")
            return torch.empty(0)

    def _extract_3d_tracks(self, predictions: Dict) -> torch.Tensor:
        """Extract 3D point tracks from VGGT predictions.

        Args:
            predictions: VGGT model predictions

        Returns:
            3D tracks tensor
        """
        try:
            if 'tracks_3d' in predictions:
                return predictions['tracks_3d'].cpu()
            elif 'points_3d' in predictions:
                return predictions['points_3d'].cpu()
            else:
                # Try to reconstruct 3D points from depth and cameras
                depth_maps = self._extract_depth_maps(predictions)
                cameras = self._extract_cameras(predictions)

                if depth_maps.numel() > 0 and cameras:
                    # This would require more sophisticated 3D reconstruction
                    # For now, return empty tensor
                    print("Warning: 3D reconstruction not implemented yet")

                return torch.empty(0)

        except Exception as e:
            print(f"Error extracting 3D tracks: {e}")
            return torch.empty(0)

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model.

        Returns:
            Dictionary with model information
        """
        return {
            'model_type': 'VGGT',
            'device': str(self.device),
            'dtype': str(self.dtype),
            'model_loaded': self.model is not None,
            'cuda_available': torch.cuda.is_available(),
            'gpu_memory_allocated': torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
        }

    def cleanup(self):
        """Cleanup model resources."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("VGGT remote cleanup completed")


def create_vggt_remote():
    """Convenience function to create a VGGT remote instance.

    Returns:
        Ray remote reference to VGGTRemote instance
    """
    return VGGTRemote.remote()


if __name__ == "__main__":
    # Test the remote interface locally
    import ray

    ray.init(local_mode=True)

    # Create remote instance
    vggt_remote = VGGTRemote.remote()

    # Get model info
    info = ray.get(vggt_remote.get_model_info.remote())
    print("Model info:", info)

    # Test with dummy images
    dummy_images = [torch.rand(3, 480, 640) for _ in range(3)]

    results = ray.get(vggt_remote.process_images.remote(
        dummy_images,
        return_cameras=True,
        return_depth_maps=True
    ))

    print("Results keys:", list(results.keys()))

    ray.shutdown()