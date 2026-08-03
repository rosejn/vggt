#!/usr/bin/env python3
"""
VGGT Client Script

A simple client for the VGGT 3D reconstruction service using only built-in Python libraries.
Supports sending images and downloading reconstruction results (PLY, transforms.json, GLB).
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path


def encode_image_to_base64(image_path):
    """Encode image file to base64 string."""
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
        return base64.b64encode(image_data).decode('utf-8')
    except Exception as e:
        print(f"Error encoding {image_path}: {e}")
        return None


def find_images_in_directory(directory_path):
    """Find all PNG and JPG images in a directory."""
    image_extensions = {'.png', '.jpg', '.jpeg'}
    image_files = []
    
    try:
        for item in os.listdir(directory_path):
            item_path = os.path.join(directory_path, item)
            if os.path.isfile(item_path):
                _, ext = os.path.splitext(item.lower())
                if ext in image_extensions:
                    image_files.append(item_path)
    except Exception as e:
        print(f"Error reading directory {directory_path}: {e}")
        return []
    
    return sorted(image_files)


def collect_image_paths(input_paths):
    """Collect all image paths from input arguments."""
    all_images = []
    
    for path in input_paths:
        if os.path.isfile(path):
            # Check if it's an image file
            _, ext = os.path.splitext(path.lower())
            if ext in {'.png', '.jpg', '.jpeg'}:
                all_images.append(path)
            else:
                print(f"Warning: {path} is not a supported image format")
        elif os.path.isdir(path):
            # Find images in directory
            dir_images = find_images_in_directory(path)
            if not dir_images:
                print(f"Warning: No images found in directory {path}")
            else:
                all_images.extend(dir_images)
                print(f"Found {len(dir_images)} images in {path}")
        else:
            print(f"Warning: {path} does not exist")
    
    return all_images


def send_reconstruction_request(service_url, image_paths, generate_glb=False, glb_options=None):
    """Send reconstruction request to VGGT service."""
    print(f"Encoding {len(image_paths)} images to base64...")
    
    # Encode all images to base64
    images_base64 = []
    for i, image_path in enumerate(image_paths):
        print(f"Encoding image {i+1}/{len(image_paths)}: {os.path.basename(image_path)}")
        encoded = encode_image_to_base64(image_path)
        if encoded is None:
            print(f"Failed to encode {image_path}, skipping...")
            continue
        images_base64.append(encoded)
    
    if not images_base64:
        print("Error: No images were successfully encoded")
        return None
    
    # Prepare request data
    request_data = {
        "images_base64": images_base64,
        "generate_glb": generate_glb
    }
    
    if glb_options:
        request_data["glb_options"] = glb_options
    
    # Convert to JSON
    json_data = json.dumps(request_data).encode('utf-8')
    
    # Create request
    req = urllib.request.Request(
        f"{service_url}/reconstruct",
        data=json_data,
        headers={
            'Content-Type': 'application/json',
            'Content-Length': str(len(json_data))
        }
    )
    
    print("Sending reconstruction request...")
    try:
        with urllib.request.urlopen(req, timeout=300) as response:  # 5 minute timeout
            response_data = response.read().decode('utf-8')
            return json.loads(response_data)
    except urllib.error.HTTPError as e:
        error_content = e.read().decode('utf-8') if e.fp else 'No error details'
        print(f"HTTP Error {e.code}: {e.reason}")
        print(f"Error details: {error_content}")
        return None
    except urllib.error.URLError as e:
        print(f"URL Error: {e.reason}")
        return None
    except Exception as e:
        print(f"Request failed: {e}")
        return None


def download_file(url, output_path):
    """Download a file from URL to local path."""
    try:
        print(f"Downloading {os.path.basename(output_path)}...")
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(content)
        
        print(f"Saved {os.path.basename(output_path)} ({len(content)} bytes)")
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="VGGT 3D Reconstruction Client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s image1.jpg image2.png --generate-glb
  %(prog)s /path/to/images/ --output-path ./results/
  %(prog)s image.jpg --service-url http://192.168.1.100:8000
  %(prog)s images/ --generate-glb --conf-thres 30 --no-cameras
        """
    )
    
    parser.add_argument(
        'images',
        nargs='+',
        help='Image files or directories containing images'
    )
    
    parser.add_argument(
        '--output-path',
        default='.',
        help='Output directory for results (default: current directory)'
    )
    
    parser.add_argument(
        '--service-url',
        default='http://fish:8000',
        help='VGGT service URL (default: http://fish:8000)'
    )
    
    parser.add_argument(
        '--generate-glb',
        action='store_true',
        help='Generate GLB file in addition to PLY and transforms.json'
    )
    
    parser.add_argument(
        '--conf-thres',
        type=float,
        default=50.0,
        help='Confidence threshold for GLB generation (0-100, default: 50.0)'
    )
    
    parser.add_argument(
        '--no-cameras',
        action='store_true',
        help='Don\'t show camera positions in GLB file'
    )
    
    parser.add_argument(
        '--prediction-mode',
        choices=['Depthmap and Camera Branch', 'Pointmap Branch'],
        default='Depthmap and Camera Branch',
        help='Prediction mode for GLB generation'
    )
    
    args = parser.parse_args()
    
    # Collect all image paths
    print("Collecting image files...")
    image_paths = collect_image_paths(args.images)
    
    if not image_paths:
        print("Error: No valid image files found")
        sys.exit(1)
    
    print(f"Found {len(image_paths)} images to process")
    
    # Prepare GLB options if requested
    glb_options = None
    if args.generate_glb:
        glb_options = {
            'conf_thres': args.conf_thres,
            'show_cam': not args.no_cameras,
            'prediction_mode': args.prediction_mode
        }
    
    # Send reconstruction request
    start_time = time.time()
    result = send_reconstruction_request(
        args.service_url, 
        image_paths, 
        generate_glb=args.generate_glb,
        glb_options=glb_options
    )
    
    if not result:
        print("Reconstruction failed")
        sys.exit(1)
    
    if 'error' in result:
        print(f"Service error: {result['error']}")
        sys.exit(1)
    
    print(f"Reconstruction completed in {time.time() - start_time:.1f} seconds")
    print(f"Reconstruction ID: {result['reconstruction_id']}")
    print(f"Number of points: {result.get('num_points', 'unknown')}")
    
    # Ensure output directory exists
    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download files
    base_url = args.service_url.rstrip('/')
    downloads = []
    
    # Always download point cloud and transforms
    if 'point_cloud_url' in result:
        ply_path = output_dir / 'point_cloud.ply'
        downloads.append((f"{base_url}{result['point_cloud_url']}", ply_path))
    
    if 'transforms_url' in result:
        transforms_path = output_dir / 'transforms.json'
        downloads.append((f"{base_url}{result['transforms_url']}", transforms_path))
    
    # Download GLB if available
    if 'glb_url' in result:
        glb_path = output_dir / 'scene.glb'
        downloads.append((f"{base_url}{result['glb_url']}", glb_path))
    
    # Perform downloads
    success_count = 0
    for url, path in downloads:
        if download_file(url, path):
            success_count += 1
    
    print(f"\nDownloaded {success_count}/{len(downloads)} files to {output_dir}")
    
    if success_count == len(downloads):
        print("Reconstruction completed successfully!")
    else:
        print("Some downloads failed")
        sys.exit(1)


if __name__ == '__main__':
    main()