#!/usr/bin/env python3
"""
Example client script for testing the VGGT 3D Reconstruction Service.

This script demonstrates how to use the service with different input methods:
1. Image URLs
2. Base64 encoded images
3. Multipart file upload
"""

import asyncio
import base64
import json
import requests
from pathlib import Path
from typing import List


class VGGTClient:
    """Client for the VGGT 3D Reconstruction Service."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
    
    def health_check(self) -> dict:
        """Check if the service is healthy."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def reconstruct_from_urls(self, image_urls: List[str]) -> dict:
        """Reconstruct 3D scene from image URLs."""
        data = {"images_urls": image_urls}
        response = requests.post(f"{self.base_url}/reconstruct", json=data)
        response.raise_for_status()
        return response.json()
    
    def reconstruct_from_base64(self, image_paths: List[str]) -> dict:
        """Reconstruct 3D scene from local images encoded as base64."""
        images_base64 = []
        
        for image_path in image_paths:
            with open(image_path, 'rb') as f:
                image_data = f.read()
                b64_string = base64.b64encode(image_data).decode('utf-8')
                images_base64.append(b64_string)
        
        data = {"images_base64": images_base64}
        response = requests.post(f"{self.base_url}/reconstruct", json=data)
        response.raise_for_status()
        return response.json()
    
    def reconstruct_from_files(self, image_paths: List[str]) -> dict:
        """Reconstruct 3D scene from local image files using multipart upload."""
        files = []
        
        for image_path in image_paths:
            with open(image_path, 'rb') as f:
                files.append(('images', (Path(image_path).name, f.read(), 'image/jpeg')))
        
        response = requests.post(f"{self.base_url}/reconstruct_files", files=files)
        response.raise_for_status()
        return response.json()
    
    def download_file(self, reconstruction_id: str, filename: str, output_path: str):
        """Download a reconstruction result file."""
        url = f"{self.base_url}/download/{reconstruction_id}/{filename}"
        response = requests.get(url)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        print(f"Downloaded {filename} to {output_path}")


def main():
    """Example usage of the VGGT client."""
    client = VGGTClient()
    
    # Check service health
    print("Checking service health...")
    health = client.health_check()
    print(f"Service status: {health}")
    
    if not health.get('model_loaded', False):
        print("Model not loaded! Service may still be initializing.")
        return
    
    # Example 1: Reconstruct from URLs (using demo images)
    print("\n=== Example 1: Reconstruct from URLs ===")
    try:
        # These are example URLs - replace with actual image URLs
        image_urls = [
            "https://example.com/image1.jpg",
            "https://example.com/image2.jpg",
            "https://example.com/image3.jpg"
        ]
        
        print("Note: Replace with actual image URLs")
        # result = client.reconstruct_from_urls(image_urls)
        # print(f"Reconstruction result: {result}")
        
    except Exception as e:
        print(f"URL reconstruction failed: {e}")
    
    # Example 2: Reconstruct from local files using base64
    print("\n=== Example 2: Reconstruct from local files (base64) ===")
    try:
        # Check if example images exist
        example_images = [
            "examples/kitchen/images/00.png",
            "examples/kitchen/images/01.png", 
            "examples/kitchen/images/02.png"
        ]
        
        # Filter to only existing files
        existing_images = [img for img in example_images if Path(img).exists()]
        
        if existing_images:
            print(f"Processing {len(existing_images)} images...")
            result = client.reconstruct_from_base64(existing_images)
            print(f"Reconstruction completed: {result}")
            
            # Download results
            reconstruction_id = result['reconstruction_id']
            client.download_file(reconstruction_id, 'point_cloud.ply', 'output_pointcloud.ply')
            client.download_file(reconstruction_id, 'transforms.json', 'output_transforms.json')
            
        else:
            print("No example images found. Please add images to test.")
            
    except Exception as e:
        print(f"Base64 reconstruction failed: {e}")
    
    # Example 3: Reconstruct from local files using multipart upload
    print("\n=== Example 3: Reconstruct from local files (multipart) ===")
    try:        
        # Use car images if available
        car_images = list(Path("car/images").glob("*.jpg"))[:5] if Path("car/images").exists() else []
        
        if car_images:
            print(f"Processing {len(car_images)} car images...")
            result = client.reconstruct_from_files([str(img) for img in car_images])
            print(f"Reconstruction completed: {result}")
            
            # Download results
            reconstruction_id = result['reconstruction_id']
            client.download_file(reconstruction_id, 'point_cloud.ply', 'car_pointcloud.ply')
            client.download_file(reconstruction_id, 'transforms.json', 'car_transforms.json')
            
        else:
            print("No car images found. Please add images to car/images/ directory.")
            
    except Exception as e:
        print(f"Multipart reconstruction failed: {e}")
    
    print("\nClient example completed!")


if __name__ == "__main__":
    main()