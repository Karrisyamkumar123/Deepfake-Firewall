import cv2
import numpy as np
import torch
from torchvision import transforms
from facenet_pytorch import MTCNN
import logging
import os
from PIL import Image
import threading
from functools import lru_cache
import time

logger = logging.getLogger(__name__)

# Global MTCNN instance for reuse
_mtcnn_instance = None
_mtcnn_lock = threading.Lock()

def get_mtcnn():
    """Get or create MTCNN instance with thread safety"""
    global _mtcnn_instance
    if _mtcnn_instance is None:
        with _mtcnn_lock:
            if _mtcnn_instance is None:
                _mtcnn_instance = MTCNN(keep_all=True, device='cpu')
    return _mtcnn_instance

# Standard ImageNet normalization
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Cache for face detection results
_face_cache = {}
_cache_lock = threading.Lock()

def get_cache_key(file_path, max_faces, min_face_size):
    """Generate cache key for face detection results"""
    stat = os.stat(file_path)
    return f"{file_path}_{stat.st_mtime}_{stat.st_size}_{max_faces}_{min_face_size}"

@lru_cache(maxsize=100)
def get_video_info_cached(video_path):
    """Cached video information"""
    return get_video_info(video_path)

def extract_faces(video_path, max_faces=10, min_face_size=20, use_cache=True):
    """
    Extract faces from a video file with performance optimizations
    
    Args:
        video_path: Path to the video file
        max_faces: Maximum number of faces to extract
        min_face_size: Minimum face size to consider (in pixels)
        use_cache: Whether to use caching for repeated analysis
        
    Returns:
        torch.Tensor: Tensor of face images (N, 3, 224, 224)
    """
    if use_cache:
        cache_key = get_cache_key(video_path, max_faces, min_face_size)
        with _cache_lock:
            if cache_key in _face_cache:
                logger.info(f"Using cached faces for {video_path}")
                return _face_cache[cache_key]
    
    try:
        start_time = time.time()
        mtcnn = get_mtcnn()
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties for optimization
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Optimize frame sampling
        if total_frames > 100:
            # For long videos, sample frames more intelligently
            frame_interval = max(1, total_frames // 50)  # Sample 50 frames max
        else:
            frame_interval = 1
        
        frames = []
        frame_count = 0
        max_frames_to_check = min(100, total_frames)  # Limit frames to check
        
        while len(frames) < max_faces and frame_count < max_frames_to_check:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Skip frames for performance
            if frame_count % frame_interval != 0:
                continue
            
            try:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                boxes, _ = mtcnn.detect(frame_rgb)
                
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        
                        # Check minimum face size
                        face_width = x2 - x1
                        face_height = y2 - y1
                        if face_width < min_face_size or face_height < min_face_size:
                            continue
                        
                        # Extract face with some padding
                        padding = int(min(face_width, face_height) * 0.1)
                        y1 = max(0, y1 - padding)
                        y2 = min(frame.shape[0], y2 + padding)
                        x1 = max(0, x1 - padding)
                        x2 = min(frame.shape[1], x2 + padding)
                        
                        face = frame_rgb[y1:y2, x1:x2]
                        
                        if face.size > 0:
                            try:
                                face_tensor = transform(face)
                                frames.append(face_tensor)
                                
                                if len(frames) >= max_faces:
                                    break
                            except Exception as e:
                                logger.warning(f"Error processing face: {e}")
                                continue
                                
            except Exception as e:
                logger.warning(f"Error processing frame {frame_count}: {e}")
                continue
        
        cap.release()
        
        if not frames:
            logger.warning(f"No faces detected in video: {video_path}")
            result = torch.empty(0, 3, 224, 224)
        else:
            result = torch.stack(frames)
        
        # Cache the result
        if use_cache:
            with _cache_lock:
                _face_cache[cache_key] = result
        
        processing_time = time.time() - start_time
        logger.info(f"Face extraction completed in {processing_time:.2f}s for {video_path}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error extracting faces from {video_path}: {e}")
        return torch.empty(0, 3, 224, 224)

def extract_faces_from_image(image_path, max_faces=10, min_face_size=20, use_cache=True):
    """
    Extract faces from a single image with performance optimizations
    
    Args:
        image_path: Path to the image file
        max_faces: Maximum number of faces to extract
        min_face_size: Minimum face size to consider (in pixels)
        use_cache: Whether to use caching for repeated analysis
        
    Returns:
        torch.Tensor: Tensor of face images (N, 3, 224, 224)
    """
    if use_cache:
        cache_key = get_cache_key(image_path, max_faces, min_face_size)
        with _cache_lock:
            if cache_key in _face_cache:
                logger.info(f"Using cached faces for {image_path}")
                return _face_cache[cache_key]
    
    try:
        start_time = time.time()
        mtcnn = get_mtcnn()
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        boxes, _ = mtcnn.detect(image_rgb)
        
        frames = []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                
                # Check minimum face size
                face_width = x2 - x1
                face_height = y2 - y1
                if face_width < min_face_size or face_height < min_face_size:
                    continue
                
                # Extract face with some padding
                padding = int(min(face_width, face_height) * 0.1)
                y1 = max(0, y1 - padding)
                y2 = min(image.shape[0], y2 + padding)
                x1 = max(0, x1 - padding)
                x2 = min(image.shape[1], x2 + padding)
                
                face = image_rgb[y1:y2, x1:x2]
                
                if face.size > 0:
                    try:
                        face_tensor = transform(face)
                        frames.append(face_tensor)
                        
                        if len(frames) >= max_faces:
                            break
                    except Exception as e:
                        logger.warning(f"Error processing face: {e}")
                        continue
        
        if not frames:
            logger.warning(f"No faces detected in image: {image_path}")
            result = torch.empty(0, 3, 224, 224)
        else:
            result = torch.stack(frames)
        
        # Cache the result
        if use_cache:
            with _cache_lock:
                _face_cache[cache_key] = result
        
        processing_time = time.time() - start_time
        logger.info(f"Face extraction completed in {processing_time:.2f}s for {image_path}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error extracting faces from {image_path}: {e}")
        return torch.empty(0, 3, 224, 224)

def analyze_image(image_path, model, threshold=0.5):
    """
    Analyze a single image for deepfake detection with optimizations
    
    Args:
        image_path: Path to the image file
        model: Pre-trained deepfake detection model
        threshold: Threshold for classification
        
    Returns:
        dict: Analysis results
    """
    try:
        from datetime import datetime
        
        start_time = time.time()
        
        # Extract faces from image
        faces = extract_faces_from_image(image_path)
        
        if faces.size(0) == 0:
            return {
                'decision': 'UNKNOWN',
                'confidence': 0.0,
                'fake_probability': 0.0,
                'faces_detected': 0,
                'error': 'No faces detected in image',
                'timestamp': datetime.now().isoformat(),
                'processing_time': time.time() - start_time
            }
        
        # Run inference
        with torch.no_grad():
            outputs = model(faces)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            fake_probs = probabilities[:, 1]  # Probability of being fake
            
            # Calculate overall fake probability
            fake_ratio = fake_probs.mean().item()
            confidence = max(fake_ratio, 1 - fake_ratio)
            
            # Make decision
            if fake_ratio > threshold:
                decision = "BLOCKED"
            else:
                decision = "PASSED"
        
        processing_time = time.time() - start_time
        
        return {
            'decision': decision,
            'confidence': confidence,
            'fake_probability': fake_ratio,
            'faces_detected': faces.size(0),
            'face_analysis': fake_probs.tolist(),
            'timestamp': datetime.now().isoformat(),
            'processing_time': processing_time
        }
        
    except Exception as e:
        logger.error(f"Error analyzing image: {e}")
        return {
            'decision': 'ERROR',
            'confidence': 0.0,
            'fake_probability': 0.0,
            'faces_detected': 0,
            'error': str(e),
            'timestamp': datetime.now().isoformat(),
            'processing_time': time.time() - start_time
        }

def create_test_image(output_path="test_image.jpg", size=(640, 480)):
    """
    Create a test image with a simple pattern for testing
    
    Args:
        output_path: Path to save the test image
        size: Image size (width, height)
        
    Returns:
        str: Path to the created test image
    """
    try:
        # Create a test image with a colored rectangle and text
        image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        
        # Add a colored rectangle
        cv2.rectangle(image, (100, 100), (300, 300), (0, 255, 0), -1)
        
        # Add text
        cv2.putText(image, 'Test Image', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(image, 'No faces detected', (50, size[1] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Save the image
        cv2.imwrite(output_path, image)
        logger.info(f"Test image created: {output_path}")
        
        return output_path
        
    except Exception as e:
        logger.error(f"Error creating test image: {e}")
        return None

def get_image_info(image_path):
    """
    Get basic information about an image file
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: Image information
    """
    try:
        # Read image
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Get image properties
        height, width = image.shape[:2]
        channels = image.shape[2] if len(image.shape) > 2 else 1
        
        info = {
            'width': width,
            'height': height,
            'channels': channels,
            'size_bytes': os.path.getsize(image_path),
            'format': os.path.splitext(image_path)[1].lower()
        }
        
        return info
        
    except Exception as e:
        logger.error(f"Error getting image info for {image_path}: {e}")
        return None

def clear_cache():
    """Clear the face detection cache"""
    global _face_cache
    with _cache_lock:
        _face_cache.clear()
    logger.info("Face detection cache cleared")

def get_cache_stats():
    """Get cache statistics"""
    with _cache_lock:
        return {
            'cache_size': len(_face_cache),
            'cached_files': list(_face_cache.keys())
        }

def preprocess_video(video_path, output_dir=None, max_frames=30):
    """
    Preprocess video for analysis by extracting key frames
    
    Args:
        video_path: Path to the video file
        output_dir: Directory to save extracted frames (optional)
        max_frames: Maximum number of frames to extract
        
    Returns:
        list: List of frame paths or None if output_dir not specified
    """
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        logger.info(f"Video info: {total_frames} frames, {fps:.2f} fps, {duration:.2f}s duration")
        
        frame_paths = []
        frame_interval = max(1, total_frames // max_frames)
        
        for i in range(0, total_frames, frame_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            
            if ret and output_dir:
                frame_path = os.path.join(output_dir, f"frame_{i:06d}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
            
            if len(frame_paths) >= max_frames:
                break
        
        cap.release()
        
        if output_dir:
            logger.info(f"Extracted {len(frame_paths)} frames to {output_dir}")
            return frame_paths
        else:
            return None
            
    except Exception as e:
        logger.error(f"Error preprocessing video {video_path}: {e}")
        return None

def get_video_info(video_path):
    """
    Get basic information about a video file
    
    Args:
        video_path: Path to the video file
        
    Returns:
        dict: Video information
    """
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        info = {
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0,
            'codec': int(cap.get(cv2.CAP_PROP_FOURCC))
        }
        
        cap.release()
        return info
        
    except Exception as e:
        logger.error(f"Error getting video info for {video_path}: {e}")
        return None
