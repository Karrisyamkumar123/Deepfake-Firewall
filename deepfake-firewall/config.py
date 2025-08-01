"""
Configuration file for Deepfake Firewall
"""

import os
from pathlib import Path

# Model Configuration
MODEL_CONFIG = {
    'model_path': 'detector.pth',
    'threshold': 0.5,
    'device': 'auto',  # 'auto', 'cpu', or 'cuda'
    'max_faces': 10,
    'min_face_size': 20,
    'face_padding': 0.1,  # 10% padding around detected faces
}

# Video Processing Configuration
VIDEO_CONFIG = {
    'supported_formats': ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'],
    'max_file_size': 100 * 1024 * 1024,  # 100MB
    'max_frames_to_check': 100,
    'frame_skip': 3,  # Process every 3rd frame for performance
    'output_resolution': (224, 224),
}

# Web Interface Configuration
WEB_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'upload_folder': 'uploads',
    'results_folder': 'results',
    'max_content_length': 100 * 1024 * 1024,  # 100MB
}

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 8,
    'learning_rate': 0.001,
    'epochs': 50,
    'validation_split': 0.2,
    'num_workers': 2,
    'scheduler_step_size': 10,
    'scheduler_gamma': 0.5,
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'deepfake_firewall.log',
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    'use_gpu': True,
    'gpu_memory_fraction': 0.8,
    'enable_mixed_precision': False,
    'num_threads': 4,
}

def get_device():
    """Get the device to use for inference"""
    if MODEL_CONFIG['device'] == 'auto':
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return MODEL_CONFIG['device']

def create_directories():
    """Create necessary directories"""
    directories = [
        WEB_CONFIG['upload_folder'],
        WEB_CONFIG['results_folder'],
        'logs',
        'models',
        'data/real',
        'data/fake',
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

def load_config_from_env():
    """Load configuration from environment variables"""
    # Model config
    if os.getenv('MODEL_PATH'):
        MODEL_CONFIG['model_path'] = os.getenv('MODEL_PATH')
    
    if os.getenv('DETECTION_THRESHOLD'):
        MODEL_CONFIG['threshold'] = float(os.getenv('DETECTION_THRESHOLD'))
    
    if os.getenv('DEVICE'):
        MODEL_CONFIG['device'] = os.getenv('DEVICE')
    
    # Web config
    if os.getenv('WEB_HOST'):
        WEB_CONFIG['host'] = os.getenv('WEB_HOST')
    
    if os.getenv('WEB_PORT'):
        WEB_CONFIG['port'] = int(os.getenv('WEB_PORT'))
    
    if os.getenv('DEBUG'):
        WEB_CONFIG['debug'] = os.getenv('DEBUG').lower() == 'true'
    
    # Performance config
    if os.getenv('USE_GPU'):
        PERFORMANCE_CONFIG['use_gpu'] = os.getenv('USE_GPU').lower() == 'true'

# Load environment variables on import
load_config_from_env() 