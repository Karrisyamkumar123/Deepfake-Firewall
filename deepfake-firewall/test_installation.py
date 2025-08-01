#!/usr/bin/env python3
"""
Test script to verify Deepfake Firewall installation and basic functionality
"""

import sys
import os
import importlib
import torch
import cv2
import numpy as np
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'torch',
        'torchvision',
        'cv2',
        'numpy',
        'sklearn',
        'facenet_pytorch',
        'flask',
        'tqdm'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError as e:
            print(f"  ❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    else:
        print("✅ All packages imported successfully!")
        return True

def test_pytorch():
    """Test PyTorch installation and CUDA availability"""
    print("\n🔍 Testing PyTorch...")
    
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Test basic tensor operations
    try:
        x = torch.randn(3, 224, 224)
        y = torch.randn(3, 224, 224)
        z = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        print("  ✅ Basic tensor operations work")
    except Exception as e:
        print(f"  ❌ Tensor operations failed: {e}")
        return False
    
    return True

def test_opencv():
    """Test OpenCV installation"""
    print("\n🔍 Testing OpenCV...")
    
    print(f"  OpenCV version: {cv2.__version__}")
    
    # Test basic image operations
    try:
        # Create a test image
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Test basic operations
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(test_image, (50, 50))
        
        print("  ✅ Basic OpenCV operations work")
    except Exception as e:
        print(f"  ❌ OpenCV operations failed: {e}")
        return False
    
    return True

def test_model_loading():
    """Test if the deepfake detection model can be loaded"""
    print("\n🔍 Testing model loading...")
    
    try:
        from detector.model import DeepfakeDetector
        
        # Create model instance
        model = DeepfakeDetector()
        print("  ✅ Model created successfully")
        
        # Test forward pass with dummy data
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"  ✅ Model forward pass works (output shape: {output.shape})")
        
        # Test model loading from file (if exists)
        if os.path.exists('detector.pth'):
            model.load_state_dict(torch.load('detector.pth', map_location='cpu'))
            print("  ✅ Pre-trained model loaded successfully")
        else:
            print("  ⚠️  No pre-trained model found (detector.pth)")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Model loading failed: {e}")
        return False

def test_face_detection():
    """Test face detection functionality"""
    print("\n🔍 Testing face detection...")
    
    try:
        from detector.utils import extract_faces
        
        # Create a dummy video-like tensor
        dummy_faces = torch.randn(5, 3, 224, 224)
        
        print("  ✅ Face detection utilities imported")
        
        # Test MTCNN import
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(keep_all=True, device='cpu')
        print("  ✅ MTCNN face detector initialized")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Face detection test failed: {e}")
        return False

def test_firewall():
    """Test the main firewall functionality"""
    print("\n🔍 Testing firewall functionality...")
    
    try:
        from firewall import DeepfakeFirewall
        
        # Initialize firewall
        firewall = DeepfakeFirewall()
        print("  ✅ Firewall initialized successfully")
        
        # Test configuration
        print(f"  Device: {firewall.device}")
        print(f"  Threshold: {firewall.threshold}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Firewall test failed: {e}")
        return False

def test_web_interface():
    """Test web interface components"""
    print("\n🔍 Testing web interface...")
    
    try:
        from flask import Flask
        app = Flask(__name__)
        print("  ✅ Flask web framework works")
        
        # Test template directory
        if os.path.exists('templates/index.html'):
            print("  ✅ Web template found")
        else:
            print("  ⚠️  Web template not found")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Web interface test failed: {e}")
        return False

def create_test_video():
    """Create a simple test video for testing"""
    print("\n🔍 Creating test video...")
    
    try:
        # Create a simple test video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('test_video.mp4', fourcc, 20.0, (640, 480))
        
        for i in range(30):  # 30 frames
            # Create a frame with a colored rectangle
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), -1)
            cv2.putText(frame, f'Frame {i}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            out.write(frame)
        
        out.release()
        print("  ✅ Test video created: test_video.mp4")
        return True
        
    except Exception as e:
        print(f"  ❌ Test video creation failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Deepfake Firewall Installation Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_pytorch,
        test_opencv,
        test_model_loading,
        test_face_detection,
        test_firewall,
        test_web_interface,
        create_test_video
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  ❌ Test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Installation is complete.")
        print("\n🚀 You can now use the Deepfake Firewall:")
        print("  • Command line: python firewall.py video.mp4")
        print("  • Web interface: python web_app.py")
        print("  • Training: python train.py --real_data data/real --fake_data data/fake")
    else:
        print("❌ Some tests failed. Please check the installation.")
        print("\n💡 Troubleshooting tips:")
        print("  • Make sure all dependencies are installed: pip install -r requirements.txt")
        print("  • Check if CUDA is properly installed (for GPU support)")
        print("  • Verify Python version (3.8+ required)")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 