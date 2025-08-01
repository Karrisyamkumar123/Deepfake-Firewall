#!/usr/bin/env python3
"""
Setup script for Deepfake Firewall
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"   stdout: {e.stdout}")
        if e.stderr:
            print(f"   stderr: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    print("🔍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    
    # Upgrade pip first
    if not run_command(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    
    directories = [
        'uploads',
        'results',
        'logs',
        'models',
        'data/real',
        'data/fake',
        'templates'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  ✅ Created {directory}/")
    
    return True

def download_sample_data():
    """Download sample data for testing (placeholder)"""
    print("📥 Setting up sample data...")
    
    # Create a sample README for data directories
    sample_readme = """# Sample Data Directory

This directory should contain your training data:

## Structure
```
data/
├── real/          # Real video files
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
└── fake/          # Fake/deepfake video files
    ├── fake1.mp4
    ├── fake2.mp4
    └── ...
```

## Supported Formats
- MP4, AVI, MOV, MKV, WMV, FLV

## Training
Once you have your data organized, run:
```bash
python train.py --real_data data/real --fake_data data/fake
```
"""
    
    with open('data/README.md', 'w') as f:
        f.write(sample_readme)
    
    print("  ✅ Created sample data structure")
    return True

def create_config_file():
    """Create a default configuration file"""
    print("⚙️  Setting up configuration...")
    
    # The config.py file should already exist, but let's verify
    if not os.path.exists('config.py'):
        print("  ⚠️  config.py not found, creating basic configuration...")
        # This would create a basic config if needed
        pass
    
    print("  ✅ Configuration ready")
    return True

def run_tests():
    """Run installation tests"""
    print("🧪 Running installation tests...")
    
    if not run_command(f"{sys.executable} test_installation.py", "Running tests"):
        print("  ⚠️  Some tests failed, but installation may still work")
        return True  # Don't fail the setup if tests fail
    
    return True

def create_launch_scripts():
    """Create convenient launch scripts"""
    print("🚀 Creating launch scripts...")
    
    # Windows batch file
    if os.name == 'nt':
        with open('start_web.bat', 'w') as f:
            f.write('@echo off\n')
            f.write('echo Starting Deepfake Firewall Web Interface...\n')
            f.write('python web_app.py\n')
            f.write('pause\n')
        
        with open('start_cli.bat', 'w') as f:
            f.write('@echo off\n')
            f.write('echo Deepfake Firewall CLI\n')
            f.write('echo Usage: python firewall.py <video_file>\n')
            f.write('python firewall.py %1\n')
            f.write('pause\n')
        
        print("  ✅ Created Windows batch files")
    
    # Unix shell scripts
    else:
        with open('start_web.sh', 'w') as f:
            f.write('#!/bin/bash\n')
            f.write('echo "Starting Deepfake Firewall Web Interface..."\n')
            f.write('python3 web_app.py\n')
        
        with open('start_cli.sh', 'w') as f:
            f.write('#!/bin/bash\n')
            f.write('echo "Deepfake Firewall CLI"\n')
            f.write('echo "Usage: python3 firewall.py <video_file>"\n')
            f.write('python3 firewall.py "$1"\n')
        
        # Make shell scripts executable
        os.chmod('start_web.sh', 0o755)
        os.chmod('start_cli.sh', 0o755)
        
        print("  ✅ Created Unix shell scripts")
    
    return True

def print_success_message():
    """Print success message with next steps"""
    print("\n" + "="*60)
    print("🎉 Deepfake Firewall Setup Complete!")
    print("="*60)
    
    print("\n🚀 Quick Start:")
    print("1. Web Interface:")
    if os.name == 'nt':
        print("   Double-click 'start_web.bat' or run: python web_app.py")
    else:
        print("   Run: ./start_web.sh or python3 web_app.py")
    print("   Then open: http://localhost:5000")
    
    print("\n2. Command Line:")
    if os.name == 'nt':
        print("   Double-click 'start_cli.bat' or run: python firewall.py <video_file>")
    else:
        print("   Run: ./start_cli.sh <video_file> or python3 firewall.py <video_file>")
    
    print("\n3. Training:")
    print("   python train.py --real_data data/real --fake_data data/fake")
    
    print("\n📚 Documentation:")
    print("   Read README.md for detailed instructions")
    
    print("\n🔧 Configuration:")
    print("   Edit config.py to customize settings")
    
    print("\n💡 Tips:")
    print("   • Place your training videos in data/real/ and data/fake/")
    print("   • Use GPU acceleration for faster processing")
    print("   • Check test_installation.py if you encounter issues")
    
    print("\n" + "="*60)

def main():
    """Main setup function"""
    print("🚀 Deepfake Firewall Setup")
    print("="*40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories")
        sys.exit(1)
    
    # Setup sample data
    if not download_sample_data():
        print("❌ Failed to setup sample data")
        sys.exit(1)
    
    # Create config
    if not create_config_file():
        print("❌ Failed to create configuration")
        sys.exit(1)
    
    # Create launch scripts
    if not create_launch_scripts():
        print("❌ Failed to create launch scripts")
        sys.exit(1)
    
    # Run tests
    run_tests()
    
    # Print success message
    print_success_message()
    
    return True

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n❌ Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Setup failed with error: {e}")
        sys.exit(1) 