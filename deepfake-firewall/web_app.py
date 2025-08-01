from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import tempfile
import json
from datetime import datetime
from firewall import DeepfakeFirewall
import logging
import time
from functools import lru_cache
import threading

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Initialize firewall with thread safety
firewall = None
firewall_lock = threading.Lock()

def init_firewall():
    """Initialize the deepfake firewall with thread safety"""
    global firewall
    with firewall_lock:
        if firewall is None:
            try:
                firewall = DeepfakeFirewall(max_workers=4)  # Optimize for web usage
                logger.info("Firewall initialized successfully")
                return True
            except Exception as e:
                logger.error(f"Failed to initialize firewall: {e}")
                return False
    return True

# Cache for file type detection
@lru_cache(maxsize=1000)
def get_file_type(filename):
    """Get file type from extension"""
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    ext = os.path.splitext(filename)[1].lower()
    if ext in video_extensions:
        return 'video'
    elif ext in image_extensions:
        return 'image'
    else:
        return 'unknown'

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and analysis with performance optimizations"""
    start_time = time.time()
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file extension
        allowed_video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
        allowed_image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        allowed_extensions = allowed_video_extensions | allowed_image_extensions
        
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({'error': f'Unsupported file type. Allowed: {", ".join(allowed_extensions)}'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Analyze file
        if not init_firewall():
            return jsonify({'error': 'Failed to initialize firewall'}), 500
        
        # Determine file type and analyze accordingly
        if file_ext in allowed_video_extensions:
            results = firewall.analyze_video(filepath)
            file_type = 'video'
        else:  # image
            results = firewall.analyze_image_file(filepath)
            file_type = 'image'
        
        # Save results
        results['filename'] = filename
        results['file_type'] = file_type
        results['upload_time'] = datetime.now().isoformat()
        results['total_time'] = time.time() - start_time
        
        results_file = os.path.join(app.config['RESULTS_FOLDER'], f"{timestamp}_results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error processing upload: {e}")
        return jsonify({'error': str(e), 'total_time': time.time() - start_time}), 500

@app.route('/batch', methods=['POST'])
def batch_upload():
    """Handle batch file upload with parallel processing"""
    start_time = time.time()
    
    try:
        if 'files[]' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files[]')
        if not files or files[0].filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        # Check file extensions
        allowed_video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
        allowed_image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        allowed_extensions = allowed_video_extensions | allowed_image_extensions
        
        uploaded_files = []
        
        for file in files:
            file_ext = os.path.splitext(file.filename)[1].lower()
            if file_ext not in allowed_extensions:
                continue
            
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            uploaded_files.append((filepath, file_ext))
        
        if not uploaded_files:
            return jsonify({'error': 'No valid files uploaded'}), 400
        
        # Initialize firewall
        if not init_firewall():
            return jsonify({'error': 'Failed to initialize firewall'}), 500
        
        # Analyze all files with parallel processing
        batch_results = {}
        for filepath, file_ext in uploaded_files:
            filename = os.path.basename(filepath)
            try:
                if file_ext in allowed_video_extensions:
                    result = firewall.analyze_video(filepath)
                    file_type = 'video'
                else:
                    result = firewall.analyze_image_file(filepath)
                    file_type = 'image'
                
                batch_results[filename] = {
                    'type': file_type,
                    **result
                }
            except Exception as e:
                batch_results[filename] = {
                    'type': 'unknown',
                    'error': str(e)
                }
            finally:
                # Clean up
                if os.path.exists(filepath):
                    os.remove(filepath)
        
        # Save batch results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = os.path.join(app.config['RESULTS_FOLDER'], f"batch_{timestamp}_results.json")
        with open(results_file, 'w') as f:
            json.dump(batch_results, f, indent=2)
        
        total_time = time.time() - start_time
        batch_results['total_time'] = total_time
        batch_results['files_processed'] = len(uploaded_files)
        
        return jsonify(batch_results)
        
    except Exception as e:
        logger.error(f"Error processing batch upload: {e}")
        return jsonify({'error': str(e), 'total_time': time.time() - start_time}), 500

@app.route('/status')
def status():
    """Get firewall status with performance metrics"""
    try:
        if firewall is None:
            return jsonify({'status': 'not_initialized'})
        
        # Get cache statistics
        cache_stats = firewall.get_cache_stats()
        
        return jsonify({
            'status': 'ready',
            'device': firewall.device,
            'threshold': firewall.threshold,
            'max_workers': firewall.max_workers,
            'cache_size': cache_stats['cache_size'],
            'cached_files': len(cache_stats['cached_files'])
        })
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)})

@app.route('/results/<filename>')
def get_results(filename):
    """Get saved results"""
    try:
        results_path = os.path.join(app.config['RESULTS_FOLDER'], filename)
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                return jsonify(json.load(f))
        else:
            return jsonify({'error': 'Results not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/cache/clear', methods=['POST'])
def clear_cache():
    """Clear the face detection cache"""
    try:
        if firewall:
            firewall.clear_cache()
            return jsonify({'message': 'Cache cleared successfully'})
        else:
            return jsonify({'error': 'Firewall not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/cache/stats')
def cache_stats():
    """Get cache statistics"""
    try:
        if firewall:
            stats = firewall.get_cache_stats()
            return jsonify(stats)
        else:
            return jsonify({'error': 'Firewall not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    try:
        if firewall is None:
            return jsonify({'status': 'unhealthy', 'reason': 'firewall_not_initialized'}), 503
        
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'device': firewall.device
        })
    except Exception as e:
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 503

if __name__ == '__main__':
    # Initialize firewall on startup
    init_firewall()
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True) 