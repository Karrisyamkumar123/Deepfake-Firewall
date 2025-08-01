import torch
import torch.nn.functional as F
from detector.model import DeepfakeDetector
from detector.utils import extract_faces, analyze_image, create_test_image, get_image_info, clear_cache, get_cache_stats
import sys
import os
import argparse
import json
from datetime import datetime
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DeepfakeFirewall:
    def __init__(self, model_path="detector.pth", threshold=0.5, device=None, max_workers=4):
        """
        Initialize the Deepfake Firewall with performance optimizations
        
        Args:
            model_path: Path to the trained model weights
            threshold: Threshold for classifying as fake (0.0 to 1.0)
            device: Device to run inference on ('cpu' or 'cuda')
            max_workers: Maximum number of worker threads for batch processing
        """
        self.threshold = threshold
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_workers = max_workers
        
        # Load model
        try:
            self.model = DeepfakeDetector()
            if os.path.exists(model_path):
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                logger.info(f"Model loaded from {model_path}")
            else:
                logger.warning(f"Model file {model_path} not found. Using untrained model.")
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def analyze_video(self, video_path, use_cache=True):
        """
        Analyze a video for deepfake detection with optimizations
        
        Args:
            video_path: Path to the video file
            use_cache: Whether to use caching for face detection
            
        Returns:
            dict: Analysis results including confidence scores and decision
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        start_time = time.time()
        logger.info(f"Analyzing video: {video_path}")
        
        try:
            # Extract faces from video
            faces = extract_faces(video_path, use_cache=use_cache)
            
            if faces.size(0) == 0:
                processing_time = time.time() - start_time
                return {
                    'decision': 'UNKNOWN',
                    'confidence': 0.0,
                    'fake_probability': 0.0,
                    'faces_detected': 0,
                    'error': 'No faces detected in video',
                    'processing_time': processing_time
                }
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(faces)
                probabilities = F.softmax(outputs, dim=1)
                fake_probs = probabilities[:, 1]  # Probability of being fake
                
                # Calculate overall fake probability
                fake_ratio = fake_probs.mean().item()
                confidence = max(fake_ratio, 1 - fake_ratio)
                
                # Make decision
                if fake_ratio > self.threshold:
                    decision = "BLOCKED"
                else:
                    decision = "PASSED"
            
            processing_time = time.time() - start_time
            
            return {
                'decision': decision,
                'confidence': confidence,
                'fake_probability': fake_ratio,
                'faces_detected': faces.size(0),
                'frame_analysis': fake_probs.tolist(),
                'timestamp': datetime.now().isoformat(),
                'processing_time': processing_time
            }
            
        except Exception as e:
            logger.error(f"Error analyzing video: {e}")
            processing_time = time.time() - start_time
            return {
                'decision': 'ERROR',
                'confidence': 0.0,
                'fake_probability': 0.0,
                'faces_detected': 0,
                'error': str(e),
                'processing_time': processing_time
            }
    
    def analyze_image_file(self, image_path, use_cache=True):
        """
        Analyze an image for deepfake detection with optimizations
        
        Args:
            image_path: Path to the image file
            use_cache: Whether to use caching for face detection
            
        Returns:
            dict: Analysis results including confidence scores and decision
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        logger.info(f"Analyzing image: {image_path}")
        
        try:
            # Use the analyze_image function from utils
            result = analyze_image(image_path, self.model, self.threshold)
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing image: {e}")
            return {
                'decision': 'ERROR',
                'confidence': 0.0,
                'fake_probability': 0.0,
                'faces_detected': 0,
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'processing_time': 0.0
            }
    
    def _analyze_single_file(self, file_path, file_type):
        """Helper function for batch processing"""
        try:
            if file_type == 'video':
                return self.analyze_video(file_path)
            else:  # image
                return self.analyze_image_file(file_path)
        except Exception as e:
            return {
                'decision': 'ERROR',
                'confidence': 0.0,
                'fake_probability': 0.0,
                'faces_detected': 0,
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'processing_time': 0.0
            }
    
    def check_video(self, video_path, verbose=True):
        """
        Check a video and print results
        
        Args:
            video_path: Path to the video file
            verbose: Whether to print detailed results
        """
        results = self.analyze_video(video_path)
        
        if verbose:
            self._print_results(results, video_path, "video")
        
        return results
    
    def check_image(self, image_path, verbose=True):
        """
        Check an image and print results
        
        Args:
            image_path: Path to the image file
            verbose: Whether to print detailed results
        """
        results = self.analyze_image_file(image_path)
        
        if verbose:
            self._print_results(results, image_path, "image")
        
        return results
    
    def _print_results(self, results, file_path, file_type="file"):
        """Print analysis results in a formatted way"""
        print("\n" + "="*60)
        print("🔒 DEEPFAKE FIREWALL ANALYSIS")
        print("="*60)
        print(f"📁 {file_type.title()}: {os.path.basename(file_path)}")
        print(f"🕒 Timestamp: {results.get('timestamp', 'N/A')}")
        print(f"👥 Faces Detected: {results['faces_detected']}")
        print(f"🎯 Fake Probability: {results['fake_probability']:.3f}")
        print(f"📊 Confidence: {results['confidence']:.3f}")
        if 'processing_time' in results:
            print(f"⏱️  Processing Time: {results['processing_time']:.2f}s")
        
        if results['decision'] == 'BLOCKED':
            print("🚫 RESULT: BLOCKED by Deepfake Firewall!")
            print("⚠️  This content appears to contain deepfake elements")
        elif results['decision'] == 'PASSED':
            print("✅ RESULT: Passed Deepfake Firewall")
            print("✅ This content appears to be authentic")
        elif results['decision'] == 'UNKNOWN':
            print("❓ RESULT: Unknown (no faces detected)")
        else:
            print(f"❌ RESULT: Error - {results.get('error', 'Unknown error')}")
        
        print("="*60)
    
    def batch_check(self, directory_path, output_file=None, file_types=None, use_parallel=True):
        """
        Check multiple files in a directory with parallel processing
        
        Args:
            directory_path: Directory containing files to check
            output_file: Optional file to save results as JSON
            file_types: List of file types to process (default: videos and images)
            use_parallel: Whether to use parallel processing
        """
        if file_types is None:
            file_types = ['video', 'image']
        
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']
        
        files_to_process = []
        
        for file in os.listdir(directory_path):
            file_path = os.path.join(directory_path, file)
            if os.path.isfile(file_path):
                file_ext = os.path.splitext(file)[1].lower()
                
                if 'video' in file_types and file_ext in video_extensions:
                    files_to_process.append((file_path, 'video'))
                elif 'image' in file_types and file_ext in image_extensions:
                    files_to_process.append((file_path, 'image'))
        
        if not files_to_process:
            logger.warning(f"No supported files found in {directory_path}")
            return
        
        results = {}
        logger.info(f"Found {len(files_to_process)} files to analyze")
        
        start_time = time.time()
        
        if use_parallel and len(files_to_process) > 1:
            # Use parallel processing for multiple files
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all tasks
                future_to_file = {
                    executor.submit(self._analyze_single_file, file_path, file_type): (file_path, file_type)
                    for file_path, file_type in files_to_process
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_file):
                    file_path, file_type = future_to_file[future]
                    filename = os.path.basename(file_path)
                    
                    try:
                        result = future.result()
                        results[filename] = {
                            'type': file_type,
                            **result
                        }
                        logger.info(f"Completed: {filename} ({file_type})")
                    except Exception as e:
                        results[filename] = {
                            'type': file_type,
                            'error': str(e)
                        }
                        logger.error(f"Error processing {filename}: {e}")
        else:
            # Sequential processing
            for file_path, file_type in files_to_process:
                filename = os.path.basename(file_path)
                logger.info(f"Processing: {filename} ({file_type})")
                
                try:
                    result = self._analyze_single_file(file_path, file_type)
                    results[filename] = {
                        'type': file_type,
                        **result
                    }
                except Exception as e:
                    results[filename] = {
                        'type': file_type,
                        'error': str(e)
                    }
        
        total_time = time.time() - start_time
        
        # Save results if output file specified
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to {output_file}")
        
        # Print summary
        blocked_count = sum(1 for r in results.values() if r.get('decision') == 'BLOCKED')
        passed_count = sum(1 for r in results.values() if r.get('decision') == 'PASSED')
        
        print(f"\n📊 BATCH ANALYSIS SUMMARY:")
        print(f"Total files: {len(files_to_process)}")
        print(f"✅ Passed: {passed_count}")
        print(f"🚫 Blocked: {blocked_count}")
        print(f"❓ Unknown/Error: {len(files_to_process) - blocked_count - passed_count}")
        print(f"⏱️  Total processing time: {total_time:.2f}s")
        print(f"📈 Average time per file: {total_time/len(files_to_process):.2f}s")
        
        # Clear memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return results
    
    def create_test_files(self):
        """Create test video and image files for testing"""
        try:
            from detector.utils import create_test_video
            
            # Create test video
            test_video = create_test_video()
            if test_video:
                print(f"✅ Test video created: {test_video}")
            
            # Create test image
            test_image = create_test_image()
            if test_image:
                print(f"✅ Test image created: {test_image}")
            
            return True
        except Exception as e:
            logger.error(f"Error creating test files: {e}")
            return False
    
    def clear_cache(self):
        """Clear the face detection cache"""
        clear_cache()
        logger.info("Cache cleared")
    
    def get_cache_stats(self):
        """Get cache statistics"""
        return get_cache_stats()

def main():
    parser = argparse.ArgumentParser(description='Deepfake Detection Firewall')
    parser.add_argument('input', help='Video/image file or directory to analyze')
    parser.add_argument('--model', default='detector.pth', help='Path to model weights')
    parser.add_argument('--threshold', type=float, default=0.5, help='Threshold for fake detection (0.0-1.0)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], help='Device to use for inference')
    parser.add_argument('--batch', action='store_true', help='Process directory in batch mode')
    parser.add_argument('--output', help='Output file for batch results (JSON)')
    parser.add_argument('--quiet', action='store_true', help='Suppress verbose output')
    parser.add_argument('--type', choices=['video', 'image', 'both'], default='both', 
                       help='Type of files to process in batch mode')
    parser.add_argument('--create-test', action='store_true', help='Create test files')
    parser.add_argument('--workers', type=int, default=4, help='Number of worker threads for batch processing')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching')
    parser.add_argument('--clear-cache', action='store_true', help='Clear the cache')
    parser.add_argument('--cache-stats', action='store_true', help='Show cache statistics')
    
    args = parser.parse_args()
    
    try:
        # Initialize firewall
        firewall = DeepfakeFirewall(
            model_path=args.model,
            threshold=args.threshold,
            device=args.device,
            max_workers=args.workers
        )
        
        # Handle cache operations
        if args.clear_cache:
            firewall.clear_cache()
            return
        
        if args.cache_stats:
            stats = firewall.get_cache_stats()
            print(f"Cache size: {stats['cache_size']}")
            print(f"Cached files: {len(stats['cached_files'])}")
            return
        
        # Create test files if requested
        if args.create_test:
            firewall.create_test_files()
            return
        
        if args.batch or os.path.isdir(args.input):
            # Batch processing
            file_types = ['video', 'image'] if args.type == 'both' else [args.type]
            firewall.batch_check(args.input, args.output, file_types, use_parallel=not args.no_cache)
        else:
            # Single file processing
            file_ext = os.path.splitext(args.input)[1].lower()
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']
            
            if file_ext in video_extensions:
                firewall.check_video(args.input, verbose=not args.quiet)
            elif file_ext in image_extensions:
                firewall.check_image(args.input, verbose=not args.quiet)
            else:
                print(f"❌ Unsupported file type: {file_ext}")
                print(f"Supported video formats: {', '.join(video_extensions)}")
                print(f"Supported image formats: {', '.join(image_extensions)}")
                sys.exit(1)
            
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
