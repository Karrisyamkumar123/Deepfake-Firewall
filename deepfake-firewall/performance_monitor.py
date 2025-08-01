#!/usr/bin/env python3
"""
Performance Monitor for Deepfake Firewall
Monitors system performance and provides optimization recommendations
"""

import psutil
import time
import json
import os
import logging
from datetime import datetime
import threading
from collections import deque
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PerformanceMonitor:
    def __init__(self, history_size=100):
        """
        Initialize performance monitor
        
        Args:
            history_size: Number of historical measurements to keep
        """
        self.history_size = history_size
        self.cpu_history = deque(maxlen=history_size)
        self.memory_history = deque(maxlen=history_size)
        self.gpu_history = deque(maxlen=history_size)
        self.disk_history = deque(maxlen=history_size)
        self.network_history = deque(maxlen=history_size)
        
        self.monitoring = False
        self.monitor_thread = None
        
        # Performance thresholds
        self.thresholds = {
            'cpu_warning': 80.0,
            'cpu_critical': 95.0,
            'memory_warning': 85.0,
            'memory_critical': 95.0,
            'gpu_warning': 80.0,
            'gpu_critical': 95.0,
            'disk_warning': 90.0,
            'disk_critical': 95.0
        }
    
    def get_system_info(self):
        """Get basic system information"""
        return {
            'cpu_count': psutil.cpu_count(),
            'cpu_freq': psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
            'memory_total': psutil.virtual_memory().total,
            'disk_total': psutil.disk_usage('/').total,
            'gpu_available': torch.cuda.is_available(),
            'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
        }
    
    def get_current_metrics(self):
        """Get current system metrics"""
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_used': psutil.virtual_memory().used,
            'memory_available': psutil.virtual_memory().available,
            'disk_percent': psutil.disk_usage('/').percent,
            'disk_used': psutil.disk_usage('/').used,
            'disk_free': psutil.disk_usage('/').free
        }
        
        # GPU metrics if available
        if torch.cuda.is_available():
            try:
                gpu_memory = torch.cuda.memory_stats()
                metrics['gpu_percent'] = gpu_memory.get('allocated_bytes.all.current', 0) / gpu_memory.get('reserved_bytes.all.current', 1) * 100
                metrics['gpu_memory_used'] = gpu_memory.get('allocated_bytes.all.current', 0)
                metrics['gpu_memory_total'] = gpu_memory.get('reserved_bytes.all.current', 0)
            except Exception as e:
                logger.warning(f"Could not get GPU metrics: {e}")
                metrics['gpu_percent'] = 0
                metrics['gpu_memory_used'] = 0
                metrics['gpu_memory_total'] = 0
        else:
            metrics['gpu_percent'] = 0
            metrics['gpu_memory_used'] = 0
            metrics['gpu_memory_total'] = 0
        
        # Network metrics
        try:
            net_io = psutil.net_io_counters()
            metrics['network_bytes_sent'] = net_io.bytes_sent
            metrics['network_bytes_recv'] = net_io.bytes_recv
        except Exception as e:
            logger.warning(f"Could not get network metrics: {e}")
            metrics['network_bytes_sent'] = 0
            metrics['network_bytes_recv'] = 0
        
        return metrics
    
    def check_alerts(self, metrics):
        """Check for performance alerts"""
        alerts = []
        
        # CPU alerts
        if metrics['cpu_percent'] > self.thresholds['cpu_critical']:
            alerts.append({
                'level': 'CRITICAL',
                'component': 'CPU',
                'message': f"CPU usage is critically high: {metrics['cpu_percent']:.1f}%"
            })
        elif metrics['cpu_percent'] > self.thresholds['cpu_warning']:
            alerts.append({
                'level': 'WARNING',
                'component': 'CPU',
                'message': f"CPU usage is high: {metrics['cpu_percent']:.1f}%"
            })
        
        # Memory alerts
        if metrics['memory_percent'] > self.thresholds['memory_critical']:
            alerts.append({
                'level': 'CRITICAL',
                'component': 'Memory',
                'message': f"Memory usage is critically high: {metrics['memory_percent']:.1f}%"
            })
        elif metrics['memory_percent'] > self.thresholds['memory_warning']:
            alerts.append({
                'level': 'WARNING',
                'component': 'Memory',
                'message': f"Memory usage is high: {metrics['memory_percent']:.1f}%"
            })
        
        # GPU alerts
        if metrics['gpu_percent'] > self.thresholds['gpu_critical']:
            alerts.append({
                'level': 'CRITICAL',
                'component': 'GPU',
                'message': f"GPU usage is critically high: {metrics['gpu_percent']:.1f}%"
            })
        elif metrics['gpu_percent'] > self.thresholds['gpu_warning']:
            alerts.append({
                'level': 'WARNING',
                'component': 'GPU',
                'message': f"GPU usage is high: {metrics['gpu_percent']:.1f}%"
            })
        
        # Disk alerts
        if metrics['disk_percent'] > self.thresholds['disk_critical']:
            alerts.append({
                'level': 'CRITICAL',
                'component': 'Disk',
                'message': f"Disk usage is critically high: {metrics['disk_percent']:.1f}%"
            })
        elif metrics['disk_percent'] > self.thresholds['disk_warning']:
            alerts.append({
                'level': 'WARNING',
                'component': 'Disk',
                'message': f"Disk usage is high: {metrics['disk_percent']:.1f}%"
            })
        
        return alerts
    
    def get_optimization_recommendations(self):
        """Get optimization recommendations based on current metrics"""
        recommendations = []
        
        # Get current metrics
        metrics = self.get_current_metrics()
        system_info = self.get_system_info()
        
        # CPU recommendations
        if metrics['cpu_percent'] > 70:
            recommendations.append({
                'priority': 'HIGH',
                'component': 'CPU',
                'recommendation': 'Consider reducing batch size or using fewer worker threads',
                'action': 'Adjust --workers parameter in firewall.py'
            })
        
        # Memory recommendations
        if metrics['memory_percent'] > 80:
            recommendations.append({
                'priority': 'HIGH',
                'component': 'Memory',
                'recommendation': 'Memory usage is high. Consider clearing cache or reducing concurrent operations',
                'action': 'Use --clear-cache option or restart the application'
            })
        
        # GPU recommendations
        if torch.cuda.is_available() and metrics['gpu_percent'] > 70:
            recommendations.append({
                'priority': 'MEDIUM',
                'component': 'GPU',
                'recommendation': 'GPU usage is high. Consider using CPU for inference',
                'action': 'Set device to CPU in firewall configuration'
            })
        
        # Disk recommendations
        if metrics['disk_percent'] > 85:
            recommendations.append({
                'priority': 'HIGH',
                'component': 'Disk',
                'recommendation': 'Disk space is running low. Clean up temporary files',
                'action': 'Remove files from uploads/ and results/ directories'
            })
        
        # General recommendations
        if len(recommendations) == 0:
            recommendations.append({
                'priority': 'LOW',
                'component': 'System',
                'recommendation': 'System performance is good',
                'action': 'Continue monitoring'
            })
        
        return recommendations
    
    def start_monitoring(self, interval=5):
        """Start continuous monitoring"""
        if self.monitoring:
            logger.warning("Monitoring is already running")
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, args=(interval,))
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info(f"Performance monitoring started with {interval}s interval")
    
    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        logger.info("Performance monitoring stopped")
    
    def _monitor_loop(self, interval):
        """Main monitoring loop"""
        while self.monitoring:
            try:
                metrics = self.get_current_metrics()
                
                # Store in history
                self.cpu_history.append(metrics['cpu_percent'])
                self.memory_history.append(metrics['memory_percent'])
                self.gpu_history.append(metrics['gpu_percent'])
                self.disk_history.append(metrics['disk_percent'])
                
                # Check for alerts
                alerts = self.check_alerts(metrics)
                for alert in alerts:
                    logger.warning(f"{alert['level']}: {alert['message']}")
                
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(interval)
    
    def get_performance_summary(self):
        """Get a summary of performance metrics"""
        if not self.cpu_history:
            return {"error": "No monitoring data available"}
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'system_info': self.get_system_info(),
            'current_metrics': self.get_current_metrics(),
            'averages': {
                'cpu_percent': sum(self.cpu_history) / len(self.cpu_history),
                'memory_percent': sum(self.memory_history) / len(self.memory_history),
                'gpu_percent': sum(self.gpu_history) / len(self.gpu_history),
                'disk_percent': sum(self.disk_history) / len(self.disk_history)
            },
            'peaks': {
                'cpu_percent': max(self.cpu_history),
                'memory_percent': max(self.memory_history),
                'gpu_percent': max(self.gpu_history),
                'disk_percent': max(self.disk_history)
            },
            'alerts': self.check_alerts(self.get_current_metrics()),
            'recommendations': self.get_optimization_recommendations()
        }
        
        return summary
    
    def save_report(self, filename=None):
        """Save performance report to file"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"performance_report_{timestamp}.json"
        
        report = {
            'report_timestamp': datetime.now().isoformat(),
            'performance_summary': self.get_performance_summary(),
            'history': {
                'cpu': list(self.cpu_history),
                'memory': list(self.memory_history),
                'gpu': list(self.gpu_history),
                'disk': list(self.disk_history)
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Performance report saved to {filename}")
        return filename

def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Performance Monitor for Deepfake Firewall')
    parser.add_argument('--monitor', action='store_true', help='Start continuous monitoring')
    parser.add_argument('--interval', type=int, default=5, help='Monitoring interval in seconds')
    parser.add_argument('--summary', action='store_true', help='Show performance summary')
    parser.add_argument('--report', action='store_true', help='Generate performance report')
    parser.add_argument('--output', help='Output file for report')
    
    args = parser.parse_args()
    
    monitor = PerformanceMonitor()
    
    try:
        if args.monitor:
            print("Starting performance monitoring...")
            monitor.start_monitoring(args.interval)
            
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\nStopping monitoring...")
                monitor.stop_monitoring()
        
        elif args.summary:
            summary = monitor.get_performance_summary()
            print(json.dumps(summary, indent=2))
        
        elif args.report:
            filename = monitor.save_report(args.output)
            print(f"Report saved to: {filename}")
        
        else:
            # Default: show current metrics
            metrics = monitor.get_current_metrics()
            system_info = monitor.get_system_info()
            
            print("🔍 DEEPFAKE FIREWALL PERFORMANCE MONITOR")
            print("=" * 50)
            print(f"📊 System Info:")
            print(f"   CPU Cores: {system_info['cpu_count']}")
            print(f"   Memory: {system_info['memory_total'] / (1024**3):.1f} GB")
            print(f"   GPU Available: {system_info['gpu_available']}")
            print(f"   GPU Count: {system_info['gpu_count']}")
            print()
            print(f"📈 Current Metrics:")
            print(f"   CPU Usage: {metrics['cpu_percent']:.1f}%")
            print(f"   Memory Usage: {metrics['memory_percent']:.1f}%")
            print(f"   GPU Usage: {metrics['gpu_percent']:.1f}%")
            print(f"   Disk Usage: {metrics['disk_percent']:.1f}%")
            print()
            
            # Show alerts
            alerts = monitor.check_alerts(metrics)
            if alerts:
                print("⚠️  Alerts:")
                for alert in alerts:
                    print(f"   {alert['level']}: {alert['message']}")
                print()
            
            # Show recommendations
            recommendations = monitor.get_optimization_recommendations()
            print("💡 Recommendations:")
            for rec in recommendations:
                print(f"   {rec['priority']}: {rec['recommendation']}")
                print(f"      Action: {rec['action']}")
    
    except Exception as e:
        logger.error(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 