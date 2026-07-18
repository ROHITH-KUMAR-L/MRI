"""
Logging configuration for consistent logging across all modules.
Provides colored console output and optional file logging.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


# Custom formatter with colors for different log levels
class ColoredFormatter(logging.Formatter):
    """Colored formatter for console output."""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record):
        # Add color to the level name
        if record.levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[record.levelname]}{record.levelname}{self.RESET}"
            )
        return super().format(record)


# Module-level logger registry
_loggers = {}


def setup_logger(
    name: str = 'alzheimer',
    level: str = 'INFO',
    log_file: Optional[str] = None,
    log_dir: Optional[Path] = None,
    console: bool = True
) -> logging.Logger:
    """
    Setup a logger with console and optional file handlers.
    
    Args:
        name: Logger name (default: 'alzheimer')
        level: Log level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        log_file: Optional log file name
        log_dir: Directory for log files (default: outputs/logs)
        console: Whether to output to console
        
    Returns:
        Configured logger instance
    """
    # Return existing logger if already configured
    if name in _loggers:
        return _loggers[name]
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear any existing handlers
    logger.handlers = []
    
    # Console handler with colors
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper()))
        console_format = ColoredFormatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
    
    # File handler (no colors)
    if log_file:
        if log_dir is None:
            from ..config import LOGS_DIR
            log_dir = LOGS_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = log_dir / log_file
        file_handler = logging.FileHandler(file_path, mode='a')
        file_handler.setLevel(logging.DEBUG)  # File gets all messages
        file_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    # Store in registry
    _loggers[name] = logger
    
    return logger


def get_logger(name: str = 'alzheimer') -> logging.Logger:
    """
    Get an existing logger or create a default one.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    if name in _loggers:
        return _loggers[name]
    return setup_logger(name)


class ProgressLogger:
    """
    Context manager for logging progress of long operations.
    
    Example:
        with ProgressLogger("Processing EEG data", total=100) as plog:
            for i in range(100):
                # Process
                plog.update(1, f"Processed {i+1}/{100}")
    """
    
    def __init__(
        self,
        description: str,
        total: int = 0,
        logger: Optional[logging.Logger] = None,
        log_interval: int = 10
    ):
        self.description = description
        self.total = total
        self.logger = logger or get_logger()
        self.log_interval = log_interval
        self.count = 0
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"Starting: {self.description}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (datetime.now() - self.start_time).total_seconds()
        if exc_type is None:
            self.logger.info(
                f"Completed: {self.description} - "
                f"{self.count}/{self.total} items in {elapsed:.2f}s"
            )
        else:
            self.logger.error(
                f"Failed: {self.description} after {elapsed:.2f}s - {exc_val}"
            )
        return False
    
    def update(self, n: int = 1, message: str = ""):
        """Update progress counter."""
        self.count += n
        if self.count % self.log_interval == 0 or self.count == self.total:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            rate = self.count / elapsed if elapsed > 0 else 0
            if self.total > 0:
                progress = f"{self.count}/{self.total} ({100*self.count/self.total:.1f}%)"
            else:
                progress = f"{self.count} items"
            msg = f"{self.description}: {progress} - {rate:.1f} items/s"
            if message:
                msg += f" - {message}"
            self.logger.info(msg)


class MetricTracker:
    """
    Track and log metrics during training.
    
    Example:
        tracker = MetricTracker(['loss', 'accuracy'])
        tracker.update({'loss': 0.5, 'accuracy': 0.85})
        print(tracker.get_average('loss'))
    """
    
    def __init__(self, metric_names: list, logger: Optional[logging.Logger] = None):
        self.metric_names = metric_names
        self.logger = logger or get_logger()
        self.metrics = {name: [] for name in metric_names}
    
    def update(self, values: dict):
        """Add new metric values."""
        for name, value in values.items():
            if name in self.metrics:
                self.metrics[name].append(value)
    
    def get_average(self, name: str) -> float:
        """Get average of a metric."""
        values = self.metrics.get(name, [])
        return sum(values) / len(values) if values else 0.0
    
    def get_last(self, name: str) -> float:
        """Get last value of a metric."""
        values = self.metrics.get(name, [])
        return values[-1] if values else 0.0
    
    def reset(self):
        """Reset all tracked metrics."""
        for name in self.metrics:
            self.metrics[name] = []
    
    def log_averages(self, prefix: str = ""):
        """Log average of all metrics."""
        msg = f"{prefix} " if prefix else ""
        msg += " | ".join([
            f"{name}: {self.get_average(name):.4f}"
            for name in self.metric_names
        ])
        self.logger.info(msg)


if __name__ == '__main__':
    # Test logging
    print("Testing logging configuration...")
    
    # Setup logger
    logger = setup_logger('test', level='DEBUG', log_file='test.log')
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    # Test progress logger
    print("\nTesting ProgressLogger:")
    with ProgressLogger("Test operation", total=50, log_interval=10) as plog:
        for i in range(50):
            import time
            time.sleep(0.01)
            plog.update(1)
    
    # Test metric tracker
    print("\nTesting MetricTracker:")
    tracker = MetricTracker(['loss', 'accuracy', 'f1'])
    for i in range(5):
        tracker.update({
            'loss': 1.0 / (i + 1),
            'accuracy': 0.8 + 0.02 * i,
            'f1': 0.75 + 0.03 * i
        })
    
    tracker.log_averages("Epoch 1:")
    
    print("\nLogging tests completed!")
