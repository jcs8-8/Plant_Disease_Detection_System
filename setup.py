#!/usr/bin/env python3
"""
Setup and Environment Verification Script for Plant Disease Detection System.

This script creates a virtual environment if needed, installs dependencies from requirements.txt,
and performs a comprehensive check for TensorFlow installation, GPU acceleration, and core libraries.
"""

import sys
import os
import subprocess
import argparse
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows to handle unicode status symbols cleanly
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

# Check if colors are supported
COLOR_SUPPORT = os.name != "nt" or "ANSICON" in os.environ or "WT_SESSION" in os.environ

GREEN = "\033[92m" if COLOR_SUPPORT else ""
RED = "\033[91m" if COLOR_SUPPORT else ""
YELLOW = "\033[93m" if COLOR_SUPPORT else ""
CYAN = "\033[96m" if COLOR_SUPPORT else ""
RESET = "\033[0m" if COLOR_SUPPORT else ""
BOLD = "\033[1m" if COLOR_SUPPORT else ""


def print_status(message: str, status: str = "INFO"):
    """Print formatted message with colored status tags."""
    if status == "SUCCESS":
        tag = f"[{GREEN}{BOLD}SUCCESS{RESET}]"
    elif status == "FAIL":
        tag = f"[{RED}{BOLD}FAILURE{RESET}]"
    elif status == "WARNING":
        tag = f"[{YELLOW}{BOLD}WARNING{RESET}]"
    else:
        tag = f"[{CYAN}{BOLD}INFO{RESET}]"
    print(f"{tag} {message}")


def check_python_version(min_major=3, min_minor=8):
    """Verify that Python version meets minimum requirements."""
    current = sys.version_info
    print_status(f"Checking Python version: {current.major}.{current.minor}.{current.micro}")
    if current.major < min_major or (current.major == min_major and current.minor < min_minor):
        print_status(
            f"Python {min_major}.{min_minor}+ is required. Found Python {current.major}.{current.minor}.",
            "FAIL"
        )
        return False
    print_status("Python version check passed.", "SUCCESS")
    return True


def in_virtualenv() -> bool:
    """Check whether execution is inside a Python virtual environment."""
    return sys.prefix != sys.base_prefix or hasattr(sys, 'real_prefix')


def create_virtualenv(env_name: str = ".venv") -> bool:
    """Create a virtual environment if one does not exist."""
    env_path = Path(env_name)
    if env_path.exists():
        print_status(f"Virtual environment '{env_name}' already exists.")
        return True

    print_status(f"Creating virtual environment at '{env_name}'...")
    try:
        subprocess.check_call([sys.executable, "-m", "venv", env_name])
        print_status(f"Virtual environment '{env_name}' created successfully.", "SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print_status(f"Failed to create virtual environment: {e}", "FAIL")
        return False


def install_requirements(req_file: str = "requirements.txt") -> bool:
    """Install dependencies from requirements.txt."""
    req_path = Path(req_file)
    if not req_path.exists():
        print_status(f"Requirements file '{req_file}' not found.", "FAIL")
        return False

    print_status(f"Installing dependencies from '{req_file}'...")
    try:
        # Upgrade pip first
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        # Install requirements
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req_path)])
        print_status("Dependencies installed successfully.", "SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print_status(f"Error during pip installation: {e}", "FAIL")
        return False


def verify_environment() -> bool:
    """Check installation and functionality of required deep learning & ML libraries."""
    print("\n" + "=" * 60)
    print(f"{BOLD}RUNNING ENVIRONMENT & TENSORFLOW VERIFICATION{RESET}")
    print("=" * 60)

    all_passed = True

    # 1. TensorFlow & GPU Check
    try:
        import tensorflow as tf
        tf_version = tf.__version__
        print_status(f"TensorFlow Version: {tf_version}", "SUCCESS")

        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print_status(f"GPU Acceleration Available! Found {len(gpus)} GPU(s):", "SUCCESS")
            for gpu in gpus:
                print(f"    - {gpu.name}")
        else:
            print_status(
                "No GPU detected by TensorFlow. Running on CPU mode. "
                "(Training will function normally, GPU recommended for large batch jobs).",
                "WARNING"
            )
    except ImportError as e:
        print_status(f"TensorFlow import failed: {e}", "FAIL")
        all_passed = False

    # 2. Package Import Checks
    packages = [
        ("OpenCV", "cv2"),
        ("NumPy", "numpy"),
        ("Pandas", "pandas"),
        ("Matplotlib", "matplotlib"),
        ("Scikit-Learn", "sklearn"),
        ("Streamlit", "streamlit"),
        ("Pillow", "PIL"),
    ]

    for name, module_name in packages:
        try:
            mod = __import__(module_name)
            version = getattr(mod, '__version__', 'Installed')
            print_status(f"{name} ({module_name}): {version}", "SUCCESS")
        except ImportError as e:
            print_status(f"{name} ({module_name}) import failed: {e}", "FAIL")
            all_passed = False

    print("=" * 60)
    if all_passed:
        print(f"{GREEN}{BOLD}[SUCCESS] ALL ENVIRONMENT CHECKS PASSED! Ready for plant disease model training.{RESET}")
    else:
        print(f"{RED}{BOLD}[FAILURE] SOME ENVIRONMENT CHECKS FAILED. Please review the errors above.{RESET}")
    print("=" * 60 + "\n")

    return all_passed


def main():
    parser = argparse.ArgumentParser(description="Plant Disease Detection System Setup & Check")
    parser.add_argument("--skip-install", action="store_true", help="Skip package installation and run verification only")
    parser.add_argument("--create-venv", action="store_true", help="Create virtual environment if not present")
    args = parser.parse_args()

    print(f"\n{BOLD}{CYAN}Plant Disease Detection System Setup Tool{RESET}\n")

    if not check_python_version():
        sys.exit(1)

    if args.create_venv and not in_virtualenv():
        if not create_virtualenv(".venv"):
            sys.exit(1)
        print_status(
            "Virtual environment created. Please activate it and re-run setup:\n"
            "  Windows: .venv\\Scripts\\activate\n"
            "  Linux/macOS: source .venv/bin/activate"
        )
        sys.exit(0)

    if not args.skip_install:
        if not install_requirements():
            print_status("Failed to install requirements.", "FAIL")
            sys.exit(1)

    success = verify_environment()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
