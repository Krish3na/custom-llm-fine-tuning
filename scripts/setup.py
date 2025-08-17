#!/usr/bin/env python3
"""
Setup script for Custom LLM Fine-Tuning Pipeline.
Installs dependencies and prepares the environment.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print(f"❌ Python 3.9+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def install_dependencies():
    """Install Python dependencies."""
    print("📦 Installing Python dependencies...")
    
    # Upgrade pip
    if not run_command("python -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True


def setup_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    
    directories = [
        "data",
        "logs",
        "checkpoints",
        "models",
        "results",
        "cache",
        "outputs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True


def check_gpu():
    """Check GPU availability."""
    print("🖥️ Checking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU available: {gpu_name} (Count: {gpu_count})")
            return True
        else:
            print("⚠️ No GPU detected. Training will be slower on CPU.")
            return True
    except ImportError:
        print("⚠️ PyTorch not installed. GPU check skipped.")
        return True


def setup_docker():
    """Setup Docker environment."""
    print("🐳 Setting up Docker...")
    
    # Check if Docker is installed
    if not run_command("docker --version", "Checking Docker installation"):
        print("❌ Docker not found. Please install Docker first.")
        return False
    
    # Build Docker image
    if not run_command("docker build -t llm-finetune:latest .", "Building Docker image"):
        return False
    
    return True


def setup_kubernetes():
    """Setup Kubernetes manifests."""
    print("☸️ Setting up Kubernetes...")
    
    # Check if kubectl is available
    if not run_command("kubectl version --client", "Checking kubectl"):
        print("⚠️ kubectl not found. Kubernetes setup skipped.")
        return True
    
    # Apply namespace
    if not run_command("kubectl apply -f k8s/namespace.yaml", "Creating namespace"):
        return False
    
    # Apply persistent volume
    if not run_command("kubectl apply -f k8s/persistent-volume.yaml", "Creating persistent volume"):
        return False
    
    return True


def setup_argo():
    """Setup Argo Workflows."""
    print("⚡ Setting up Argo Workflows...")
    
    # Check if argo is available
    if not run_command("argo version", "Checking Argo CLI"):
        print("⚠️ Argo CLI not found. Argo setup skipped.")
        return True
    
    # Install Argo Workflows (if not already installed)
    if not run_command("kubectl get namespace argo", "Checking Argo namespace"):
        print("Installing Argo Workflows...")
        if not run_command("kubectl create namespace argo", "Creating Argo namespace"):
            return False
        if not run_command("kubectl apply -n argo -f https://github.com/argoproj/argo-workflows/releases/download/v3.4.8/install.yaml", "Installing Argo Workflows"):
            return False
    
    return True


def create_sample_data():
    """Create sample data for testing."""
    print("📊 Creating sample data...")
    
    sample_data = [
        {"text": "Machine learning is a subset of artificial intelligence that focuses on algorithms and statistical models."},
        {"text": "Deep learning uses neural networks with multiple layers to model and understand complex patterns."},
        {"text": "Natural language processing enables computers to understand, interpret, and generate human language."},
        {"text": "Computer vision allows machines to interpret and understand visual information from the world."},
        {"text": "Reinforcement learning is a type of machine learning where agents learn by interacting with an environment."}
    ]
    
    import json
    with open("data/sample_dataset.jsonl", "w") as f:
        for item in sample_data:
            f.write(json.dumps(item) + "\n")
    
    print("✅ Sample data created: data/sample_dataset.jsonl")
    return True


def run_tests():
    """Run basic tests."""
    print("🧪 Running tests...")
    
    # Test imports
    test_imports = [
        "import torch",
        "import transformers",
        "import datasets",
        "import optuna",
        "import tensorboard"
    ]
    
    for import_stmt in test_imports:
        try:
            exec(import_stmt)
            print(f"✅ {import_stmt}")
        except ImportError as e:
            print(f"❌ {import_stmt} failed: {e}")
            return False
    
    return True


def main():
    """Main setup function."""
    print("🚀 Setting up Custom LLM Fine-Tuning Pipeline")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Setup directories
    if not setup_directories():
        print("❌ Failed to setup directories")
        sys.exit(1)
    
    # Check GPU
    if not check_gpu():
        print("❌ GPU check failed")
        sys.exit(1)
    
    # Setup Docker
    if not setup_docker():
        print("❌ Docker setup failed")
        sys.exit(1)
    
    # Setup Kubernetes
    if not setup_kubernetes():
        print("❌ Kubernetes setup failed")
        sys.exit(1)
    
    # Setup Argo
    if not setup_argo():
        print("❌ Argo setup failed")
        sys.exit(1)
    
    # Create sample data
    if not create_sample_data():
        print("❌ Sample data creation failed")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("❌ Tests failed")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Place your 50GB dataset in the 'data' directory")
    print("2. Run the pipeline: python scripts/run_pipeline.py --data_path data/your_dataset.jsonl")
    print("3. Monitor training: tensorboard --logdir logs/tensorboard")
    print("4. View Argo workflows: argo list")
    print("\nFor more information, see the README.md file.")


if __name__ == "__main__":
    main()
