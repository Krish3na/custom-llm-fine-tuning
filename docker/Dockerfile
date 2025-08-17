# Custom LLM Fine-Tuning Pipeline Docker Image
# Optimized for GPU training with PyTorch, Transformers, and PEFT

FROM nvidia/cuda:11.8-devel-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV CUDA_VISIBLE_DEVICES=0
ENV TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.9 \
    python3.9-dev \
    python3-pip \
    git \
    wget \
    curl \
    vim \
    htop \
    nvtop \
    build-essential \
    cmake \
    pkg-config \
    libssl-dev \
    libffi-dev \
    libjpeg-dev \
    libpng-dev \
    libfreetype6-dev \
    libxft-dev \
    libblas-dev \
    liblapack-dev \
    libatlas-base-dev \
    gfortran \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links for python
RUN ln -s /usr/bin/python3.9 /usr/bin/python
RUN ln -s /usr/bin/python3.9 /usr/bin/python3

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
RUN pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# Install CUDA toolkit and cuDNN
RUN pip install nvidia-cuda-runtime-cu118 nvidia-cudnn-cu118

# Install core ML dependencies
RUN pip install \
    transformers==4.30.2 \
    datasets==2.12.0 \
    accelerate==0.20.3 \
    peft==0.4.0 \
    bitsandbytes==0.41.1 \
    tokenizers==0.13.3 \
    sentencepiece==0.1.99

# Install data processing dependencies
RUN pip install \
    pandas==2.0.3 \
    numpy==1.24.3 \
    scikit-learn==1.3.0 \
    tqdm==4.65.0 \
    huggingface-hub==0.16.4 \
    pyarrow==12.0.1 \
    fastparquet==2023.7.0

# Install hyperparameter optimization
RUN pip install \
    optuna==3.2.0 \
    optuna-dashboard==0.12.0

# Install monitoring and logging
RUN pip install \
    tensorboard==2.13.0 \
    wandb==0.15.8 \
    mlflow==2.4.1 \
    tensorboardX==2.6

# Install configuration and utilities
RUN pip install \
    pyyaml==6.0.1 \
    hydra-core==1.3.2 \
    omegaconf==2.3.0 \
    click==8.1.7 \
    python-dotenv==1.0.0

# Install data storage and processing
RUN pip install \
    s3fs==2023.6.0 \
    boto3==1.28.44 \
    azure-storage-blob==12.17.0 \
    google-cloud-storage==2.8.0

# Install parallel processing
RUN pip install \
    joblib==1.3.2 \
    ray==2.6.3

# Install performance and memory monitoring
RUN pip install \
    psutil==5.9.5 \
    memory-profiler==0.61.0 \
    gputil==1.4.0

# Install additional utilities
RUN pip install \
    requests==2.31.0 \
    aiohttp==3.8.5 \
    matplotlib==3.7.2 \
    seaborn==0.12.2 \
    jupyter==1.0.0 \
    ipykernel==6.24.0

# Install development tools
RUN pip install \
    black==23.7.0 \
    isort==5.12.0 \
    flake8==6.0.0 \
    mypy==1.5.1 \
    pytest==7.4.0 \
    pytest-cov==4.1.0

# Create application directory
WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Copy source code
COPY src/ ./src/
COPY config/ ./config/

# Copy scripts
COPY scripts/ ./scripts/

# Create necessary directories
RUN mkdir -p \
    data \
    logs \
    checkpoints \
    models \
    results \
    cache

# Set environment variables for the application
ENV PYTHONPATH=/app
ENV TRANSFORMERS_CACHE=/app/cache/transformers
ENV HF_HOME=/app/cache/huggingface
ENV TORCH_HOME=/app/cache/torch

# Create non-root user for security
RUN useradd -m -u 1000 llmuser && \
    chown -R llmuser:llmuser /app

USER llmuser

# Expose ports for TensorBoard and Optuna Dashboard
EXPOSE 6006 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; print('GPU available:', torch.cuda.is_available())" || exit 1

# Default command
CMD ["python", "src/training/train.py", "--config", "config/training_config.yaml"]
