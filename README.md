# Hindsight Deploy

This script provides a one-click deployment for the Hindsight Memory system, including `llama.cpp` server and the Hindsight Memory API.

## Features
- 🚀 Automatic installation of system dependencies.
- 🛠️ Compiles `llama.cpp` with native optimizations.
- 📦 Downloads Llama-3-8B-Instruct-Q8_0 and embedding models.
- ⚙️ Sets up `systemd` services for automatic startup and recovery.
- 🌐 Compatible with multiple memory retrieval endpoints.

## Quick Start
Run the following command on a clean Ubuntu/Debian system:
```bash
wget -O deploy.sh https://raw.githubusercontent.com/your-username/hindsight-deploy/main/deploy.sh
chmod +x deploy.sh
sudo ./deploy.sh
```

## Service Details
- **LLM Server**: `http://<IP>:8080`
- **Memory Server**: `http://<IP>:8000`
