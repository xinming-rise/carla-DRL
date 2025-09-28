# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Deep Reinforcement Learning project for autonomous driving using CARLA simulator (version 0.9.8). The system combines a Variational Autoencoder (VAE) for state compression with Proximal Policy Optimization (PPO) for decision making. The agent learns to drive on predetermined routes in Town02 and Town07.

## Essential Commands

### CARLA Server Setup
```bash
# Start CARLA server (use -opengl for lower GPU usage)
cd Carla && ./CarlaUE4.sh -opengl

# Alternative with specific quality settings
cd Carla && ./CarlaUE4.sh -quality-level=Low -opengl -no-sound
```

### Environment Setup
```bash
# Create and activate virtual environment (Python 3.7 required)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
cd poetry && poetry update
```

### Training Commands
```bash
# Train new PPO agent (default: Town07)
python continuous_driver.py --exp-name ppo

# Train on specific town
python continuous_driver.py --exp-name ppo --town Town02

# Resume training from checkpoint (set MODEL_LOAD=True in parameters.py)
python continuous_driver.py --exp-name ppo --load-checkpoint True
```

### Testing Commands  
```bash
# Test trained agent (default: Town07)
python continuous_driver.py --exp-name ppo --train False

# Test on specific town
python continuous_driver.py --exp-name ppo --train False --town Town02
```

### VAE Operations
```bash
# Train VAE on collected data
cd autoencoder && python vae.py

# Test VAE reconstruction
cd autoencoder && python reconstructor.py
```

### Monitoring
```bash
# View training metrics in TensorBoard
tensorboard --logdir runs/

# Training logs structure:
# runs/PPO_<action_std>_<timesteps>/{Town}/
```

## Architecture Overview

### Core Components
1. **CARLA Environment** (`simulation/`): Handles connection, sensors, and environment dynamics
2. **VAE** (`autoencoder/`): Compresses 160x80 RGB images to 95-dimensional latent space
3. **PPO Agent** (`networks/on_policy/ppo/`): Actor-Critic network for continuous control
4. **State Encoder** (`encoder_init.py`): Integrates trained VAE into RL pipeline

### Key Configuration Files
- `parameters.py`: All hyperparameters and training settings
- `simulation/settings.py`: CARLA environment parameters
- MODEL_LOAD flag controls checkpoint loading behavior

### Data Flow
1. CARLA provides RGB camera observations (160x80x3)
2. VAE encoder compresses to latent vector (95-dim)
3. PPO processes latent + navigation features
4. Actions (throttle, steering, brake) sent to CARLA vehicle

### Training Pipeline
- Episode length: 7500 steps
- Total timesteps: 2M  
- Checkpoints saved every 10 episodes to `checkpoints/PPO/{town}/`
- Final models saved to `preTrained_models/ppo/{town}/`
- TensorBoard metrics logged to `runs/`

## Town-Specific Configuration

The system supports two main environments:
- **Town02**: Spawn point 1, total distance 780m
- **Town07**: Spawn point 38, total distance 750m  

Town selection affects spawn point, route planning, and model saving locations.

## Model Files Structure

```
preTrained_models/ppo/{town}/
├── ppo_actor_{town}.pth     # Policy network weights
└── ppo_critic_{town}.pth    # Value network weights

autoencoder/
├── carla_variational_autoencoder.pth  # VAE encoder weights
└── carla_decoder.pth                  # VAE decoder weights

checkpoints/PPO/{town}/
└── checkpoint_ppo_*.pickle             # Training state snapshots
```

## Common Issues and Solutions

### CUDA Problems
If `torch.cuda.is_available()` returns False despite having GPU:
```bash
unset CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0
```

### CARLA Connection Issues
- Ensure CARLA server is running before starting training/testing
- Check `simulation/settings.py` for HOST/PORT configuration
- Default: localhost:2000

### Model Loading Issues
- VAE must be trained before PPO training
- For CPU-only testing, models may need `map_location=torch.device('cpu')`
- Check `MODEL_LOAD` flag in `parameters.py` for checkpoint behavior

## Development Notes

### VAE Training Data
- Requires ~12,000 semantically segmented images
- Images collected by driving in CARLA (manual/automatic)
- Stored in `autoencoder/data/` directory

### Reward Function
Located in `simulation/environment.py`, based on:
- Distance progress along route
- Lane deviation penalties  
- Collision penalties
- Speed maintenance

### Network Architecture
- **Actor**: 2 hidden layers (256, 256) → continuous actions (3-dim)
- **Critic**: 2 hidden layers (256, 256) → state value (1-dim)  
- **VAE Encoder**: CNN → FC → latent space (95-dim)

The system is designed for end-to-end autonomous driving research with CARLA simulator integration.