# MoEActok
### A MoE-based Action Tokenizer for Vision-Language-Action Models


## 📝 TODO List
- [x] Release the inference code for Simpler-Env.
- [ ] Release the training code and data for the VLA model.
- [ ] Release the training code and data for the action tokenizer.

## 🤗 Hugging Face Models
The MoEActok checkpoints (including the VLA model and the tokenizer) trained on the BridgeV2 dataset are publicly available on Hugging Face:
* [cpxu/MoEActok_bridge_weights](https://huggingface.co/cpxu/MoEActok_bridge_weights)

---

## 🚀 Getting Started

### 1. Environment Setup
First, create a Conda environment and install the required dependencies:

```bash  
# Create and activate the conda environment  
conda create -n moeactok python=3.10 -y  
conda activate moeactok  

# Install PyTorch  
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124  

# Install Flash Attention  
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl  

# Install other requirements  
pip install -r requirements.txt  
```

### 2. Evaluation on Simpler-Env

**Step 1: Install ManiSkill2 real-to-sim environments, Simpler-Env and their dependencies:**
```bash
cd {this_repo}/SimplerEnv/ManiSkill2_real2sim
pip install -e .

cd {this_repo}/SimplerEnv
pip install -e .
```


**Step 2: Download Model Weights**  
Before running the evaluation, please download the following models to your local machine:
* [MoEActok_bridge_weights](https://huggingface.co/cpxu/MoEActok_bridge_weights)
* [siglip-so400m-patch14-224](https://huggingface.co/google/siglip-so400m-patch14-224)

**Step 3: Run the Evaluation Script**  
Execute the following command to start the evaluation:

```bash  
cd {this_repo}/SimplerEnv
python run_evaluation.py \
    --gpus 0 \
    --img_encoder_path "/path/to/siglip-so400m-patch14-224" \
    --ckpt_path "/path/to/MoEActok_bridge_weights"  
```

