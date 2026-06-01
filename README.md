# MoEActok

[//]: # (<h3>MoEActok: A MoE-based Action Tokenizer for Vision-Language-Action Models</h3>)


## TODO
- [X] Release the inference code of Simpler-Env.
- [ ] Release the training code and data for training the VLA.
- [ ] Release the training code and data for training action tokenizer.


## Hugging Face models
The MoEActok checkpoints of VLA and tokenizer trained on BridgeV2 dataset can be found on Hugging Face:
* [cpxu/MoEActok_bridge_weights](https://huggingface.co/cpxu/MoEActok_bridge_weights)



## Getting Started
First, set up the environment:
```
conda create -n moeactok python==3.10
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install -r requirements.txt
```
Evaluation on Simpler-Env:
Download the MoEActok_bridge_weights(https://huggingface.co/cpxu/MoEActok_bridge_weights) and siglip-so400m-patch14-224(https://huggingface.co/google/siglip-so400m-patch14-224).
Then:
```
python run_evaluation.py --gpus 0,1 --img_encoder_path 'siglip-so400m-patch14-224 path' --ckpt_path 'MoEActok_bridge_weights path'
```