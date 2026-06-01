import os
import pickle

# Sane Defaults


os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ['NCCL_ALGO'] = 'Tree'  # for A800
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import numpy as np
import sys

sys.path.append(sys.path[0] + '/..')
import torch.nn.functional as F

import torch

from PIL import Image

try:
    import apex

    is_apex_available = True
except ImportError:
    is_apex_available = False

from torchvision import transforms
from transformers import AutoProcessor
import itertools
from collections import defaultdict


def image_transform(image_size=224):
    transform = transforms.Compose([
        # transforms.Lambda(lambda pil_image: random_crop_arr(pil_image, image_size)),
        # transforms.RandomHorizontalFlip(),
        transforms.Resize((image_size, image_size), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    return transform


class NormalizeInverse(transforms.Normalize):
    """
    Undoes the normalization and returns the reconstructed images in the input domain.
    """

    def __init__(self, mean, std):
        mean = torch.as_tensor(mean)
        std = torch.as_tensor(std)
        std_inv = 1 / (std + 1e-7)
        mean_inv = -mean * std_inv
        super().__init__(mean=mean_inv, std=std_inv)

    def __call__(self, tensor):
        return super().__call__(tensor.clone())


def decode_tokens(action_token_lists, img_token_lists, img_vq_model, action_vqvae_model, img_token_start_idx,
                  act_token_start_idx):
    # action_token_list = [[token - act_token_start_idx for token in action_token_list] for action_token_list in
    #                      action_token_lists]
    img_token_lists = [[token - img_token_start_idx for token in img_token_list] for img_token_list in img_token_lists]
    act_token_lists = [[token - act_token_start_idx for token in act_token_list] for act_token_list in
                       action_token_lists]

    re_normalize = NormalizeInverse(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    pil_transform = transforms.ToPILImage()
    imgs = []
    if not os.path.exists("predicted_img"):
        os.mkdir("predicted_img")
    for idx, img_token_list in enumerate(img_token_lists):
        _, img = img_vq_model.decode_code(img_token_list, (1, 40, 16, 16))
        img = img.float()  # numpy doesn't support bf16
        img = pil_transform(re_normalize(img[0]))
        imgs.append(img)
        # img.save(f"predicted_img/{idx}_step.png")
    act_token_lists = torch.tensor(act_token_lists).to(img_vq_model.device).view(1, 4, 16)
    left_actions = action_vqvae_model.idx_to_action(act_token_lists[:, :, :8])
    right_actions = action_vqvae_model.idx_to_action(act_token_lists[:, :, 8:])
    final_actions = torch.cat((left_actions, right_actions), dim=-1)
    return imgs, final_actions


def get_action_tokens_only_vae_moe(tokens, tokenizer, img_vq_model, action_vqvae_model, img_token_start_idx,
                                   act_token_start_idx, head_num=8, codebook_size=4096, expert_num=4):
    tokenizer.left_arm_soa_token_id = tokenizer.convert_tokens_to_ids('<left_arm_soa>')
    tokenizer.left_arm_eoa_token_id = tokenizer.convert_tokens_to_ids('<left_arm_eoa>')
    # tokenizer.right_arm_soa_token_id = tokenizer.convert_tokens_to_ids('<right_arm_soa>')
    # tokenizer.right_arm_eoa_token_id = tokenizer.convert_tokens_to_ids('<right_arm_eoa>')

    # <left_arm_soa>act<left_arm_eoa>|<left_arm_soa>act<left_arm_eoa>|<left_arm_soa>act<left_arm_eoa>|<left_arm_soa>act<left_arm_eoa>|<right_arm_soa>act<right_arm_eoa>...
    special_positions = defaultdict(list)
    for idx, token in enumerate(tokens):
        token = token.item()
        if token in [tokenizer.left_arm_soa_token_id, tokenizer.left_arm_eoa_token_id,
                     # tokenizer.right_arm_soa_token_id, tokenizer.right_arm_eoa_token_id
                     ]:
            special_positions[token].append(idx)

    for i in range(2):
        assert special_positions[tokenizer.left_arm_eoa_token_id][i] - \
               special_positions[tokenizer.left_arm_soa_token_id][i] == head_num + 1
        # assert special_positions[tokenizer.right_arm_eoa_token_id][i]-special_positions[tokenizer.right_arm_soa_token_id][i] == head_num+1

    left_action_tokens = [tokens[special_positions[tokenizer.left_arm_soa_token_id][i] + 1:
                                 special_positions[tokenizer.left_arm_eoa_token_id][i]] for i in range(2)]
    # right_action_tokens = [tokens[special_positions[tokenizer.right_arm_soa_token_id][i]+1:special_positions[tokenizer.right_arm_eoa_token_id][i]]  for i in range(2)]

    left_action_tokens = torch.tensor(left_action_tokens).to("cuda").unsqueeze(0) - act_token_start_idx
    # right_action_tokens = torch.tensor(right_action_tokens).to("cuda").unsqueeze(0) - act_token_start_idx

    cur_expert_idx = left_action_tokens[0, 0, 0] // (codebook_size // expert_num)
    left_actions = action_vqvae_model.idx_to_action(left_action_tokens, cur_expert_idx)
    # cur_expert_idx = right_action_tokens[0,0,0]//(codebook_size//4)

    # right_actions = action_vqvae_model.idx_to_action(right_action_tokens, cur_expert_idx)
    # final_actions = torch.cat((left_actions, right_actions), dim=-1)
    final_actions = left_actions
    return True, None, final_actions.squeeze()
