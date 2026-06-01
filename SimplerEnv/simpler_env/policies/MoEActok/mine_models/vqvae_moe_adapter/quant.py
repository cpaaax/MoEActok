import torch
from typing import List, Tuple
from torch.nn import functional as F
from torch import distributed as tdist, nn as nn

# from utils import dist
from transformers.integrations import use_kernel_forward_from_hub
from transformers.activations import ACT2FN


@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def get_entropy_loss(latent_embed, codebook_embed, inv_entropy_tau):
    E_dist = latent_embed.square().sum(dim=1, keepdim=True) + codebook_embed.square().sum(dim=1, keepdim=False)
    E_dist.addmm_(latent_embed, codebook_embed.T, alpha=-2, beta=1)  # E_dist: (N, vocab_size)
    logits = -E_dist.float().mul_(inv_entropy_tau)
    # calc per_sample_entropy
    prob, log_prob = logits.softmax(dim=-1), logits.log_softmax(dim=-1)  # both are (N, vocab_size)
    per_sample_entropy = torch.mean((-prob * log_prob).sum(dim=-1))
    # calc codebook_entropy
    avg_prob = prob.mean(dim=0)  # (vocab_size,)
    log_avg_prob = torch.log(avg_prob + 1e-7)
    codebook_entropy = (-avg_prob * log_avg_prob).sum()
    # calc entropy_loss
    entropy_loss = per_sample_entropy - codebook_entropy
    return entropy_loss


class NormalizedEmbedding(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        # self.norm_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, idx):
        return F.embedding(
            idx, F.normalize(self.weight, dim=1), self.padding_idx, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse
        )

    def get_norm_weight(self):
        return F.normalize(self.weight, dim=1)


class ResConv(nn.Conv2d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3 if quant_resi < 0 else 1
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ks, stride=1, padding=ks // 2)
        self.resi_ratio = abs(quant_resi)

    def forward(self, h_BChw):
        return h_BChw.mul(1 - self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)


class AdapterMLP(nn.Module):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.out_size = out_size
        self.gate_proj = nn.Linear(self.hidden_size, self.out_size)
        self.up_proj = nn.Linear(self.hidden_size, self.out_size)
        self.down_proj = nn.Linear(self.out_size, self.out_size)
        self.act_1 = nn.ReLU()
        self.act_2 = nn.GELU()

        self.proj = nn.Linear(self.out_size, self.out_size)
        self.act_3 = nn.ReLU()
        self.act_fn = ACT2FN["silu"]

    def forward(self, x):
        down_proj = self.down_proj(self.act_3(self.gate_proj(x)) * self.up_proj(x)) + self.act_3(self.proj(x))

        return down_proj


class VectorQuantizer(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            vocab_width: int,
            beta: float = 0.25,
            use_entropy_loss=False,
            entropy_temp=0.01,
    ):
        super().__init__()
        self.beta = beta
        self.vocab_size = vocab_size
        self.vocab_width = vocab_width
        self.vocab_usage_record_times: int = 0
        self.register_buffer('vocab_usage', torch.zeros(self.vocab_size))
        self.codebook = NormalizedEmbedding(self.vocab_size, self.vocab_width)

        self.use_entropy_loss = use_entropy_loss
        self.inv_entropy_tau = 1 / entropy_temp

    def init_vocab(self, eini: float):
        if eini > 0:
            nn.init.trunc_normal_(self.codebook.weight.data, std=eini)
        elif eini < 0:
            base = self.vocab_width ** -0.5
            base /= 36
            self.codebook.weight.data.uniform_(-abs(eini) * base, abs(eini) * base)

    def extra_repr(self) -> str:
        return f'beta={self.beta:g}'

    def forward(self, features):
        B, L, C = features.shape
        features = features.reshape(-1, C)
        features = F.normalize(features, dim=-1).float()
        codebook_embed = self.codebook.get_norm_weight()
        indices = torch.argmax(features.detach() @ codebook_embed.T, dim=1)
        entropy_loss = get_entropy_loss(features, codebook_embed, self.inv_entropy_tau) if self.use_entropy_loss else 0
        features_hat = self.codebook(indices)

        # calc loss
        vq_loss = F.mse_loss(features_hat.detach(), features).mul_(self.beta) + F.mse_loss(features_hat,
                                                                                           features.detach())
        features_hat = (features_hat.detach() - features.detach()).add_(features)

        # update vocab_usage
        prob_per_class_is_chosen = indices.bincount(minlength=self.vocab_size).float()
        # handler = tdist.all_reduce(prob_per_class_is_chosen, async_op=True) if (
        #         self.training and dist.initialized()) else None
        # handler = tdist.all_reduce(prob_per_class_is_chosen, async_op=True) if (
        #         self.training) else None
        # if handler is not None:
        #     handler.wait()
        prob_per_class_is_chosen /= prob_per_class_is_chosen.sum()
        vocab_usage = (prob_per_class_is_chosen > 0.01 / self.vocab_size).float().mean().mul_(100)
        if self.vocab_usage_record_times == 0:
            self.vocab_usage.copy_(prob_per_class_is_chosen)
        elif self.vocab_usage_record_times < 100:
            self.vocab_usage.mul_(0.9).add_(prob_per_class_is_chosen, alpha=0.1)
        else:
            self.vocab_usage.mul_(0.99).add_(prob_per_class_is_chosen, alpha=0.01)
        self.vocab_usage_record_times += 1

        return features_hat.view(B, L, C), indices.view(B, L), vq_loss, entropy_loss, vocab_usage

    def f_to_idx(self, features):
        B, L, C = features.shape
        features = features.reshape(-1, C)
        features = F.normalize(features, dim=-1).float()
        codebook_embed = self.codebook.get_norm_weight().float()
        indices = torch.argmax(features.detach() @ codebook_embed.T, dim=1)
        features_hat = self.codebook(indices)

        return indices.view(B, L), features_hat.view(B, L, C)


class VectorQuantizerM(nn.Module):
    def __init__(
            self,
            vocab_size,
            vocab_width,
            beta=0.25,
            use_entropy_loss=False,
            entropy_temp=0.01,
            num_codebooks=16
    ):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size
        self.codebooks = nn.ModuleList()
        for _ in range(num_codebooks):
            codebook = VectorQuantizer(
                vocab_size=vocab_size // num_codebooks,
                vocab_width=vocab_width // num_codebooks,
                beta=beta,
                use_entropy_loss=use_entropy_loss,
                entropy_temp=entropy_temp,
            )
            self.codebooks.append(codebook)

    def init_vocab(self, eini: float):
        for codebook in self.codebooks:
            codebook.init_vocab(eini)

    def f_to_idx(self, features):
        indices, feature_hats = [], []
        chunk_size = features.shape[-1] // self.num_codebooks
        splited_features = features.split(chunk_size, dim=-1)
        for i, codebook in enumerate(self.codebooks):
            index, feature_hat = codebook.f_to_idx(splited_features[i])
            indices.append(index + i * (self.vocab_size // self.num_codebooks))
            feature_hats.append(feature_hat)
        indices = torch.stack(indices, dim=2)
        feature_hats = torch.stack(feature_hats, dim=2)
        return indices, feature_hats

    def idx_to_f(self, indices):
        assert indices.shape[1] == self.num_codebooks
        latent_features = []
        for i, codebook in enumerate(self.codebooks):
            sub_indices = indices[:, i].flatten(start_dim=1)
            latent_feature = codebook.codebook(sub_indices)
            latent_features.append(latent_feature)
        latent_features = torch.cat(latent_features, dim=-1)
        return latent_features

    def forward(self, features):
        latent_features = []
        global_vq_loss = 0.
        global_entropy_loss = 0.
        global_vocab_usage = 0.
        chunk_size = features.shape[-1] // self.num_codebooks
        splited_features = features.split(chunk_size, dim=-1)
        for i, codebook in enumerate(self.codebooks):
            latent_feature, vq_loss, entropy_loss, vocab_usage = codebook(splited_features[i])
            latent_features.append(latent_feature)
            global_vq_loss += vq_loss
            global_entropy_loss += entropy_loss
            global_vocab_usage += vocab_usage
        latent_features = torch.cat(latent_features, dim=-1)
        global_entropy_loss /= self.num_codebooks
        global_vq_loss /= self.num_codebooks
        global_vocab_usage /= self.num_codebooks
        return latent_features, global_vq_loss, global_entropy_loss, global_vocab_usage


class VectorQuantizerMMoE(nn.Module):
    def __init__(
            self,
            vocab_size,
            vocab_width,
            beta=0.25,
            use_entropy_loss=False,
            entropy_temp=0.01,
            num_codebooks=16,
            num_attention_heads=2,

    ):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.num_attention_heads = num_attention_heads
        self.vocab_size = vocab_size
        self.each_codebook_vocab_size = vocab_size // num_codebooks
        self.codebooks = nn.ModuleList()
        self.each_codebook_vocab_width = vocab_width // num_attention_heads
        for _ in range(num_codebooks):
            codebook = VectorQuantizer(
                vocab_size=self.each_codebook_vocab_size,
                vocab_width=self.each_codebook_vocab_width,
                beta=beta,
                use_entropy_loss=use_entropy_loss,
                entropy_temp=entropy_temp,
            )
            self.codebooks.append(codebook)

        self.expert_num = int(self.num_codebooks / self.num_attention_heads)

        self.adapter_layernorm = nn.ModuleList()
        self.adapter_in_mlp = nn.ModuleList()
        self.adapter_out_mlp = nn.ModuleList()

        for _ in range(self.expert_num):
            adapter_layernorm = LlamaRMSNorm(self.each_codebook_vocab_width)
            adaper_in_mlp = AdapterMLP(self.each_codebook_vocab_width, self.each_codebook_vocab_width)
            adaper_out_mlp = AdapterMLP(self.each_codebook_vocab_width, self.each_codebook_vocab_width)

            self.adapter_layernorm.append(adapter_layernorm)
            self.adapter_in_mlp.append(adaper_in_mlp)
            self.adapter_out_mlp.append(adaper_out_mlp)

    def init_vocab(self, eini: float):
        for codebook in self.codebooks:
            codebook.init_vocab(eini)

    def get_all_embeddings(self):

        # call this function after loading the model weights
        self.all_embeddings = nn.Embedding(self.vocab_size, self.each_codebook_vocab_width).to("cuda",
                                                                                               dtype=torch.bfloat16)
        with torch.no_grad():
            for i in range(self.num_codebooks):
                # Copy the weight from the original embedding layer to the new embedding layer
                self.all_embeddings.weight[i * self.each_codebook_vocab_size:(i + 1) * self.each_codebook_vocab_size] = \
                    self.codebooks[i].codebook.get_norm_weight()

    def idx_to_specifical_codebook_f(self, expert_idx, head_idx, token):
        head_expert_codebook = self.codebooks[expert_idx * self.num_attention_heads + head_idx]

        cur_adapter_out_mlp = self.adapter_out_mlp[expert_idx]
        latent_feature = head_expert_codebook.codebook(token - (expert_idx * self.num_attention_heads + head_idx) * (
                self.vocab_size // self.num_codebooks))  # The vocabulary size of each codebook is self.vocab_size // self.num_codebooks
        latent_feature = latent_feature.unsqueeze(0)
        latent_feature = cur_adapter_out_mlp(latent_feature).squeeze()

        return latent_feature

    def expand_task_ids_to_one_hot(self, task_ids, num_classes=4):
        eye_matrix = torch.eye(num_classes).to(task_ids.device)

        # Map each task_id to the corresponding row in the identity matrix
        expanded_task_ids = eye_matrix[task_ids]

        return expanded_task_ids.unsqueeze(1)

    def forward(self, features, action_labels):

        batch_size, sequence_length, hidden_dim = features.shape
        features = features.contiguous().view(-1, hidden_dim)  # [batch*sequence_length, hidden_dim]

        each_head_feature_dim = features.shape[-1] // self.num_attention_heads

        # each_head_feature_dim * self.num_attention_heads represents the concatenated latent features of all heads for each feature sequence
        latent_features = torch.zeros(
            (batch_size * sequence_length, each_head_feature_dim * self.num_attention_heads), dtype=features.dtype,
            device=features.device
        )

        # similarly, self.num_attention_heads means the discrete tokens of all heads for each feature sequence
        indices_all = torch.zeros(
            (batch_size * sequence_length, self.num_attention_heads), dtype=torch.long, device=features.device
        )

        global_vq_loss = 0.
        global_entropy_loss = 0.
        global_vocab_usage = 0.
        splited_features = features.split(each_head_feature_dim, dim=-1)

        router_logits = self.expand_task_ids_to_one_hot(action_labels,
                                                        num_classes=int(self.num_codebooks / self.num_attention_heads))
        router_logits = router_logits.to(device=features.device)

        # Repeat along dim=1 sequence_length times, so that each sequence corresponds to the same router_logits
        router_logits = router_logits.repeat(1, sequence_length, 1)
        router_logits = router_logits.contiguous().view(batch_size * sequence_length, -1)

        # select codebook based on router_logits
        _, selected_experts = torch.topk(router_logits, 1,
                                         dim=-1)  # selected_experts: [batch, top_k]

        # [batch * sequence_length, top_k, num_experts] -> [num_experts, top_k, batch * sequence_length]
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=int(
            self.num_codebooks / self.num_attention_heads)).permute(2, 1, 0)

        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:

            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)

            latent_feature = []
            indices = []

            cur_adapter_layernorm = self.adapter_layernorm[expert_idx]
            cur_adapter_in_mlp = self.adapter_in_mlp[expert_idx]
            cur_adapter_out_mlp = self.adapter_out_mlp[expert_idx]

            for head_idx in range(self.num_attention_heads):
                head_expert_codebook = self.codebooks[expert_idx * self.num_attention_heads + head_idx]
                head_splited_features = splited_features[head_idx]

                cur_head_splited_features = head_splited_features[top_x].contiguous().view(top_x.shape[0],
                                                                                           1,
                                                                                           head_splited_features.shape[
                                                                                               -1])

                cur_head_splited_features = cur_adapter_layernorm(cur_head_splited_features)
                cur_head_splited_features = cur_adapter_in_mlp(cur_head_splited_features)

                # for cur head
                cur_head_latent_feature, cur_head_indices, vq_loss, entropy_loss, vocab_usage = head_expert_codebook(
                    cur_head_splited_features)

                cur_head_latent_feature = cur_adapter_out_mlp(cur_head_latent_feature)

                global_vq_loss += vq_loss
                global_entropy_loss += entropy_loss
                global_vocab_usage += vocab_usage

                # revise the indices based on the codebook order
                cur_head_indices = cur_head_indices + self.each_codebook_vocab_size * (
                        expert_idx * self.num_attention_heads + head_idx)
                latent_feature.append(cur_head_latent_feature)
                indices.append(cur_head_indices)

            latent_feature = torch.cat(latent_feature,
                                       dim=-1).contiguous().view(-1, hidden_dim)  # []
            indices = torch.cat(indices, dim=-1)

            latent_features.index_add_(0, top_x, latent_feature.to(features.dtype))
            indices_all.index_add_(0, top_x, indices)

        global_entropy_loss /= self.num_codebooks
        global_vq_loss /= self.num_codebooks
        global_vocab_usage /= self.num_codebooks

        latent_features = latent_features.reshape(batch_size, sequence_length, hidden_dim)
        indices_all = indices_all.reshape(batch_size, sequence_length, self.num_attention_heads)
        return latent_features, indices_all, global_vq_loss, global_entropy_loss, global_vocab_usage
