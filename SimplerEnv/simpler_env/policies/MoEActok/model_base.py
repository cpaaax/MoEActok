import torch
import numpy as np
from PIL import Image
import cv2
from .infer_decode import get_action_tokens_only_vae_moe
from transformers import AutoTokenizer, AutoModelForImageTextToText, Qwen2ForCausalLM, AutoModelForCausalLM
from transformers.models.siglip.modeling_siglip import SiglipVisionModel

from .mine_models import VLA_Model, UnitModel, ActionProjector_dropout, ActionVQVAE_MoE_Adapter, ImageProjector

from torchvision import transforms


class QwenVLAs:
    def __init__(self):
        pass

    def init_vla_model(self, args, ):

        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=Image.BICUBIC),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        tokenizer = AutoTokenizer.from_pretrained(args.ckpt_path, padding_side="left")

        tokenizer.soi_token_id = tokenizer.convert_tokens_to_ids('<soi>')
        tokenizer.eoi_token_id = tokenizer.convert_tokens_to_ids('<eoi>')
        tokenizer.sot_token_id = tokenizer.convert_tokens_to_ids('<sot>')
        tokenizer.eot_token_id = tokenizer.convert_tokens_to_ids('<eot>')

        tokenizer.left_arm_soa_token_id = tokenizer.convert_tokens_to_ids('<left_arm_soa>')
        tokenizer.left_arm_eoa_token_id = tokenizer.convert_tokens_to_ids('<left_arm_eoa>')
        tokenizer.right_arm_soa_token_id = tokenizer.convert_tokens_to_ids('<right_arm_soa>')
        tokenizer.right_arm_eoa_token_id = tokenizer.convert_tokens_to_ids('<right_arm_eoa>')

        tokenizer.left_arm_sost_token_id = tokenizer.convert_tokens_to_ids('<left_arm_sost>')
        tokenizer.left_arm_eost_token_id = tokenizer.convert_tokens_to_ids('<left_arm_eost>')
        tokenizer.right_arm_sost_token_id = tokenizer.convert_tokens_to_ids('<right_arm_sost>')
        tokenizer.right_arm_eost_token_id = tokenizer.convert_tokens_to_ids('<right_arm_eost>')

        tokenizer.left_arm_expert_s_token_id = tokenizer.convert_tokens_to_ids('<left_arm_expert_s>')
        tokenizer.left_arm_expert_e_token_id = tokenizer.convert_tokens_to_ids('<left_arm_expert_e>')
        tokenizer.right_arm_expert_s_token_id = tokenizer.convert_tokens_to_ids('<right_arm_expert_s>')
        tokenizer.right_arm_expert_e_token_id = tokenizer.convert_tokens_to_ids('<right_arm_expert_e>')

        tokenizer.ignore_id = -100

        action_vq_model_codebook_size = args.codebook_size
        self.act_token_start_idx = tokenizer(["<act_1>"]).input_ids[0][0]
        self.act_token_end_idx = tokenizer([f"<act_{action_vq_model_codebook_size}>"]).input_ids[0][0]

        self.state_token_start_idx = tokenizer(["<state_1>"]).input_ids[0][0]

        self.action_vqvae_model = ActionVQVAE_MoE_Adapter(
            input_emb_width=args.input_action_dim,
            codebook_size=args.codebook_size,
            codebook_dim=args.codebook_dim,
            n_latent_dims=512,
            down_t=1,
            output_emb_width=512,
            depth=3,
            dilation_growth_rate=3,
            num_codebooks=args.codebook_num,
            num_attention_heads=args.head_num
        )

        self.action_vqvae_model.load_state_dict(torch.load(args.action_vae_path))

        self.action_vqvae_model.eval().to(device, dtype=torch.bfloat16)
        self.action_vqvae_model.requires_grad_(False)

        self.action_vqvae_model.quantizer.get_all_embeddings()

        self.img_encoder = SiglipVisionModel.from_pretrained(args.img_encoder_path).to("cuda", dtype=torch.bfloat16)

        vlm = AutoModelForCausalLM.from_pretrained(
            args.ckpt_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2"  # "eager", # "flash_attention_2"
        )
        # vlm.resize_token_embeddings(len(tokenizer))
        vla = VLA_Model(vlm)

        image_action_projector_weights = torch.load(args.ckpt_path + "/projector.pth", map_location="cpu",
                                                    weights_only=False)
        action_projector_weights = image_action_projector_weights['action_projector']
        image_projector_weights = image_action_projector_weights['image_projector']

        action_projector = ActionProjector_dropout(input_dim=args.codebook_dim // args.head_num, output_dim=args.qwen_hidden_dim)
        image_projector = ImageProjector(input_dim=args.img_feature_dim, output_dim=args.qwen_hidden_dim)

        # state_projector.load_state_dict(state_projector_weights)
        action_projector.load_state_dict(action_projector_weights)
        image_projector.load_state_dict(image_projector_weights)
        model = UnitModel(
            vla,
            action_projector,
            image_projector
        )

        model.to(device, dtype=torch.bfloat16).eval()

        self.model = model
        self.tokenizer = tokenizer

        self.head_num = args.head_num
        self.codebook_size = args.codebook_size
        self.codebook_num = args.codebook_num
        self.expert_num = args.expert_num
        self.text_target_length = args.text_target_length

        return self

    def process_img(self, img):

        success, encoded_image = cv2.imencode(".jpg", img)
        jpeg_data = encoded_image.tobytes()

        img = cv2.imdecode(np.frombuffer(jpeg_data, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)

        return img

    def process_instruction(self, instruction):
        # process the instruction
        padding_value = self.tokenizer.pad_token_id
        input_text = instruction.lower()
        input_text_ids = torch.from_numpy(np.array(self.tokenizer([input_text]).input_ids)).long()

        if len(input_text_ids[0]) < self.text_target_length:
            input_text_ids = torch.cat(
                [input_text_ids, torch.full((1, self.text_target_length - len(input_text_ids[0])), padding_value)],
                dim=1)
        else:
            input_text_ids = input_text_ids[:, :self.text_target_length]

        self.input_text_ids = input_text_ids.to("cuda")

        self.text_start_embeddings = self.model.vla.model.model.embed_tokens(
            torch.ones(1, 1).long().to(self.device) * self.tokenizer.sot_token_id)
        self.text_end_embeddings = self.model.vla.model.model.embed_tokens(
            torch.ones(1, 1).long().to(self.device) * self.tokenizer.eot_token_id)

        self.img_start_embeddings = self.model.vla.model.model.embed_tokens(
            torch.ones(1, 1).long().to(self.device) * self.tokenizer.soi_token_id)
        self.img_end_embeddings = self.model.vla.model.model.embed_tokens(
            torch.ones(1, 1).long().to(self.device) * self.tokenizer.eoi_token_id)

        self.instance_start_embeddings = self.model.vla.model.model.embed_tokens(
            torch.ones(1, 1).long().to(self.device) * self.tokenizer.bos_token_id)
        self.instance_end_embeddings = self.model.vla.model.model.embed_tokens(
            torch.ones(1, 1).long().to(self.device) * self.tokenizer.eos_token_id)

    def update_observation(self, img, init_state, state_vocab_size=1024):
        img = self.process_img(img)

        img = [self.image_transform(img)]

        bins = np.linspace(-2.0, 2.0, state_vocab_size)

        init_state[-1] = int(init_state[-1] > 0.95)
        state = np.clip(init_state, -2.0, 2.0)  # truncate the state value range

        discretized_state = np.digitize(state, bins) + self.state_token_start_idx - 1
        state_ids = discretized_state
        return img, state_ids

    def get_qwen_actions(self, img, state_ids, pred_img=False, head_num=None,
                         codebook_size=None, expert_num=None):
        pixel_values_steps = torch.stack(img).to(self.device)
        state_ids = torch.from_numpy(state_ids).long().unsqueeze(0)  # init state ids

        left_arm_state_start = torch.ones((1, 1)).long() * self.tokenizer.left_arm_sost_token_id
        left_arm_state_end = torch.ones((1, 1)).long() * self.tokenizer.left_arm_eost_token_id
        # right_arm_state_start = torch.ones((1, 1)).long() * self.tokenizer.right_arm_sost_token_id
        # right_arm_state_end = torch.ones((1, 1)).long() * self.tokenizer.right_arm_eost_token_id
        state_ids = torch.cat(
            [
                left_arm_state_start,
                state_ids,
                left_arm_state_end,
                # right_arm_state_start,
                # state_ids[:, 7:],
                # right_arm_state_end
            ], dim=1
        )
        state_ids = state_ids.to(self.device, non_blocking=True)

        batch_size = 1
        img_input_len = 1

        img_embeddings = self.img_encoder(pixel_values_steps, output_hidden_states=True).hidden_states[-2]
        img_embeddings = self.model.image_projector(img_embeddings)

        # get input embeddings
        text_embeddings = self.model.vla.model.model.embed_tokens(self.input_text_ids)  # [batch, len, 896]
        img_embeddings = img_embeddings.contiguous().view(
            batch_size, img_input_len, -1,
            text_embeddings.shape[-1])  # [batch*img_input_len, 256, 896]->[batch, img_input_len, 256, 896]
        state_embeddings = self.model.vla.model.model.embed_tokens(state_ids)  # [batch, 7, 896]

        observation_img_embeddings = img_embeddings[:, 0]  # [batch, 256, 896]

        input_embedding = torch.cat([
            self.instance_start_embeddings,  # [1, 1, dim],
            self.text_start_embeddings,  # [1, 1, dim]
            text_embeddings,  # [1, len, dim]
            self.text_end_embeddings,
            state_embeddings,
            self.img_start_embeddings,
            observation_img_embeddings,
            self.img_end_embeddings,
        ], dim=1)  # [1, len, dim]

        attention_mask = torch.ones(batch_size, input_embedding.size(1)).to(input_embedding.device)

        input_text_lengths = self.input_text_ids.ne(self.tokenizer.pad_token_id)
        input_text_lengths = torch.sum(input_text_lengths, dim=1)

        for b in range(batch_size):
            pad_start = input_text_lengths[b] + 2  # 2 means instance_start and text_start
            pad_end = pad_start + self.input_text_ids.size(-1) - input_text_lengths[b]
            attention_mask[b, pad_start:pad_end] = 0

        if not hasattr(self, 'expert_token_start_idx'):
            self.expert_token_start_idx = None

        if pred_img:
            eot_token = [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
        else:
            eot_token = [self.tokenizer.eos_token_id, ]

        special_act_start_end_token_ids = [
            self.tokenizer.left_arm_soa_token_id,
            self.tokenizer.left_arm_eoa_token_id,
            self.tokenizer.right_arm_soa_token_id,
            self.tokenizer.right_arm_eoa_token_id,
            self.tokenizer.left_arm_expert_s_token_id,
            self.tokenizer.left_arm_expert_e_token_id,
            self.tokenizer.right_arm_expert_s_token_id,
            self.tokenizer.right_arm_expert_e_token_id,
        ]

        out_tokens = self.model.vla.generate_actions(input_embeddings=input_embedding,
                                                     attention_mask=attention_mask,
                                                     max_new_tokens=30,
                                                     eot_token=eot_token,
                                                     img_token_end_idx=None,
                                                     img_embedding_weight=None,
                                                     action_vqvae_model=self.action_vqvae_model,
                                                     act_token_start_idx=self.act_token_start_idx,
                                                     act_token_end_idx=self.act_token_end_idx,
                                                     action_projector=self.model.action_projector,
                                                     special_act_start_end_token_ids=special_act_start_end_token_ids,
                                                     head_num=head_num,
                                                     codebook_size=codebook_size,
                                                     expert_num=expert_num,
                                                     )

        suc, imgs, action_token_list = get_action_tokens_only_vae_moe(
            out_tokens, self.tokenizer, None, self.action_vqvae_model, None,
            self.act_token_start_idx, head_num, codebook_size, expert_num)

        return imgs, action_token_list

    def select_action(self, observation):
        state = observation["observation.state"]
        img = observation["observation.images.image_0"]
        instruction = observation["task"]

        self.process_instruction(instruction)

        img, state_ids = self.update_observation(img, state)

        pred_imgs, pred_actions = self.get_qwen_actions(img, state_ids, pred_img=False,
                                                        head_num=self.head_num, codebook_size=self.codebook_size,
                                                        expert_num=self.expert_num)
        return pred_actions
