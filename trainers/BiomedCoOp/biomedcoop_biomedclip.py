import copy
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.metrics import compute_accuracy
from trainers.prompt_templates import BIOMEDCOOP_TEMPLATES
from trainers.BiomedCoOp.scas import (
    ClassSpecificLowRankContextResidual,
    SupportConditionedAttributeSelector,
)
from open_clip.src.open_clip import create_model_from_pretrained, get_tokenizer


def l2_normalize(x, dim=-1, eps=1e-6):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


class TextEncoder(nn.Module):
    def __init__(self, biomedclip_model):
        super().__init__()
        self.model = biomedclip_model
        self.dtype = biomedclip_model.text.transformer.dtype

    def forward(self, prompts,tokenized_prompts):

        x = self.model.encode_text(prompts,True,tokenized_prompts)

        return x

class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.BIOMEDCOOP.N_CTX
        ctx_init = cfg.TRAINER.BIOMEDCOOP.CTX_INIT
        dtype = biomedclip_model.text.transformer.dtype
        ctx_dim = 768
        clip_imsize = 224
        cfg_imsize = cfg.INPUT.SIZE[0]
        self.tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init and n_ctx==4:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            prompt = self.tokenizer(ctx_init)
            with torch.no_grad():
                embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            if cfg.TRAINER.BIOMEDCOOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens) for Language prompting: {n_ctx}")
        self.ctx = nn.Parameter(ctx_vectors)
        self.scas_version = str(cfg.TRAINER.SCAS.VERSION).lower()
        self.scas_residual = None
        if bool(cfg.TRAINER.SCAS.ENABLED) and self.scas_version == "v3":
            if self.ctx.dim() != 2:
                raise ValueError(
                    "SCAS-v3 requires a shared BiomedCoOp context (CSC=False)"
                )
            self.scas_residual = ClassSpecificLowRankContextResidual(
                num_classes=n_cls,
                num_context_tokens=n_ctx,
                context_dim=ctx_dim,
                rank=int(cfg.TRAINER.SCAS.RESIDUAL_RANK),
                scale=float(cfg.TRAINER.SCAS.RESIDUAL_SCALE),
                dtype=dtype,
            )

        classnames = [name.replace("_", " ") for name in classnames]
        template_name_aliases = {
            "malignant": "malignant tumor",
            "normal, benign": "benign tumor",
            "normal": "normal lungs",
            "pneumonia": "viral pneumonia lungs",
        }
        template_classnames = [
            template_name_aliases.get(classname, classname) for classname in classnames
        ]
        missing_templates = [
            classname
            for classname in template_classnames
            if classname not in BIOMEDCOOP_TEMPLATES
        ]
        if missing_templates:
            raise KeyError(
                "Missing BiomedCoOp prompt templates for: {}".format(
                    ", ".join(missing_templates)
                )
            )

        name_lens = [len(self.tokenizer(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([self.tokenizer(p) for p in prompts])  # (n_cls, n_tkn)
        # Also create frozen CLIP
        biomedclip_model_temp,_ = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        teacher_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        biomedclip_model_temp = biomedclip_model_temp.float().eval().to(teacher_device)
        with torch.no_grad():
            embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(tokenized_prompts).type(dtype)
            self.ZS_image_encoder = biomedclip_model_temp.visual
            # Now pre-compute the frozen VL embeddings
            all_teacher_features = []

            for i in range(cfg.TRAINER.BIOMEDCOOP.N_PROMPTS):
                x_tokenized = torch.cat([self.tokenizer(BIOMEDCOOP_TEMPLATES[classname][i]) for classname in template_classnames])
                text_features = biomedclip_model_temp.encode_text(x_tokenized.to(teacher_device))
                all_teacher_features.append(text_features.unsqueeze(1))

        self.register_buffer(
            "fixed_embeddings",
            torch.cat(all_teacher_features, dim=1),
            persistent=False,
        )
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.BIOMEDCOOP.CLASS_TOKEN_POSITION

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts

    def forward(self):

        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)

        return prompts

    def forward_scas_residual(self):
        """Construct the class-isolated SCAS-v3 prompt branch.

        The shared context is detached deliberately. Consequently, losses
        computed from this branch can only update the low-rank residual and
        cannot perturb the original BiomedCoOp optimization path.
        """

        if self.scas_residual is None:
            raise RuntimeError("SCAS-v3 residual branch is not initialized")
        ctx = self.ctx.detach()
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        ctx = ctx + self.scas_residual().to(device=ctx.device, dtype=ctx.dtype)
        return self.construct_prompts(ctx, self.token_prefix, self.token_suffix)

class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, classnames, biomedclip_model)
        self.cfg = cfg
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = biomedclip_model.visual
        self.text_encoder = TextEncoder(biomedclip_model)
        self.logit_scale = biomedclip_model.logit_scale
        self.dtype = biomedclip_model.text.transformer.dtype
        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.n_cls = len(classnames)
        self.scas_enabled = bool(cfg.TRAINER.SCAS.ENABLED)
        self.scas_version = str(cfg.TRAINER.SCAS.VERSION).lower()
        self.scas = None
        if self.scas_enabled:
            self.scas = SupportConditionedAttributeSelector(
                cfg.TRAINER.SCAS,
                num_classes=self.n_cls,
                num_prompts=self.prompt_learner.fixed_embeddings.shape[1],
            )
            print(
                "SCAS enabled: version={}, warmup={} epoch(s), topk={}, temperature={}, "
                "prior_count={}, semantic_weight={}, kd_blend={}, max_gate={}".format(
                    str(cfg.TRAINER.SCAS.VERSION),
                    int(cfg.TRAINER.SCAS.WARMUP_EPOCHS),
                    int(cfg.TRAINER.SCAS.TOPK),
                    float(cfg.TRAINER.SCAS.TEMPERATURE),
                    float(cfg.TRAINER.SCAS.PRIOR_COUNT),
                    float(cfg.TRAINER.SCAS.SEMANTIC_WEIGHT),
                    float(cfg.TRAINER.SCAS.KD_BLEND),
                    float(cfg.TRAINER.SCAS.MAX_GATE),
                )
            )

    def forward(self, image, label=None, update_scas=False, local_image=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        prompts = self.prompt_learner()

        # Compute the prompted image and text features
        text_features = self.text_encoder(prompts, tokenized_prompts)
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = l2_normalize(image_features)
        text_features = l2_normalize(text_features)
        # Compute the prompted logits
        base_logits = logit_scale * image_features @ text_features.t()
        logits = base_logits
        residual_text_features = None
        residual_logits = None
        raw_scas_embeddings = None
        if self.scas_enabled and self.scas_version == "v3":
            residual_prompts = self.prompt_learner.forward_scas_residual()
            # The frozen PubMedBERT text tower is put into training mode by
            # the outer trainer and therefore uses dropout. Preserve and
            # restore RNG state around the extra v3 branch so its stochastic
            # forward cannot change the subsequent sampler/dropout trajectory
            # of the original BiomedCoOp base branch.
            rng_devices = []
            if image.is_cuda:
                device_index = image.device.index
                if device_index is None:
                    device_index = torch.cuda.current_device()
                rng_devices = [device_index]
            with torch.random.fork_rng(devices=rng_devices):
                residual_text_features = l2_normalize(
                    self.text_encoder(residual_prompts, tokenized_prompts)
                )
            learned_residual_logits = (
                logit_scale * image_features @ residual_text_features.t()
            )
            with torch.no_grad():
                raw_scas_embeddings, _ = self.scas.raw_selected_embeddings(
                    l2_normalize(self.prompt_learner.fixed_embeddings)
                )
                teacher_residual_logits = (
                    logit_scale
                    * image_features
                    @ raw_scas_embeddings.to(image_features.device).t()
                )
            teacher_anchor_blend = float(
                self.cfg.TRAINER.SCAS.TEACHER_ANCHOR_BLEND
            )
            residual_logits = (
                teacher_anchor_blend * teacher_residual_logits
                + (1.0 - teacher_anchor_blend) * learned_residual_logits
            )
            prediction_gate = self.scas.effective_gate().to(
                device=base_logits.device,
                dtype=base_logits.dtype,
            ).unsqueeze(0)
            logits = base_logits + prediction_gate * (
                residual_logits - base_logits
            )

        if self.prompt_learner.training:

            # Now calculate the frozen pre-trained features
            fixed_embeddings = self.prompt_learner.fixed_embeddings  # precomputed pre-trained frozen textual features
            fixed_embeddings = l2_normalize(fixed_embeddings)
            with torch.no_grad():
                zero_shot_features = self.prompt_learner.ZS_image_encoder(image.type(self.dtype))
                zero_shot_features = l2_normalize(zero_shot_features)

                scores = []
                for prompt_idx in range(fixed_embeddings.shape[1]):
                    prompt_features = fixed_embeddings[:, prompt_idx, :].to(image_features.device)
                    temp_logits = logit_scale * image_features @ prompt_features.t()
                    scores.append(torch.max(temp_logits, dim=1).values.mean())
                
                scores = torch.stack(scores)
                score_median = torch.median(scores)
                median_deviation = torch.median(torch.abs(scores - score_median)).clamp_min(1e-6)
                robust_z = (scores - score_median) / median_deviation
                tau = self.cfg.TRAINER.BIOMEDCOOP.TAU
                z_std = torch.std(robust_z).clamp_min(1e-6)
                mask = torch.abs((robust_z - torch.mean(robust_z)) / z_std) <= tau
                if not torch.any(mask):
                    mask = torch.ones_like(mask, dtype=torch.bool)
                selected_embeddings = fixed_embeddings[:, mask, :].mean(dim=1)
                selected_embeddings = l2_normalize(selected_embeddings)

                if self.scas_enabled:
                    if label is None:
                        raise ValueError("SCAS training requires support labels")
                    if update_scas:
                        self.scas.update(
                            zero_shot_features,
                            label,
                            fixed_embeddings,
                        )
                    if raw_scas_embeddings is None:
                        raw_scas_embeddings, _ = (
                            self.scas.raw_selected_embeddings(fixed_embeddings)
                        )
                    scas_semantic_gate = self.scas.effective_gate().to(
                        device=text_features.device,
                        dtype=text_features.dtype,
                    )
                    if self.scas_version != "v3":
                        scas_embeddings, _ = self.scas.selected_embeddings(
                            fixed_embeddings,
                            base_embeddings=selected_embeddings,
                        )
                        kd_blend = float(self.cfg.TRAINER.SCAS.KD_BLEND)
                        if not 0.0 <= kd_blend <= 1.0:
                            raise ValueError(
                                "TRAINER.SCAS.KD_BLEND must be in [0, 1]"
                            )
                        selected_embeddings = l2_normalize(
                            (1.0 - kd_blend) * selected_embeddings
                            + kd_blend * scas_embeddings
                        )
                
            fixed_embeddings = fixed_embeddings.mean(dim=1)
            fixed_embeddings = l2_normalize(fixed_embeddings)
            zero_shot_logits = (
                logit_scale
                * zero_shot_features.to(image_features.device)
                @ selected_embeddings.to(image_features.device).t()
            )

            # The base branch is intentionally optimized exactly as the
            # original BiomedCoOp model. SCAS-v3 never backpropagates through
            # this loss or through the base semantic/KD losses below.
            loss_ce = F.cross_entropy(base_logits,
                                   label)
            
            loss_sccm = F.mse_loss(
                text_features,
                fixed_embeddings.to(text_features.device),
            ) * self.cfg.TRAINER.BIOMEDCOOP.SCCM_LAMBDA

            loss_kdsp = F.kl_div(
                F.log_softmax(base_logits, dim=1),
                F.log_softmax(zero_shot_logits, dim=1),
                reduction='sum',
                log_target=True
            ) / logits.numel()
            loss_kdsp = loss_kdsp * self.cfg.TRAINER.BIOMEDCOOP.KDSP_LAMBDA

            if self.scas_enabled:
                if self.scas_version == "v3":
                    detached_base_logits = base_logits.detach()
                    residual_gate = scas_semantic_gate.unsqueeze(0)
                    residual_training_logits = (
                        detached_base_logits
                        + residual_gate
                        * (residual_logits - detached_base_logits)
                    )
                    # Subtracting the detached base risk preserves the exact
                    # CE gradient for the residual while making the auxiliary
                    # term zero when all safety gates are closed.
                    loss_residual_ce = F.cross_entropy(
                        residual_training_logits, label
                    ) - F.cross_entropy(detached_base_logits, label)
                    per_class_scas_loss = (
                        1.0
                        - (
                            residual_text_features
                            * raw_scas_embeddings.to(
                                residual_text_features.device
                            )
                        ).sum(dim=1)
                    )
                    active_semantic_classes = (
                        scas_semantic_gate > 0
                    ).to(per_class_scas_loss.dtype)
                    loss_semantic = (
                        per_class_scas_loss * active_semantic_classes
                    ).sum() / active_semantic_classes.sum().clamp_min(1.0)
                    residual_penalty = (
                        self.prompt_learner.scas_residual.penalty()
                    )
                    loss_scas = (
                        float(self.cfg.TRAINER.SCAS.RESIDUAL_CE_WEIGHT)
                        * loss_residual_ce
                        + float(self.cfg.TRAINER.SCAS.SEMANTIC_WEIGHT)
                        * loss_semantic
                        + float(self.cfg.TRAINER.SCAS.RESIDUAL_L2_WEIGHT)
                        * residual_penalty
                    )
                    return logits, loss_ce, loss_sccm, loss_kdsp, loss_scas

                per_class_scas_loss = (
                    1.0
                    - (
                        text_features
                        * raw_scas_embeddings.to(text_features.device)
                    ).sum(dim=1)
                )
                loss_scas = (
                    per_class_scas_loss * scas_semantic_gate
                ).mean()
                loss_scas = (
                    loss_scas * self.cfg.TRAINER.SCAS.SEMANTIC_WEIGHT
                )
                return logits, loss_ce, loss_sccm, loss_kdsp, loss_scas

            if local_image is not None:
                # Reuse the same prompted text features for a single MRVA crop.
                # The frozen image tower needs no activation graph here.
                with torch.no_grad():
                    local_features = l2_normalize(
                        self.image_encoder(local_image.type(self.dtype))
                    )
                local_logits = logit_scale * local_features @ text_features.t()
                return logits, loss_ce, loss_sccm, loss_kdsp, local_logits
            return logits, loss_ce, loss_sccm, loss_kdsp
        else:
            return logits

    @torch.no_grad()
    def scas_validation_logits(self, image):
        """Return base and frozen-teacher logits for validation vetoing."""

        prompts = self.prompt_learner()
        text_features = l2_normalize(
            self.text_encoder(prompts, self.tokenized_prompts)
        )
        image_features = l2_normalize(
            self.image_encoder(image.type(self.dtype))
        )
        scale = self.logit_scale.exp()
        base_logits = scale * image_features @ text_features.t()
        raw_embeddings, _ = self.scas.raw_selected_embeddings(
            l2_normalize(self.prompt_learner.fixed_embeddings)
        )
        teacher_logits = (
            scale
            * image_features
            @ raw_embeddings.to(image_features.device).t()
        )
        return base_logits, teacher_logits


@TRAINER_REGISTRY.register()
class BiomedCoOp_BiomedCLIP(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.BIOMEDCOOP.PREC in ["fp16", "fp32", "amp"]
        if cfg.TRAINER.SCAS.ENABLED:
            assert cfg.TRAINER.SCAS.VERSION in ["v1", "v2", "v3"]
            assert cfg.TRAINER.SCAS.WARMUP_EPOCHS >= 1
            assert cfg.TRAINER.SCAS.SEMANTIC_WEIGHT >= 0
            assert 0.0 <= cfg.TRAINER.SCAS.KD_BLEND <= 1.0
            assert cfg.TRAINER.SCAS.UTILITY_TEMPERATURE > 0
            assert cfg.TRAINER.SCAS.UTILITY_LCB_Z >= 0
            assert 0.0 <= cfg.TRAINER.SCAS.MAX_GATE <= 1.0
            assert cfg.TRAINER.SCAS.MIN_SUPPORT_COUNT >= 1
            assert cfg.TRAINER.SCAS.UTILITY_BALANCED_ACCURACY_WEIGHT >= 0
            assert cfg.TRAINER.SCAS.UTILITY_HARM_WEIGHT >= 0
            if cfg.TRAINER.SCAS.VERSION == "v3":
                assert not cfg.TRAINER.BIOMEDCOOP.CSC
                assert 1 <= cfg.TRAINER.SCAS.RESIDUAL_RANK <= (
                    cfg.TRAINER.BIOMEDCOOP.N_CTX
                )
                assert cfg.TRAINER.SCAS.RESIDUAL_SCALE > 0
                assert cfg.TRAINER.SCAS.RESIDUAL_CE_WEIGHT >= 0
                assert cfg.TRAINER.SCAS.RESIDUAL_L2_WEIGHT >= 0
                assert 0.0 <= cfg.TRAINER.SCAS.TEACHER_ANCHOR_BLEND <= 1.0

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading BiomedCLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        biomedclip_model, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        if cfg.TRAINER.BIOMEDCOOP.PREC == "fp32" or cfg.TRAINER.BIOMEDCOOP.PREC == "amp":
            biomedclip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, biomedclip_model.eval())

        print("Turning off gradients in both the image and the text encoder")
        names_to_update = {"prompt_learner.ctx"}
        if cfg.TRAINER.SCAS.ENABLED and cfg.TRAINER.SCAS.VERSION == "v3":
            names_to_update.update(
                {
                    "prompt_learner.scas_residual.left",
                    "prompt_learner.scas_residual.right",
                }
            )

        for name, param in self.model.named_parameters():
            if name not in names_to_update:
                param.requires_grad_(False)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")
        print(f"Parameters count: {len(enabled)}")

        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model, self.optim, self.sched)
        # Cosine scheduler
        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.step_counter = 1
        self.scaler = GradScaler() if cfg.TRAINER.BIOMEDCOOP.PREC == "amp" else None
        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        scaler = self.scaler
        scas_enabled = bool(self.cfg.TRAINER.SCAS.ENABLED)
        update_scas = scas_enabled and (
            self.epoch < int(self.cfg.TRAINER.SCAS.WARMUP_EPOCHS)
        )

        prec = self.cfg.TRAINER.BIOMEDCOOP.PREC
        if prec == "amp":
            with autocast():
                model_output = model(
                    image,
                    label,
                    update_scas=update_scas,
                )
                if scas_enabled:
                    logits, loss_ce, loss_sccm, loss_kdsp, loss_scas = (
                        model_output
                    )
                else:
                    logits, loss_ce, loss_sccm, loss_kdsp = model_output
                    loss_scas = None
                loss = loss_ce + loss_sccm + loss_kdsp
                if loss_scas is not None:
                    loss = loss + loss_scas
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            model_output = model(
                image,
                label,
                update_scas=update_scas,
            )
            if scas_enabled:
                logits, loss_ce, loss_sccm, loss_kdsp, loss_scas = model_output
            else:
                logits, loss_ce, loss_sccm, loss_kdsp = model_output
                loss_scas = None
            loss = loss_ce + loss_sccm + loss_kdsp
            if loss_scas is not None:
                loss = loss + loss_scas
            self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(logits, label)[0].item(),
        }
        if loss_scas is not None:
            loss_summary["loss_scas"] = loss_scas.item()

        if (self.batch_idx + 1) == self.num_batches:
            if update_scas and (
                self.epoch + 1 == int(self.cfg.TRAINER.SCAS.WARMUP_EPOCHS)
            ):
                base_model = self.model.module if isinstance(
                    self.model, nn.DataParallel
                ) else self.model
                base_model.scas.finalize(
                    base_model.prompt_learner.fixed_embeddings,
                    logit_scale=float(base_model.logit_scale.exp().item()),
                )
                if (
                    base_model.scas.version == "v3"
                    and base_model.scas.validation_veto
                    and self.val_loader is not None
                ):
                    was_training = base_model.training
                    base_model.eval()
                    validation_base = []
                    validation_teacher = []
                    validation_labels = []
                    with torch.no_grad():
                        for validation_batch in self.val_loader:
                            validation_image, validation_label = (
                                self.parse_batch_test(validation_batch)
                            )
                            base_values, teacher_values = (
                                base_model.scas_validation_logits(
                                    validation_image
                                )
                            )
                            validation_base.append(base_values.cpu())
                            validation_teacher.append(teacher_values.cpu())
                            validation_labels.append(validation_label.cpu())
                    base_model.scas.apply_validation_veto(
                        torch.cat(validation_base, dim=0),
                        torch.cat(validation_teacher, dim=0),
                        torch.cat(validation_labels, dim=0),
                    )
                    if was_training:
                        base_model.train()
                stats = base_model.scas.diagnostics()
                print(
                    "SCAS support statistics frozen: count=[{:.0f}, {:.0f}], "
                    "prompt_entropy={:.4f}, max_weight={:.4f}, updates={:.0f}, "
                    "gate=[{:.4f}, {:.4f}, {:.4f}], "
                    "utility_lcb=[{:.4f}, {:.4f}, {:.4f}]".format(
                        stats["support_count_min"],
                        stats["support_count_max"],
                        stats["weight_entropy_mean"],
                        stats["weight_max_mean"],
                        stats["updates"],
                        stats["gate_min"],
                        stats["gate_mean"],
                        stats["gate_max"],
                        stats["utility_lcb_min"],
                        stats["utility_lcb_mean"],
                        stats["utility_lcb_max"],
                    )
                )
                print(
                    "SCAS class gates: {}".format(
                        [
                            round(float(value), 6)
                            for value in base_model.scas.effective_gate().tolist()
                        ]
                    )
                )
                print(
                    "SCAS class utility LCB: {}".format(
                        [
                            round(float(value), 6)
                            for value in base_model.scas.utility_lcb.tolist()
                        ]
                    )
                )
                if base_model.scas.version == "v3":
                    print(
                        "SCAS-v3 macro-F1 gain: {}".format(
                            [
                                round(float(value), 6)
                                for value in base_model.scas.utility_macro_f1_gain.tolist()
                            ]
                        )
                    )
                    print(
                        "SCAS-v3 balanced-accuracy gain: {}".format(
                            [
                                round(float(value), 6)
                                for value in base_model.scas.utility_balanced_accuracy_gain.tolist()
                            ]
                        )
                    )
                    print(
                        "SCAS-v3 other-class harm: {}".format(
                            [
                                round(float(value), 6)
                                for value in base_model.scas.utility_other_class_harm.tolist()
                            ]
                        )
                    )
                    print(
                        "SCAS-v3 jackknife SE: {}".format(
                            [
                                round(float(value), 6)
                                for value in base_model.scas.utility_jackknife_se.tolist()
                            ]
                        )
                    )
                    print(
                        "SCAS-v3 validation utility LCB: {}".format(
                            [
                                round(float(value), 6)
                                for value in base_model.scas.validation_utility_lcb.tolist()
                            ]
                        )
                    )
                    print(
                        "SCAS-v3 validation other-class harm: {}".format(
                            [
                                round(float(value), 6)
                                for value in base_model.scas.validation_other_class_harm.tolist()
                            ]
                        )
                    )
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            for key in list(state_dict.keys()):
                if key.endswith("prompt_learner.token_prefix"):
                    del state_dict[key]
                elif key.endswith("prompt_learner.token_suffix"):
                    del state_dict[key]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)
