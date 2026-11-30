import torch

from vla_foundry.models.base_model import BaseModel
from vla_foundry.models.diffusion.noise_scheduler import NoiseScheduler
from vla_foundry.models.diffusion.unet import SinusoidalPositionEmbeddings
from vla_foundry.models.transformer import Transformer
from vla_foundry.models.transformer_hf import TransformerHF
from vla_foundry.models.vision_language_backbones import BaseBackboneWrapper
from vla_foundry.params.model_params import DiffusionPolicyParams


def twin_batch(input_ids, pixel_values, attention_mask, attention_mask_images):
    """A training batch whose samples carry their twin's images after their own ([B, 2n] images, data.twin_suffix) ->
    a batch of 2B samples with n images each: the B samples in their own look, then the same B in their twin's."""
    b = input_ids.shape[0]
    grouped = pixel_values.ndim == 5
    images = pixel_values if grouped else pixel_values.unflatten(0, (b, pixel_values.shape[0] // b))
    if images.shape[1] % 2:
        raise ValueError(f"twins: {images.shape[1]} images per sample, not a sample's own images and its twin's")
    n = images.shape[1] // 2
    images = torch.cat([images[:, :n], images[:, n:]])
    pixel_values = images if grouped else images.flatten(0, 1)
    if attention_mask_images is not None:
        attention_mask_images = torch.cat([attention_mask_images[:, :n], attention_mask_images[:, n:]])
    input_ids = torch.cat([input_ids, input_ids])
    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, attention_mask])
    return input_ids, pixel_values, attention_mask, attention_mask_images


class DiffusionPolicy(BaseModel):
    def __init__(
        self,
        model_params: DiffusionPolicyParams,
        vision_language_backbone: BaseBackboneWrapper,
        transformer: Transformer | TransformerHF,
        noise_scheduler: NoiseScheduler,
    ):
        super().__init__(model_params)
        self.vision_language_backbone = vision_language_backbone
        self.transformer = transformer
        self.scheduler = noise_scheduler
        self.proprioception_dim = model_params.proprioception_dim

        backbone_dim = vision_language_backbone.get_conditioning_embeddings_dim()
        self.time_encoding = torch.nn.Embedding(noise_scheduler.num_timesteps, backbone_dim)
        self.sinusoidal_position_embeddings = SinusoidalPositionEmbeddings(backbone_dim)
        self.output_layer = torch.nn.Linear(transformer.hidden_dim, model_params.action_dim)
        self.action_encode = torch.nn.Linear(model_params.action_dim, transformer.hidden_dim)
        self.condition_encode = torch.nn.Linear(backbone_dim, transformer.hidden_dim)
        self.proprioception_encode = (
            torch.nn.Linear(self.proprioception_dim, transformer.hidden_dim) if self.proprioception_dim > 0 else None
        )

        self.diffusion_step_conditioning = model_params.diffusion_step_conditioning
        self.input_noise_std = model_params.input_noise_std
        self.num_action_head_repeats = model_params.num_action_head_repeats
        if model_params.twin_consistency_weight > 0 and (self.num_action_head_repeats or 1) > 1:
            raise ValueError("twin_consistency_weight cannot be combined with num_action_head_repeats")
        # The action head reads the transformer's last hidden states and nothing else. Our own Transformer would
        # also project every token onto its vocabulary, logits that are thrown away (for a 256-wide, 6-layer head
        # with the default 50k vocabulary that projection is more arithmetic than the layers), so it is told not to.
        self._head_kwargs = {"compute_logits": False} if isinstance(transformer, Transformer) else {}
        # Depth-lifted image tokens with 4D rotary positions (models/rope4d.py): the arm's forward kinematics, the
        # normalisation of the actions and the joint state (set_geometry_normalization), the embedding of a patch
        # without a place, and the holes drawn in training (and, for a robustness test, when served)
        self.fk = None
        self.depth_hole_fraction = model_params.depth_hole_fraction
        self.eval_hole_fraction = 0.0
        if model_params.geometry_path:
            from vla_foundry.models.rope4d import SerialChainFK

            if getattr(transformer.model_params, "positional_embedding_type", None) != "rope4d":
                raise ValueError("model.geometry_path is for transformer.positional_embedding_type rope4d")
            self.fk = SerialChainFK.from_file(model_params.geometry_path)
            self.geometry_joints = model_params.geometry_joints
            # float32 and off the buffers (as the kinematics' constants); set at the start of training and by the
            # policy server, from the normaliser of the data (set_geometry_normalization)
            self._norm = None
            self.no_place = torch.nn.Parameter(torch.randn(transformer.hidden_dim) * 0.02)
        self.initialize_weights()

    def set_geometry_normalization(self, normalizer, action_field="action", state_field="state"):
        """Keep the normalisation of the actions and of the joint state (global scope), which the forward kinematics
        of the action and proprioception tokens' places undoes (rope4d)."""
        if self.fk is None or normalizer is None:
            return
        norm = {}
        for name, field in (("action", action_field), ("state", state_field)):
            center, scale = normalizer._get_normalization_params(field)
            if center.ndim != 1:
                raise ValueError(f"rope4d: the {field} normalisation must have global scope, not per time step")
            norm[name] = (center.float().clone(), scale.float().clone())
        self._norm = norm

    def _gripper_places(self, normalized, kind):
        """Normalised actions or states [B, T, D] -> the tool's place [B, T, 3] by forward kinematics."""
        if self._norm is None:
            raise RuntimeError("rope4d: set_geometry_normalization was not called (the data's normalisation)")
        nj = self.geometry_joints
        center, scale = (x[:nj].to(normalized.device) for x in self._norm[kind])
        return self.fk(normalized[..., :nj].float() * scale + center)

    def _token_places(self, patch_points, n_prefix, proprioception, actions, past_mask, length):
        """Places and times [B, length, 4] of every token of the transformer's input (rope4d): the instruction and the
        flow time none, image tokens their patch points (with holes in training), the proprioception token the
        gripper's place now, action tokens the gripper's place under each (noised) action at its step's time. Also
        returns where the image tokens are and which have no place."""
        B = actions.shape[0]
        positions = actions.new_zeros(B, length, 4, dtype=torch.float32)
        points = patch_points.float()  # [B, N, P, 5]: x, y, z, valid, t
        N, P = points.shape[1], points.shape[2]
        valid = points[..., 3]
        image = slice(n_prefix, n_prefix + N * P)
        place = torch.cat([points[..., :3] * valid[..., None], points[..., 4:5]], dim=-1)
        positions[:, image] = place.flatten(1, 2)
        T = actions.shape[1]
        if proprioception is not None:
            n = proprioception.shape[1]
            start = length - T - n
            positions[:, start : start + n, :3] = self._gripper_places(proprioception, "state")
        positions[:, length - T :, :3] = self._gripper_places(actions, "action")
        past = past_mask.sum(dim=1, keepdim=True) if past_mask is not None else torch.zeros(B, 1, device=actions.device)
        positions[:, length - T :, 3] = torch.arange(T, device=actions.device)[None].float() - past.float()
        return positions, image, valid.flatten(1, 2)

    @staticmethod
    def _holes(patch_points, fraction):
        """patch_points with holes drawn into their valid flags (rope4d.depth_holes), once per batch."""
        if patch_points is None or fraction <= 0:
            return patch_points
        from vla_foundry.models.rope4d import depth_holes

        P = patch_points.shape[2]
        valid = depth_holes(patch_points[..., 3].float(), int(round(P**0.5)), fraction)
        return torch.cat([patch_points[..., :3], valid[..., None].to(patch_points.dtype), patch_points[..., 4:]], -1)

    def _with_places(self, transformer_input, patch_points, n_prefix, proprioception, actions, past_mask):
        """rope4d: the token places for the transformer and the no-place embedding added to image tokens without a
        valid depth. Without geometry: (input, {})."""
        if self.fk is None:
            return transformer_input, {}
        if patch_points is None:
            raise ValueError("rope4d: the batch has no patch_points (data.point_fields)")
        positions, image, valid = self._token_places(
            patch_points, n_prefix, proprioception, actions, past_mask, transformer_input.shape[1]
        )
        missing = (1 - valid)[..., None].to(transformer_input.dtype) * self.no_place.to(transformer_input.dtype)
        transformer_input = torch.cat(
            [transformer_input[:, : image.start], transformer_input[:, image] + missing, transformer_input[:, image.stop :]],
            dim=1,
        )
        return transformer_input, {"positions": positions}

    def _prefix_tokens(self):
        """Tokens before the image tokens: the flow time (when concatenated) and the instruction's."""
        time = 1 if self.diffusion_step_conditioning == "concat" else 0
        return time + int(getattr(self.vision_language_backbone, "text_tokens", 0) or 0)

    def initialize_weights(self):
        # Initialize time encoding weights with sinusoidal position embeddings
        timesteps = torch.arange(self.time_encoding.weight.shape[0])
        with torch.no_grad():
            self.time_encoding.weight.copy_(self.sinusoidal_position_embeddings.forward(timesteps))

        # Initialize output layer weights with Xavier initialization
        torch.nn.init.xavier_uniform_(self.output_layer.weight)
        if self.proprioception_encode is not None:
            torch.nn.init.xavier_uniform_(self.proprioception_encode.weight)

    def _build_transformer_input(self, backbone_embeddings, time_embeddings, noisy_action, proprio_embeddings=None):
        """Build transformer input by combining conditioning, time, and action embeddings.

        Supports two time conditioning strategies:
        - CONCAT: Prepend time as a separate token [time, backbone] → [B, 1+N, D]
        - ADD: Add time to backbone embeddings element-wise → [B, N, D]

        Args:
            backbone_embeddings: [B, N, backbone_dim] from vision-language backbone
            time_embeddings: [B, 1, backbone_dim] from time encoding
            noisy_action: [B, T, transformer_dim] encoded noisy actions
            proprio_embeddings: Optional [B, P, transformer_dim] encoded proprioception

        Returns:
            transformer_input: [B, C+P+T, transformer_dim]
        """
        if self.diffusion_step_conditioning == "add":
            conditional_embeddings = backbone_embeddings + time_embeddings
        elif self.diffusion_step_conditioning == "concat":
            conditional_embeddings = torch.cat([time_embeddings, backbone_embeddings], dim=1)
        else:
            raise ValueError(f"Unknown diffusion_step_conditioning: {self.diffusion_step_conditioning}")

        conditional_embeddings = self.condition_encode(conditional_embeddings)

        parts = [conditional_embeddings]
        if proprio_embeddings is not None:
            parts.append(proprio_embeddings)
        parts.append(noisy_action)

        return torch.cat(parts, dim=1)

    def forward(
        self,
        input_ids,
        pixel_values,
        attention_mask,
        attention_mask_images,
        actions,
        noise,
        past_mask,
        future_mask,
        proprioception=None,
        **kwargs,
    ):
        # Sample random timesteps (a batch of counterfactual pairs brings its own: a sample and its counterpart share one)
        timesteps = kwargs.pop("timesteps", None)
        if timesteps is None:
            timesteps = torch.randint(0, self.scheduler.num_timesteps, (actions.shape[0],)).to(actions.device)  # [bsz]
        if self.training and self.model_params.twin_consistency_weight > 0:
            # each sample and its twin (the same frame in another look), at the same flow time from the same noise
            input_ids, pixel_values, attention_mask, attention_mask_images = twin_batch(
                input_ids, pixel_values, attention_mask, attention_mask_images
            )
            actions, noise, past_mask, future_mask, timesteps = (
                torch.cat([x, x]) for x in (actions, noise, past_mask, future_mask, timesteps)
            )
            if proprioception is not None:
                proprioception = torch.cat([proprioception, proprioception])

        # Sample action to denoise
        noisy_action = self.scheduler.add_noise(actions, noise, timesteps, mask=future_mask)
        noisy_action = torch.where(future_mask.unsqueeze(-1), noisy_action, actions)
        if self.input_noise_std > 0:
            noisy_action = noisy_action + torch.randn_like(noisy_action) * self.input_noise_std
        noisy_raw = noisy_action  # (rope4d: the action tokens' places come from the noised actions)
        patch_points = self._holes(kwargs.pop("patch_points", None), self.depth_hole_fraction if self.training else 0)
        noisy_action = self.action_encode(noisy_action)

        # Get backbone embeddings (handles text+image concatenation)
        backbone_output = self.vision_language_backbone.get_action_conditioning(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            attention_mask_images=attention_mask_images,
            **kwargs,
        )

        backbone_embeddings = backbone_output.embeddings
        num_repeats = self.num_action_head_repeats
        if num_repeats is not None and num_repeats > 1:
            # Verify action-side inputs were tiled to [B*N] by the batch handler
            vlm_batch_size = input_ids.shape[0]
            assert actions.shape[0] == vlm_batch_size * num_repeats, (
                f"Expected actions batch size {vlm_batch_size * num_repeats} (vlm_batch={vlm_batch_size} * "
                f"num_repeats={num_repeats}), got {actions.shape[0]}"
            )
            assert noise.shape[0] == vlm_batch_size * num_repeats, (
                f"Expected noise batch size {vlm_batch_size * num_repeats}, got {noise.shape[0]}"
            )
            assert future_mask.shape[0] == vlm_batch_size * num_repeats, (
                f"Expected future_mask batch size {vlm_batch_size * num_repeats}, got {future_mask.shape[0]}"
            )
            if proprioception is not None:
                assert proprioception.shape[0] == vlm_batch_size * num_repeats, (
                    f"Expected proprioception batch size {vlm_batch_size * num_repeats}, got {proprioception.shape[0]}"
                )
            # Tile backbone embeddings to match the action batch size [B*N]
            backbone_embeddings = backbone_embeddings.repeat_interleave(num_repeats, dim=0)

        # Time embeddings (batch, 1, backbone_dim) — batch is [B*N] when repeating, else [B]
        time_embeddings = self.time_encoding(timesteps).unsqueeze(1)

        # Proprioception embeddings (already tiled to [B*N] by the batch handler when num_repeats > 1)
        proprio_embeddings = None
        if self.proprioception_encode is not None and proprioception is not None:
            proprio_embeddings = self.proprioception_encode(proprioception)
            if self.input_noise_std > 0:
                proprio_embeddings = proprio_embeddings + torch.randn_like(proprio_embeddings) * self.input_noise_std

        # Build transformer input using time conditioning strategy
        transformer_input = self._build_transformer_input(
            backbone_embeddings=backbone_embeddings,
            time_embeddings=time_embeddings,
            noisy_action=noisy_action,
            proprio_embeddings=proprio_embeddings,
        )
        transformer_input, places = self._with_places(
            transformer_input, patch_points, self._prefix_tokens(), proprioception, noisy_raw, past_mask
        )

        # Pass through transformer
        transformer_output = self.transformer(
            inputs_embeds=transformer_input,
            output_hidden_states=True,
            use_cache=False,
            **self._head_kwargs,
            **places,
        )

        # Extract predicted direction to denoise the action (B, 1+N+P+T, D) -> (B, T, D)
        action_seq_len = noise.shape[1]
        predicted_direction = self.output_layer(transformer_output.hidden_states[-1][:, -action_seq_len:, :])

        return predicted_direction

    @torch.no_grad()
    def generate_actions(
        self,
        input_ids,
        pixel_values,
        actions,
        attention_mask=None,
        attention_mask_images=None,
        num_inference_steps=None,
        past_mask=None,
        proprioception=None,
        **kwargs,  # Ignore extra params like point_cloud (used by other models)
    ):
        """
        Generate actions using iterative denoising through the diffusion process.

        Args:
            input_ids: Text input token IDs
            pixel_values: Input images/pixel values
            actions: Input actions (past timesteps are given in the same sequence, others can be noise)
            attention_mask: Optional attention mask for text
            attention_mask_images: Optional attention mask for camera images
            num_inference_steps: Number of denoising steps (defaults to scheduler.num_timesteps)
            past_mask: Optional mask indicating which actions are from past (1) vs future (0)
            proprioception: Optional proprioception input
            **kwargs: Model-specific args

        Returns:
            Generated actions
        """
        if num_inference_steps is None:
            num_inference_steps = self.scheduler.num_timesteps
        num_inference_steps = int(num_inference_steps)
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be > 0, got {num_inference_steps}")

        batch_size = actions.shape[0]
        device = actions.device
        patch_points = self._holes(kwargs.pop("patch_points", None), self.eval_hole_fraction)  # (a robustness test)

        # Precompute backbone embeddings (reused across all denoising steps)
        backbone_output = self.vision_language_backbone.get_action_conditioning(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            attention_mask_images=attention_mask_images,
            **kwargs,
        )

        # Initialize actions with noise (preserve past actions if past_mask provided)
        if past_mask is not None:
            original_past_actions = actions.clone() * past_mask[:, :, None].float()
            # Keep past actions, add noise to future actions
            actions = actions * past_mask[:, :, None].float() + torch.randn_like(actions) * (
                1 - past_mask[:, :, None].float()
            )
        else:
            # All actions are noise
            actions = torch.randn_like(actions)

        # Precompute proprioception embedding
        proprio_embeddings = None
        if self.proprioception_encode is not None and proprioception is not None:
            proprio_embeddings = self.proprioception_encode(proprioception)

        # Iterative denoising loop
        step_size = max(1, self.scheduler.num_timesteps // num_inference_steps)
        for step in range(self.scheduler.num_timesteps - 1, 0, -step_size):
            # Create timesteps for current step
            timesteps = torch.tensor([step] * batch_size, device=device)
            time_embeddings = self.time_encoding(timesteps).unsqueeze(1)

            # Encode current actions
            action_encoding = self.action_encode(actions)

            # Build transformer input using time conditioning strategy
            transformer_input = self._build_transformer_input(
                backbone_embeddings=backbone_output.embeddings,
                time_embeddings=time_embeddings,
                noisy_action=action_encoding,
                proprio_embeddings=proprio_embeddings,
            )
            transformer_input, places = self._with_places(
                transformer_input, patch_points, self._prefix_tokens(), proprioception, actions, past_mask
            )

            # Pass through transformer
            transformer_output = self.transformer(
                inputs_embeds=transformer_input,
                output_hidden_states=True,
                use_cache=False,
                **self._head_kwargs,
                **places,
            )

            # Extract predicted direction to denoise the action
            action_seq_len = actions.shape[1]
            predicted_direction = self.output_layer(transformer_output.hidden_states[-1][:, -action_seq_len:, :])

            # Denoise actions using scheduler step
            predicted_actions = self.scheduler.step(predicted_direction, step, actions, step_size=step_size)

            # Preserve past actions if mask provided
            if past_mask is not None:
                past_mask_expanded = past_mask[:, :, None].to(actions.dtype)
                actions = original_past_actions + predicted_actions * (1 - past_mask_expanded)
            else:
                actions = predicted_actions

        return actions
