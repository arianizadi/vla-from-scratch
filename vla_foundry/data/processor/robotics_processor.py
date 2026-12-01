import logging
import os

import draccus
import numpy as np
import torch

from vla_foundry.data.processor import apply_chat_template, get_processor
from vla_foundry.data.processor.notes import NoteTokens, paraphrase, training_pair
from vla_foundry.data.robotics.normalization import RoboticsNormalizer
from vla_foundry.file_utils import json_load
from vla_foundry.params.data_params import RoboticsDataParams


class RoboticsProcessor:
    """
    This class handles tokenization and normalization of robotics data.
    It also handles image loading and processing.
    """

    def __init__(self, data_params: RoboticsDataParams, pretrained_path: str | None = None):
        self.data_params = data_params
        self.vlm_processor = get_processor(data_params)
        self.processor_kwargs = getattr(data_params, "processor_kwargs", {})
        # Reason-then-act policies: the prompt carries the held note and the current one (processor/notes.py)
        self.note_tokens = (
            NoteTokens(self.vlm_processor, apply_chat_template) if getattr(data_params, "notes", False) else None
        )

        if pretrained_path is not None:
            self.normalizer = (
                RoboticsNormalizer.from_pretrained(pretrained_path) if data_params.normalization.enabled else None
            )
        else:
            statistics_entries = [json_load(stats_path) for stats_path in data_params.dataset_statistics]
            if self.data_params.normalization.enabled and statistics_entries:
                self.normalizer = RoboticsNormalizer(
                    normalization_params=self.data_params.normalization,
                    statistics_data=statistics_entries,
                )
            else:
                self.normalizer = None

    def save(self, experiment_path: str):
        with open(os.path.join(experiment_path, "config_processor.yaml"), "w") as f:
            draccus.dump(self.data_params, f)

    @classmethod
    def load(cls, config_path: str):
        return cls(RoboticsDataParams.from_file(config_path))

    @classmethod
    def from_pretrained(cls, config_path: str):
        data_params = RoboticsDataParams.from_file(os.path.join(config_path, "config_processor.yaml"))
        return cls(data_params, pretrained_path=config_path)

    def denormalize_first_sample_images(self, pixel_values, image_grid_thw=None, batch_size=1):
        """Denormalize pixel_values and return images for the first sample in the batch.

        Intended for visualization/logging during inference. Only processes the
        first sample to avoid unnecessary computation.

        Supports both standard processors ((..., C, H, W) tensors) and Qwen-style
        processors (flat (total_patches, patch_dim) tensors with image_grid_thw metadata).

        Args:
            pixel_values: Tensor of shape (B, N, C, H, W) for standard processors,
                          or (B*N, C, H, W) for processors that flatten the batch and image dims,
                          or (total_patches, patch_dim) for Qwen-style processors.
            image_grid_thw: Optional tensor of shape (num_images, 3) with [grid_t, grid_h, grid_w]
                            per image. Required for Qwen-style denormalization.
            batch_size: Number of samples in the batch. Used to extract the first sample's
                        images from 4D [B*N, C, H, W] pixel_values. Defaults to 1.

        Returns:
            List of (H, W, C) numpy arrays with uint8 values in [0, 255],
            one per image/frame in the first sample.
        """
        image_processor = self.vlm_processor.image_processor
        mean = torch.tensor(image_processor.image_mean, dtype=pixel_values.dtype, device=pixel_values.device)
        std = torch.tensor(image_processor.image_std, dtype=pixel_values.dtype, device=pixel_values.device)

        if image_grid_thw is not None:
            return self._denormalize_qwen_pixel_values(pixel_values, image_grid_thw, mean, std)

        # Standard pixel_values: either [B, N, C, H, W] (5D) or [B*N, C, H, W] (4D).
        # Extract images for the first sample only.
        if pixel_values.ndim == 5:
            imgs = pixel_values[0]  # [N, C, H, W]
        else:
            images_per_sample = pixel_values.shape[0] // batch_size
            imgs = pixel_values[:images_per_sample]  # [N, C, H, W]
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
        imgs = (imgs * std + mean).clamp(0, 1).mul(255).byte()
        # (N, C, H, W) -> list of (H, W, C)
        return [img.permute(1, 2, 0).cpu().numpy() for img in imgs]

    def _denormalize_qwen_pixel_values(self, pixel_values, image_grid_thw, mean, std):
        """Reverse Qwen's patch flattening and normalization."""
        patch_size = self.vlm_processor.image_processor.patch_size
        temporal_patch_size = self.vlm_processor.image_processor.temporal_patch_size
        merge_size = self.vlm_processor.image_processor.merge_size
        channel = 3

        patches_per_image = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()

        frames = []
        offset = 0
        for i, (grid_t, grid_h, grid_w) in enumerate(image_grid_thw.tolist()):
            grid_t, grid_h, grid_w = int(grid_t), int(grid_h), int(grid_w)
            n_patches = int(patches_per_image[i])
            flat = pixel_values[offset : offset + n_patches]
            offset += n_patches

            patches = flat.reshape(
                grid_t,
                grid_h // merge_size,
                grid_w // merge_size,
                merge_size,
                merge_size,
                channel,
                temporal_patch_size,
                patch_size,
                patch_size,
            )
            patches = patches.permute(0, 6, 5, 1, 3, 7, 2, 4, 8)
            patches = patches.reshape(grid_t * temporal_patch_size, channel, grid_h * patch_size, grid_w * patch_size)

            m = mean.view(1, 3, 1, 1)
            s = std.view(1, 3, 1, 1)
            img = patches * s + m
            img = img.clamp(0, 1).mul(255).byte()
            img = img.permute(0, 2, 3, 1).cpu().numpy()
            for f in range(img.shape[0]):
                frames.append(img[f])

        return frames

    def add_action_and_proprioception_fields(self, batch, action_fields=None, proprioception_fields=None):
        # Pre-extract concatenated actions if action fields are provided
        if action_fields:
            action_data = []
            for key in action_fields:
                if key in batch["lowdim"]:
                    action_data.append(batch["lowdim"][key])
                else:
                    raise KeyError(f"Action field '{key}' missing from lowdim data")

            batch["actions"] = torch.cat(action_data, dim=-1)  # [B, T, D]

        if proprioception_fields:
            proprioception_data = []
            # `is None`, not `or`: 0 past steps is a valid setting. Treating it as unset would fall back
            # to the statistics' past steps and hand the policy the state one step into the future.
            num_past_steps = self.data_params.lowdim_past_timesteps
            if num_past_steps is None:
                num_past_steps = self.normalizer.lowdim_past_timesteps
            for key in proprioception_fields:
                proprioception_data.append(batch["lowdim"][key][:, : num_past_steps + 1])
            batch["proprioception"] = torch.cat(proprioception_data, dim=-1)

        # depth-lifted patches (data.point_fields): [B, images, patches, 5] in the order of the images (image_names:
        # every camera at the first image index, then at the next), the fifth number the image's time offset
        points = list(getattr(self.data_params, "point_fields", []) or [])
        pair = getattr(self.data_params, "pair_suffix", "")
        for suffix in ["", pair] if pair else [""]:
            if not points or (suffix and not all(k + suffix in batch["lowdim"] for k in points)):
                continue  # (a counterpart's patches only in a batch of pairs)
            per_camera = {}
            for key in points:
                camera = key.removeprefix("points_")
                if camera not in self.data_params.camera_names:
                    raise KeyError(f"point field {key}: no camera {camera} in {self.data_params.camera_names}")
                per_camera[camera] = batch["lowdim"][key + suffix]  # [B, image indices, patches * 4]
            parts = []
            for i, offset in enumerate(self.data_params.image_indices):
                for camera in self.data_params.camera_names:
                    p = per_camera[camera][:, i].reshape(per_camera[camera].shape[0], -1, 4).float()
                    parts.append(torch.cat([p, torch.full_like(p[..., :1], float(offset))], dim=-1))
            batch["patch_points" + suffix] = torch.stack(parts, dim=1)

        # a batch of counterfactual pairs (data.pair_suffix): the counterparts' actions and proprioception
        pair = getattr(self.data_params, "pair_suffix", "")
        if pair and action_fields and all(k + pair in batch["lowdim"] for k in action_fields):
            batch["actions" + pair] = torch.cat([batch["lowdim"][k + pair] for k in action_fields], dim=-1)
            if proprioception_fields:
                past = self.data_params.lowdim_past_timesteps
                if past is None:
                    past = self.normalizer.lowdim_past_timesteps
                batch["proprioception" + pair] = torch.cat(
                    [batch["lowdim"][k + pair][:, : past + 1] for k in proprioception_fields], dim=-1
                )

        return batch

    def process_inputs(self, batch, image_names, max_text_seq_len=None):
        """Tokenizes the text and converts the image to pixel_values
        Args:
            batch: Batch of samples to convert to tensors.
            image_names: Automatically generated from camera_names and image_indices in the data_params.

        With data.notes the text also carries notes (processor/notes.py): in training they come from each sample's
        metadata; a served policy passes batch["notes"], one (held note, current note or None) per sample, None
        meaning a prompt that ends where the current note is to be written (a third element gives the beginning of
        that note, which the prompt then ends after). In training the result also has note_labels, the tokens of the
        language-model loss.
        """
        batch_text, batch_images, batch_attention_mask_images = [], [], []
        notes_now = []
        # a training batch carries sample metadata; a served policy's does not (and is never paraphrased)
        training = "metadata" in batch and batch.get("notes") is None
        suffix = getattr(self.data_params, "twin_suffix", "")
        if training and suffix:  # the twin's images after the sample's own (model.twin_consistency_weight)
            twins = [f"{c}{suffix}_t{i}" for i in self.data_params.image_indices for c in self.data_params.camera_names]
            image_names = list(image_names) + twins
        pair = getattr(self.data_params, "pair_suffix", "")
        if training and pair:  # a counterpart's images after the sample's own, where it has one (data.pair_suffix)
            pairs = [f"{c}{pair}_t{i}" for i in self.data_params.image_indices for c in self.data_params.camera_names]
            image_names = list(image_names) + pairs
        for index, (sample_images, instruction) in enumerate(
            zip(batch["images"], batch["language_instruction"], strict=False)
        ):
            if image_names is None or len(image_names) == 0:
                image_names = list(sample_images.keys())
                logging.warning(
                    "WARNING: Using sample_images.keys() to detect camera names. No guarantee of consistent ordering."
                    f"Sample keys: {list(sample_images.keys())}"
                )
            if self.data_params.pad_missing_images:
                # Zero-pad missing camera images and create mask to mask out later on.
                sample_images = [sample_images.get(k, None) for k in image_names]
                zero_image_size = None
                for i in sample_images:
                    if i is not None:
                        zero_image_size = i.shape
                        break
                if self.data_params.mask_padded_images:
                    attention_mask_images = [1 if i is not None else 0 for i in sample_images]
                else:
                    # LBM1.0 does not mask padded images
                    attention_mask_images = [1 for i in sample_images]
                sample_images = [i if i is not None else np.zeros(zero_image_size) for i in sample_images]
            else:
                sample_images = [sample_images[k] for k in image_names if k in sample_images]
                attention_mask_images = [1 for i in sample_images]

            if training:
                instruction = paraphrase(
                    instruction,
                    getattr(self.data_params, "instruction_paraphrases", None),
                    getattr(self.data_params, "paraphrase_prob", 0.0),
                )
            if self.note_tokens is not None:
                prefix = None
                if batch.get("notes") is not None:  # (held, now) or (held, None, the beginning of the note to write)
                    held, now, *rest = batch["notes"][index]
                    prefix = rest[0] if rest else None
                else:
                    held, now = training_pair(batch["metadata"][index], self.data_params.note_interval)
                notes_now.append(now)
                instruction = self.note_tokens.text(len(sample_images), instruction, held, now, prefix=prefix)
            else:
                instruction = apply_chat_template(self.vlm_processor, len(sample_images), instruction)

            batch_text.append(instruction)
            if len(sample_images) > 0:
                batch_images.append(sample_images)
                batch_attention_mask_images.append(attention_mask_images)

        # If no images, set batch_images to None
        if len(batch_images) == 0:
            batch_images = None
            batch_attention_mask_images = None
        else:
            image_counts = [len(imgs) for imgs in batch_images]
            assert len(set(image_counts)) == 1, (
                f"All samples must have the same number of images, got {image_counts}. "
                f"Set data_params.pad_missing_images=True to pad missing camera images."
            )
            batch_attention_mask_images = torch.tensor(batch_attention_mask_images, dtype=torch.bool)  # [B, num_images]

        # Run processor on entire batch — start from its output so all VLM-specific
        # keys (pixel_values, input_ids, attention_mask, image_grid_thw, etc.) are
        # automatically carried forward without explicit per-key copying.
        processed_batch = self.vlm_processor(
            images=batch_images,
            text=batch_text,
            padding=True,
            truncation=max_text_seq_len is not None,
            max_length=max_text_seq_len,
            return_tensors="pt",
            **self.processor_kwargs,
        )

        # Copy over non-VLM fields from the original batch (past_mask, future_mask,
        # metadata, language_instruction, intrinsics, extrinsics, etc.)
        for key, value in batch.items():
            if key not in processed_batch:
                processed_batch[key] = value

        # Labels are for training only: a served policy's notes are passed in (batch["notes"]), and a note a model wrote
        # need not survive the check that its tokens line up.
        if (
            self.note_tokens is not None
            and batch.get("notes") is None
            and notes_now
            and all(n is not None for n in notes_now)
        ):
            processed_batch["note_labels"] = self.note_tokens.labels(
                processed_batch["input_ids"], processed_batch.get("attention_mask"), notes_now
            )

        processed_batch["attention_mask_images"] = batch_attention_mask_images
        processed_batch["camera_names"] = self.data_params.camera_names
        processed_batch["images"] = batch_images
        processed_batch["lowdim"] = {}
        for k in batch["lowdim"][0]:
            if isinstance(batch["lowdim"][0][k][0], str):
                continue
            values = [sample_lowdim[k] for sample_lowdim in batch["lowdim"]]
            processed_batch["lowdim"][k] = torch.stack([torch.as_tensor(v, dtype=torch.float32) for v in values])

        # Normalize each field individually
        if self.normalizer and self.data_params.normalization.enabled:
            anchor_timestep = self.data_params.lowdim_past_timesteps
            # Normalize each lowdim field
            pair = getattr(self.data_params, "pair_suffix", "")
            for field_name, tensor in processed_batch["lowdim"].items():
                # a counterpart's field (data.pair_suffix) is normalised with the statistics of the field it pairs
                stats_name = field_name.removesuffix(pair) if pair else field_name
                if isinstance(tensor, torch.Tensor) and stats_name in self.normalizer.include_fields:
                    processed_batch["lowdim"][field_name] = self.normalizer.normalize_tensor(
                        tensor, stats_name, anchor_timestep=anchor_timestep
                    )

        return processed_batch
