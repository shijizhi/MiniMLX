"""MiniMLX provider for Glimmer image and native temporal video inputs."""

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..media import decode_video_frames, image_input, video_input
from ..types import Acceleration, ComponentKind
from .mlx_lm_vision import MLXLMVisionAdapter


class MuseGlimmerAdapter(MLXLMVisionAdapter):
    name = "muse-glimmer-mlx-lm"

    @staticmethod
    def can_load(descriptor):
        return (
            descriptor.model_type == "muse_glimmer"
            and descriptor.architecture == "MuseGlimmerForConditionalGeneration"
            and any(part.kind is ComponentKind.VISION_ENCODER and part.present
                    for part in descriptor.components)
        )

    def load(self, descriptor, plan=None):
        from mlx_lm.utils import load_model, load_tokenizer

        from ..muse_glimmer.model import model_classes

        root = Path(descriptor.model_dir)
        try:
            self.model, config = load_model(root, get_model_classes=model_classes)
            self.tokenizer = load_tokenizer(root, eos_token_ids=config.get("eos_token_id"))
            if plan is not None and Acceleration.DFLASH in plan.accelerations:
                from ..dflash2_model import load_draft
                from ..muse_glimmer.dflash import bind_draft

                draft_path = plan.acceleration_components[Acceleration.DFLASH]
                self._dflash_draft_model = load_draft(draft_path)
                bind_draft(self.model, self._dflash_draft_model)
            processor_path = root / "processor_config.json"
            self.processor = json.loads(processor_path.read_text()) if processor_path.is_file() else {}
            for kind, filename in (("image", "preprocessor_config.json"), ("video", "video_preprocessor_config.json")):
                path = root / filename
                if path.is_file():
                    self.processor.setdefault(f"{kind}_processor", json.loads(path.read_text()))
            self.descriptor = descriptor
        except Exception:
            self.unload()
            raise
        return self

    def _prepare_image_request(self, messages, image_parts, context_tokens,
                               max_context_tokens, video_parts, chat_template_kwargs):
        import mlx.core as mx
        from PIL import Image

        from ..muse_glimmer.processing import expand_media, patchify

        options = dict(chat_template_kwargs or {}, tokenize=False, add_generation_prompt=True)
        prompt = self.tokenizer.apply_chat_template(messages, **options)
        vision = self.model.vision
        media = {}
        digest = hashlib.sha256(str(self.descriptor.model_dir).encode())
        with ExitStack() as resources:
            images = []
            for part in image_parts:
                source = image_input(part)
                if isinstance(source, str):
                    if source.startswith(("http://", "https://")):
                        source = resources.enter_context(self._read_remote_image(source))
                    source = resources.enter_context(Image.open(source))
                else:
                    resources.callback(source.close)
                images.append([resources.enter_context(source.convert("RGB"))])
            videos = []
            timestamps = []
            video_config = self.processor.get("video_processor", {})
            for part in video_parts or ():
                source, metadata, cleanup = video_input(part)
                if cleanup:
                    resources.callback(Path(cleanup).unlink, missing_ok=True)
                frames, metadata = decode_video_frames(
                    source, metadata,
                    target_fps=float(video_config.get("fps", 2)),
                    max_frames=int(os.environ.get("MINIMLX_MAX_VIDEO_FRAMES", "64")),
                )
                videos.append(frames)
                timestamps.append(
                    [frame.timestamp_seconds for frame in part.frames][::vision.patch_temporal]
                    if part.frames is not None
                    else [index / metadata["fps"] for index in
                          metadata["frames_indices"][::vision.patch_temporal]]
                )

            for kind, clips, marker in (("image", images, "<|patch|>"), ("video", videos, "<|video|>")):
                settings = self.processor.get(f"{kind}_processor", {})
                patches = []
                grids = []
                replacements = []
                compression = vision.video_compression_ratio if kind == "video" else 1
                for index, frames in enumerate(clips):
                    pixels, grid = patchify(frames, vision, settings, kind)
                    patches.append(pixels)
                    grids.append(grid)
                    digest.update(repr((kind, grid)).encode())
                    digest.update(pixels.tobytes())
                    per_group = marker * (grid[1] * grid[2] // (vision.merge_size**2 * compression))
                    if kind == "image":
                        replacements.append("<|image_start|>" + per_group + "<|image_end|>")
                    else:
                        groups = [f"Time: {time:.1f}s" + per_group for time in timestamps[index]]
                        replacements.append("<|vid_start|>" + "<|vid_frame_separator|>".join(groups) + "<|vid_end|>")
                prompt = expand_media(prompt, marker, replacements)
                if patches:
                    media[kind] = (np.concatenate(patches), grids)

        tokens = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        embeddings = self.model.embed_media(tokens, media)
        mx.eval(embeddings)
        for limit in (context_tokens, max_context_tokens):
            if limit is not None:
                if limit <= 0:
                    raise ValueError("context limits must be positive")
                tokens = tokens[-limit:]
                embeddings = embeddings[-limit:]
        return tokens, embeddings, digest.hexdigest()
