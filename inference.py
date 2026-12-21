import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image as PILImage
from transformers import AutoProcessor, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import StructuredOutputsParams


# InternVL3.5's thinking mode is switched on by this system prompt (model card,
# "Thinking Mode"; text copied verbatim from the OpenGVLab/InternVL3_5-8B README).
INTERNVL_R1_SYSTEM_PROMPT = """
You are an AI assistant that rigorously follows this response protocol:

1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section.
""".strip()


@dataclass
class Prompt:
    """One chat request: an image sequence, a system prompt, and optional
    trailing user text (e.g. a scene description appended after the images).
    """

    images: list[PILImage.Image]
    system_prompt: str
    user_text: str | None = None
    # Few-shot examples shown as earlier user/assistant turns before the
    # query: (frames, user_text, answer). Image mode only.
    examples: list[tuple[list[PILImage.Image], str | None, str]] = field(default_factory=list)

    @property
    def all_images(self) -> list[PILImage.Image]:
        """Every image in the request, in prompt order (examples first)."""
        return [img for frames, _, _ in self.examples for img in frames] + self.images

    def _example_turns(self) -> list[dict]:
        turns = []
        for frames, user_text, answer in self.examples:
            content = [{"type": "image", "image": img} for img in frames]
            if user_text:
                content.append({"type": "text", "text": user_text})
            turns.append({"role": "user", "content": content})
            turns.append({"role": "assistant", "content": answer})
        return turns

    def intern_messages(self, video: bool = False, system_override: str | None = None) -> list[dict]:
        """InternVL expects a plain string with <image>\n per image, or a single
        <video>\n in video mode (vLLM expands it to "Frame1: <img>...</img>...").

        Few-shot examples (image mode) become earlier user/assistant turns, each
        user turn holding its own <image>\n placeholders, in all_images order.

        system_override replaces the system prompt (InternVL3.5 thinking mode needs
        INTERNVL_R1_SYSTEM_PROMPT there); the task instruction then moves to the
        end of the query's user turn, after the images and the scene description.
        """
        assert not (video and self.examples), "few-shot examples are image mode only"
        placeholders = "<video>\n" if video else "<image>\n" * len(self.images)
        text = placeholders + (self.user_text or "")
        if system_override is not None:
            text = text + ("\n\n" if self.user_text else "") + self.system_prompt
        turns = []
        for frames, user_text, answer in self.examples:
            turns.append({"role": "user", "content": "<image>\n" * len(frames) + (user_text or "")})
            turns.append({"role": "assistant", "content": answer})
        return [
            {"role": "system", "content": system_override if system_override is not None else self.system_prompt},
            *turns,
            {"role": "user", "content": text},
        ]

    def video_messages(self) -> list[dict]:
        assert not self.examples, "few-shot examples are image mode only"
        # Video mode: a single <video> token instead of N <image> tokens.
        content: list[dict] = [{"type": "video"}]
        if self.user_text:
            content.append({"type": "text", "text": self.user_text})
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]

    def image_messages(self) -> list[dict]:
        content = [{"type": "image", "image": img} for img in self.images]
        if self.user_text:
            content.append({"type": "text", "text": self.user_text})
        return [
            {"role": "system", "content": self.system_prompt},
            *self._example_turns(),
            {"role": "user", "content": content},
        ]


def build_messages(
    prompt: Prompt, model_id: str, video_mode: bool = False, thinking_style: str | None = None
) -> list[dict]:
    """Pick the message format for `model_id`/`video_mode` and build it.

    Called once per Prompt, by the caller, before invoking Model.ask/ask_batch
    — so the family check lives in exactly one place instead of being copied
    into every calling script, without Model needing to own it either.
    """
    if "intern" in model_id.lower():
        override = INTERNVL_R1_SYSTEM_PROMPT if thinking_style == "internvl_r1" else None
        return prompt.intern_messages(video=video_mode, system_override=override)
    if video_mode:
        return prompt.video_messages()
    return prompt.image_messages()


def _strip_think(text: str) -> str:
    """Remove <think>...</think> block — no-op for non-thinking models."""
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", text, flags=re.IGNORECASE).strip()


def _extract_yesno(text: str) -> str:
    """Extract the last yes/no from text — for thinking models that reason before answering."""
    text = _strip_think(text)
    matches = list(re.finditer(r"\b(yes|no)\b", text, re.IGNORECASE))
    return matches[-1].group(1).lower() if matches else text.strip()


def _frames_to_numpy(images: list[PILImage.Image]) -> np.ndarray:
    # Stack into (n_frames, H, W, 3) — vllm treats this as one video clip,
    # not as multiple separate videos.
    return np.stack([np.array(img.convert("RGB")) for img in images], axis=0)


def _video_family(model_id: str) -> str:
    mid = model_id.lower()
    if "qwen3-vl" in mid:
        return "qwen3"
    if "qwen2.5-vl" in mid:
        return "qwen2_5"
    if "intern" in mid:
        return "internvl"
    if "gemma" in mid:
        return "gemma"
    raise ValueError(f"video mode not supported for {model_id!r}")


def _encode_video(
    processor,
    messages: list[dict],
    images: list[PILImage.Image],
    model_id: str,
    duplicate_frames: bool = False,
) -> dict:
    """Pass the frames as one video clip, so each model uses its native video
    path instead of treating frames as independent images. Every family gets
    one second per original frame (timestamps 0,1,2,...).

    duplicate_frames (Qwen only): Qwen's video encoder merges every 2
    consecutive frames into one temporal patch (temporal_patch_size=2), so
    adjacent frames share tokens. Repeating each frame twice makes every
    temporal patch hold exactly one original frame, at 2x the visual tokens.
    """
    family = _video_family(model_id)
    if duplicate_frames and family not in ("qwen3", "qwen2_5"):
        raise ValueError(f"duplicate_frames only applies to Qwen models, got {model_id!r}")

    frames = _frames_to_numpy(images)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    n = len(images)
    if duplicate_frames:
        frames = np.repeat(frames, 2, axis=0)

    if family == "internvl":
        # One 448x448 tile per frame (vLLM forces max_num=1 for video), labelled
        # "Frame1: ...", "Frame2: ..."; no timestamps, no metadata needed.
        return {"prompt": text, "multi_modal_data": {"video": frames}}

    if family == "qwen2_5":
        # No metadata; time enters MRoPE via second_per_grid_ts =
        # temporal_patch_size / fps. With duplicated frames, fps=2 gives
        # 1 s per temporal patch = 1 s per original frame. Without
        # duplication, fps=1 means 1 s per frame and 2 s per merged pair.
        fps = 2.0 if duplicate_frames else 1.0
        return {
            "prompt": text,
            "multi_modal_data": {"video": frames},
            "mm_processor_kwargs": {"fps": fps},
        }

    # Qwen3-VL and Gemma-4 need a (frames_array, metadata_dict) tuple
    # (video_needs_metadata=True). Timestamps = frames_indices / fps:
    #  - Qwen3-VL averages the indices inside each temporal patch, so the
    #    repeated indices [0,0,1,1,...] give one timestamp per original frame.
    #  - Gemma-4 prints each frame's timestamp as mm:ss; without fps it
    #    defaults to 24 and every frame would read "00:00".
    indices = [i for i in range(n) for _ in range(2)] if duplicate_frames else list(range(n))
    video_metadata = {
        "fps": 1.0,
        "duration": float(n),
        "total_num_frames": len(frames),
        "frames_indices": indices,
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    return {"prompt": text, "multi_modal_data": {"video": (frames, video_metadata)}}


def _encode_default(
    processor, messages: list[dict], images: list[PILImage.Image],
    chat_template_kwargs: dict | None = None,
) -> dict:
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **(chat_template_kwargs or {})
    )
    return {"prompt": text, "multi_modal_data": {"image": images}}


class Model:
    """Thin vLLM wrapper. Takes already-built chat messages (see
    build_messages()) plus the raw images, and runs constrained — or, for
    thinking models, free-form — generation.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        max_images: int = 16,
        tensor_parallel_size: int = 1,
        video_mode: bool = False,
        max_model_len: int | None = None,
        thinking: bool = False,
        enforce_eager: bool = False,
        lora_path: str | None = None,
        lora_rank: int = 16,
        multi_lora: bool = False,
        duplicate_frames: bool = False,
        thinking_budget: int | None = None,
        thinking_style: str | None = None,
        mm_processor_kwargs: dict | None = None,
        hf_overrides: dict | None = None,
    ):
        # Thinking models must generate freely — constrained sampling blocks <think>.
        self._thinking = thinking
        # How thinking is switched on and delimited (see THINKING_STYLES):
        #   qwen3        separate *-Thinking checkpoint, <think>...</think> (default)
        #   gemma        enable_thinking=True in the chat template, <|channel>thought...<channel|>
        #   internvl_r1  INTERNVL_R1_SYSTEM_PROMPT (set via build_messages), <think>...</think>
        if thinking_style is None and thinking:
            thinking_style = "qwen3"
        if thinking_style is not None and thinking_style not in self.THINKING_STYLES:
            raise ValueError(f"unknown thinking_style {thinking_style!r}")
        if thinking_style is not None and not thinking:
            raise ValueError("thinking_style requires thinking=True")
        self.thinking_style = thinking_style
        self._chat_template_kwargs = {"enable_thinking": True} if thinking_style == "gemma" else {}
        # With a budget, thinking runs in two passes (see _ask_batch_budgeted):
        # reasoning capped at `thinking_budget` tokens, then a constrained answer.
        if thinking_budget is not None and not thinking:
            raise ValueError("thinking_budget requires thinking=True")
        self._thinking_budget = thinking_budget
        # Per-request (reasoning_tokens, hit_budget) of the last ask_batch call.
        self.last_thinking_stats: list[tuple[int, bool]] = []
        self._video_mode = video_mode
        self._model_id = model_id
        if duplicate_frames and not video_mode:
            raise ValueError("duplicate_frames requires video_mode")
        self._duplicate_frames = duplicate_frames

        self._next_lora_id = 1
        self._lora_request = (
            self._make_lora_request(lora_path) if lora_path is not None else None
        )

        self.llm = LLM(
            model=model_id,
            tensor_parallel_size=tensor_parallel_size,
            limit_mm_per_prompt=self._mm_limits(max_images, video_mode),
            # Some models (InternVL) ship custom code in their HF repo
            # and refuse to load without this flag.
            trust_remote_code=True,
            **({"mm_processor_kwargs": mm_processor_kwargs} if mm_processor_kwargs else {}),
            # Overrides of the HF model config, e.g. InternVL {"max_dynamic_patch": 3}: fewer
            # tiles per image, so the 24 images of a 2-shot prompt fit the context. (Not via
            # mm_processor_kwargs: vLLM 0.19.1 also passes those to InternVLVideoProcessor,
            # which rejects max_dynamic_patch.)
            **({"hf_overrides": hf_overrides} if hf_overrides else {}),
            **self._llm_kwargs(
                video_mode,
                max_model_len,
                enforce_eager,
                lora_path,
                lora_rank,
                multi_lora,
            ),
        )
        self.processor = self._load_processor(model_id)

    @classmethod
    def from_config(cls, model_cfg: dict) -> "Model":
        """Build from a config/models/<name>.yaml dict (as returned by config.load)."""
        return cls(
            model_cfg["path"],
            tensor_parallel_size=model_cfg.get("tensor_parallel_size", 1),
            video_mode=model_cfg.get("video_mode", False),
            max_model_len=model_cfg.get("max_model_len"),
            thinking=model_cfg.get("thinking", False),
            enforce_eager=model_cfg.get("enforce_eager", False),
            lora_path=model_cfg.get("lora_path"),
            lora_rank=model_cfg.get("lora_rank", 16),
            duplicate_frames=model_cfg.get("duplicate_frames", False),
            thinking_budget=model_cfg.get("thinking_budget"),
            thinking_style=model_cfg.get("thinking_style"),
            mm_processor_kwargs=model_cfg.get("mm_processor_kwargs"),
            hf_overrides=model_cfg.get("hf_overrides"),
        )

    # -- construction helpers --------------------------------------------------

    @staticmethod
    def _mm_limits(max_images: int, video_mode: bool) -> dict:
        if video_mode:
            return {"image": 0, "video": 1, "audio": 0}
        return {"image": max_images, "video": 0, "audio": 0}

    @staticmethod
    def _llm_kwargs(
        video_mode: bool,
        max_model_len: int | None,
        enforce_eager: bool,
        lora_path: str | None,
        lora_rank: int,
        multi_lora: bool,
    ) -> dict:
        kwargs = {}
        if video_mode and max_model_len is None:
            # Video mode uses a 262K default context that exceeds available KV cache.
            kwargs["max_model_len"] = 32768
        elif max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        if enforce_eager:
            kwargs["enforce_eager"] = True
        # multi_lora=True enables the vLLM LoRA runtime without pinning a single
        # adapter, so ask_batch(..., lora_path=...) can swap adapters per call
        # against one running model instead of reloading the base model per checkpoint.
        if lora_path is not None or multi_lora:
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = lora_rank
        # Host-specific attention backends, e.g. on Blackwell (sm_120) hosts whose
        # driver (CUDA 12.8) cannot JIT vLLM's flash-attn PTX:
        #   TIMECATCH_MM_ENCODER_ATTN_BACKEND=TORCH_SDPA TIMECATCH_ATTN_BACKEND=TRITON_ATTN
        if os.environ.get("TIMECATCH_MM_ENCODER_ATTN_BACKEND"):
            kwargs["mm_encoder_attn_backend"] = os.environ["TIMECATCH_MM_ENCODER_ATTN_BACKEND"]
        if os.environ.get("TIMECATCH_ATTN_BACKEND"):
            kwargs["attention_backend"] = os.environ["TIMECATCH_ATTN_BACKEND"]
        return kwargs

    def _make_lora_request(self, lora_path: str) -> LoRARequest:
        request = LoRARequest("adapter", self._next_lora_id, lora_path)
        self._next_lora_id += 1
        return request

    @staticmethod
    def _load_processor(model_id: str):
        try:
            return AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        except AttributeError:
            # InternVL3.5 uses Qwen2TokenizerFast which lacks start_image_token
            # expected by InternVLProcessor. The tokenizer alone is sufficient since
            # vLLM handles image processing internally.
            return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # -- public API ---------------------------------------------------------------

    def ask(
        self,
        messages: list[dict],
        images: list[PILImage.Image],
        pattern: str | None = None,
        lora_path: str | None = None,
    ) -> str:
        return self.ask_batch(
            [(messages, images)], pattern=pattern, lora_path=lora_path
        )[0]

    def ask_batch(
        self,
        requests: list[tuple[list[dict], list[PILImage.Image]]],
        pattern: str | list[str] | None = None,
        lora_path: str | None = None,
    ) -> list[str]:
        # pattern: one regex for every request, or a list with one per request
        # (build them with the helpers in decoding.py).
        patterns = pattern if isinstance(pattern, list) else [pattern] * len(requests)
        if len(patterns) != len(requests):
            raise ValueError(f"got {len(patterns)} patterns for {len(requests)} requests")
        lora_request = self._resolve_lora(lora_path)
        sampling_params = [self._sampling_params(p) for p in patterns]
        inputs = []
        for messages, images in requests:
            if self._video_mode:
                inputs.append(
                    _encode_video(
                        self.processor, messages, images,
                        self._model_id, self._duplicate_frames,
                    )
                )
            else:
                inputs.append(_encode_default(self.processor, messages, images, self._chat_template_kwargs))
        if self._thinking and self._thinking_budget is not None:
            return self._ask_batch_budgeted(inputs, patterns, lora_request)
        outputs = self.llm.generate(
            inputs, sampling_params=sampling_params, lora_request=lora_request
        )
        postprocess = _extract_yesno if self._thinking else _strip_think
        return [postprocess(out.outputs[0].text) for out in outputs]

    # open: what the model writes to start reasoning (None: the chat template
    # already opened it, as Qwen3-Thinking's does); close/suffix: how reasoning
    # ends and what is appended before the constrained answer; special: whether
    # the delimiters are special tokens (dropped from vLLM text by default).
    THINKING_STYLES = {
        "qwen3": {"open": None, "marker": None, "close": "</think>", "suffix": "</think>\n\n", "special": False},
        "internvl_r1": {"open": "<think>", "marker": "<think>", "close": "</think>", "suffix": "</think>\n\n", "special": False},
        "gemma": {"open": "<|channel>thought\n", "marker": "<|channel>", "close": "<channel|>", "suffix": "<channel|>", "special": True},
    }

    # Qwen's suggested wording for cutting a thinking model's reasoning short.
    _EARLY_EXIT = (
        "\n\nConsidering the limited time, I have to give the solution "
        "based on the thinking directly now.\n"
    )

    def _ask_batch_budgeted(
        self,
        inputs: list[dict],
        patterns: "Sequence[str | None]",
        lora_request: LoRARequest | None,
    ) -> list[str]:
        """Budget-forced thinking.

        Pass 1 generates reasoning, stopping at </think> or after
        `thinking_budget` tokens. Pass 2 appends the reasoning (plus an early-exit
        sentence if the budget was hit) and a closing </think>, then decodes the
        answer under the same constraint as non-thinking runs, so every request
        gets a well-formed answer and none is read out of truncated reasoning.
        """
        style = self.THINKING_STYLES[self.thinking_style]
        if style["special"]:
            # Gemma's channel delimiters are special tokens: vLLM drops them from
            # the text by default, so stop on the token id and keep them in the text.
            tok = getattr(self.processor, "tokenizer", self.processor)
            think_params = SamplingParams(
                max_tokens=self._thinking_budget,
                stop_token_ids=[tok.convert_tokens_to_ids(style["close"])],
                skip_special_tokens=False,
            )
        else:
            think_params = SamplingParams(
                max_tokens=self._thinking_budget, stop=[style["close"]]
            )
        first = self.llm.generate(
            inputs, sampling_params=think_params, lora_request=lora_request
        )
        second_inputs, stats = [], []
        for inp, out in zip(inputs, first):
            o = out.outputs[0]
            hit_budget = o.finish_reason == "length"
            stats.append((len(o.token_ids), hit_budget))
            text = o.text.removesuffix(style["close"])
            if style["marker"] is not None and style["marker"] not in text:
                # The model answered without opening a thinking block: drop that
                # free-form answer and ask again after an empty block.
                text = style["open"]
            suffix = (self._EARLY_EXIT if hit_budget else "") + style["suffix"]
            second_inputs.append({**inp, "prompt": inp["prompt"] + text + suffix})
        self.last_thinking_stats = stats
        answer_params = [
            SamplingParams(
                max_tokens=16,
                structured_outputs=StructuredOutputsParams(regex=p),
            )
            if p
            else SamplingParams(max_tokens=16)
            for p in patterns
        ]
        second = self.llm.generate(
            second_inputs, sampling_params=answer_params, lora_request=lora_request
        )
        return [out.outputs[0].text.strip() for out in second]

    def _resolve_lora(self, lora_path: str | None) -> LoRARequest | None:
        # Per-call override — lets one running model (built with multi_lora=True)
        # swap adapters between calls instead of reloading per checkpoint.
        if lora_path is None:
            return self._lora_request
        request = LoRARequest(
            f"adapter-{self._next_lora_id}", self._next_lora_id, lora_path
        )
        self._next_lora_id += 1
        return request

    def _sampling_params(self, pattern: str | None) -> SamplingParams:
        # Thinking models generate freely — constrained sampling blocks reasoning.
        # Use a high max_tokens budget so the model can finish its chain-of-thought.
        if self._thinking:
            return SamplingParams(max_tokens=4096)
        if pattern:
            return SamplingParams(
                structured_outputs=StructuredOutputsParams(regex=pattern)
            )
        return self.llm.get_default_sampling_params()
