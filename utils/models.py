"""Load chat/instruct models and tokenizers for embedding extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download

# SentencePiece.LoadFromFile expects str; HuggingFace cache often gives Path → TypeError. Patch once at import.
def _patch_sentencepiece_path():
    try:
        import sentencepiece as _sp
        _LoadFromFile = _sp.SentencePieceProcessor.LoadFromFile
        def _LoadFromFile_str(self, arg):
            return _LoadFromFile(self, str(arg) if not isinstance(arg, str) else arg)
        _sp.SentencePieceProcessor.LoadFromFile = _LoadFromFile_str
    except Exception:
        pass
_patch_sentencepiece_path()


def _ministral_tokenizer_from_hub(model_id: str, hf_token: str | None) -> Any:
    """
    Build the Ministral-3 tokenizer wrapper (MistralCommonBackend or mistral_common).
    Shared by load_model_and_tokenizer and load_tokenizer_only.
    """
    try:
        from transformers import MistralCommonBackend

        _backend = MistralCommonBackend.from_pretrained(model_id, token=hf_token)
        _use_mistral_common_api = False
    except ImportError:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        _backend = MistralTokenizer.from_hf_hub(model_id, token=hf_token)
        _use_mistral_common_api = True

    pad_id = getattr(_backend, "pad_token_id", None)
    if pad_id is None:
        pad_id = (
            getattr(_backend, "eos_token_id", None)
            or getattr(getattr(_backend, "instruct_tokenizer", None), "token_id_eos", None)
            or 0
        )
    return _MinistralTokenizerWrapper(
        _backend, pad_id,
        use_chat_completion_api=_use_mistral_common_api,
        model_id=model_id,
        hf_token=hf_token,
    )


def load_tokenizer_only(model_id: str, hf_token: str | None = None) -> Any:
    """
    Load only the tokenizer, using the same special cases as ``load_model_and_tokenizer``.

    Use for tokenization fertility and other tasks that do not need weights.
    Ministral-3 models require this path; ``AutoTokenizer.from_pretrained`` fails with
    TokenizersBackend errors on some transformers versions.
    """
    use_remote_code = model_id.startswith("inceptionai/jais-")

    if "gemma-3" in model_id:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        tokenizer = getattr(processor, "tokenizer", processor)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    if "Ministral-3" in model_id or "mistralai/Ministral" in model_id:
        return _ministral_tokenizer_from_hub(model_id, hf_token)

    use_fast = (
        "meta-llama" in model_id
        or "Llama" in model_id
        or "AceGPT" in model_id
        or "FreedomIntelligence" in model_id
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=hf_token,
            use_fast=use_fast,
            trust_remote_code=use_remote_code,
        )
    except TypeError as e:
        if "not a string" in str(e) or "LoadFromFile" in str(e):
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                token=hf_token,
                use_fast=True,
                trust_remote_code=use_remote_code,
            )
        else:
            raise
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_and_tokenizer(
    model_id: str,
    hf_token: str | None = None,
) -> tuple[Any, Any, str]:
    """
    Load model and tokenizer for the given model_id.
    Returns (model, tokenizer, effective_model_id).
    effective_model_id may differ from model_id when falling back to Base (e.g. Ministral FP8 -> Base).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_remote_code = model_id.startswith("inceptionai/jais-")

    if "gemma-3" in model_id:
        return _load_gemma3(model_id, hf_token)

    if "Ministral-3" in model_id or "mistralai/Ministral" in model_id:
        return _load_ministral3(model_id, hf_token)

    # use_fast=True for Llama/AceGPT avoids SentencePiece "TypeError: not a string" (Path vs str in cache).
    # use_fast=False for others (e.g. ALLaM) to avoid TikToken conversion errors.
    use_fast = "meta-llama" in model_id or "Llama" in model_id or "AceGPT" in model_id or "FreedomIntelligence" in model_id
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=hf_token,
            use_fast=use_fast,
            trust_remote_code=use_remote_code,
        )
    except TypeError as e:
        if "not a string" in str(e) or "LoadFromFile" in str(e):
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                token=hf_token,
                use_fast=True,
                trust_remote_code=use_remote_code,
            )
        else:
            raise
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
        trust_remote_code=use_remote_code,
        attn_implementation="eager",
    )
    model.eval()
    return model, tokenizer, model_id


def _load_gemma3(model_id: str, hf_token: str | None) -> tuple[Any, Any, str]:
    from transformers import Gemma3ForConditionalGeneration, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
        attn_implementation="eager",
    )
    model.eval()
    return model, tokenizer, model_id


def _load_ministral3(model_id: str, hf_token: str | None) -> tuple[Any, Any, str]:
    from transformers import (
        Mistral3ForConditionalGeneration,
        Mistral3Config,
        FineGrainedFP8Config,
    )

    with open(hf_hub_download(model_id, "config.json", token=hf_token)) as f:
        _config_dict = json.load(f)
    if (
        "text_config" in _config_dict
        and isinstance(_config_dict["text_config"], dict)
        and _config_dict["text_config"].get("model_type") == "ministral3"
    ):
        _config_dict["text_config"]["model_type"] = "mistral"
    _config_dict.pop("quantization_config", None)
    _mistral3_config = Mistral3Config.from_dict(_config_dict)

    tokenizer = _ministral_tokenizer_from_hub(model_id, hf_token)

    try:
        model = Mistral3ForConditionalGeneration.from_pretrained(
            model_id,
            config=_mistral3_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
            quantization_config=FineGrainedFP8Config(dequantize=True),
            attn_implementation="eager",
        )
        effective_id = model_id
    except (ValueError, OSError) as e:
        # Instruct is FP8-only; fall back to Base (BF16) when FP8 unsupported or load fails
        err_msg = str(e).lower()
        if (
            "compute capability" in err_msg
            or "only supported on gpus" in err_msg
            or "can't load" in err_msg
            or "pytorch_model.bin" in err_msg
        ):
            if "14B" in model_id:
                _base_id = "mistralai/Ministral-3-14B-Base-2512"
            elif "8B" in model_id:
                _base_id = "mistralai/Ministral-3-8B-Base-2512"
            else:
                _base_id = "mistralai/Ministral-3-3B-Base-2512"
            print(f"FP8 load failed ({e}). Loading BF16 Base: {_base_id}")
            with open(hf_hub_download(_base_id, "config.json", token=hf_token)) as _f:
                _base_cfg = json.load(_f)
            if (
                "text_config" in _base_cfg
                and isinstance(_base_cfg["text_config"], dict)
                and _base_cfg["text_config"].get("model_type") == "ministral3"
            ):
                _base_cfg["text_config"]["model_type"] = "mistral"
            _base_cfg.pop("quantization_config", None)
            _mistral3_config = Mistral3Config.from_dict(_base_cfg)
            model = Mistral3ForConditionalGeneration.from_pretrained(
                _base_id,
                config=_mistral3_config,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                token=hf_token,
                attn_implementation="eager",
            )
            effective_id = _base_id
        else:
            raise

    model.eval()
    return model, tokenizer, effective_id


class _MinistralTokenizerWrapper:
    """Wrapper so Ministral tokenizer behaves like HF tokenizer(batch_texts, ...) -> input_ids, attention_mask."""

    def __init__(
        self,
        backend: Any,
        pad_token_id: int,
        use_chat_completion_api: bool = False,
        model_id: str | None = None,
        hf_token: str | None = None,
    ):
        self.backend = backend
        self.pad_token_id = pad_token_id
        self.eos_token_id = pad_token_id  # Ministral uses eos token as pad
        self.use_chat_completion_api = use_chat_completion_api
        self._model_id = model_id
        self._hf_token = hf_token
        # HF-compatible string attributes; no string form is available from mistral_common,
        # but their presence prevents AttributeError in standard training setup patterns.
        self.pad_token: str | None = None
        self.eos_token: str | None = None

    def save_pretrained(self, save_directory: str | Path, **kwargs: Any) -> None:
        """Save the tokenizer files so they can be reloaded alongside a saved adapter."""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # MistralCommonBackend (transformers ≥ 4.46) exposes save_pretrained directly.
        if hasattr(self.backend, "save_pretrained"):
            self.backend.save_pretrained(str(save_directory), **kwargs)
            return

        # mistral_common path: download only the tokenizer files from the hub into save_directory.
        if self._model_id is None:
            raise RuntimeError(
                "_MinistralTokenizerWrapper.save_pretrained: model_id is not set. "
                "Re-load the tokenizer via load_model_and_tokenizer or load_tokenizer_only."
            )
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=self._model_id,
            token=self._hf_token,
            local_dir=str(save_directory),
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.gguf", "original/"],
        )

    def __call__(
        self,
        batch_texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        from torch.nn.utils.rnn import pad_sequence
        if self.use_chat_completion_api:
            from mistral_common.protocol.instruct.messages import UserMessage
            from mistral_common.protocol.instruct.request import ChatCompletionRequest

        input_ids_list = []
        for text in batch_texts:
            if self.use_chat_completion_api:
                req = ChatCompletionRequest(messages=[UserMessage(role="user", content=text)])
                token_ids = self.backend.encode_chat_completion(req).tokens
                if truncation and len(token_ids) > max_length:
                    token_ids = token_ids[:max_length]
                ids = torch.tensor(token_ids, dtype=torch.long)
            else:
                messages = [{"role": "user", "content": text}]
                out = self.backend.apply_chat_template(
                    messages,
                    return_tensors="pt",
                    return_dict=True,
                    truncation=truncation,
                    max_length=max_length,
                )
                ids = out["input_ids"].squeeze(0)
            input_ids_list.append(ids)
        input_ids = pad_sequence(
            input_ids_list, batch_first=True, padding_value=self.pad_token_id
        )
        attention_mask = (input_ids != self.pad_token_id).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def decode(
        self,
        token_ids: list[int] | torch.Tensor,
        skip_special_tokens: bool = True,
        **kwargs: Any,
    ) -> str:
        """Decode token ids to text (for heatmap labels, etc.)."""
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if not token_ids:
            return ""
        if isinstance(token_ids[0], (list, tuple)):
            return self.decode(token_ids[0], skip_special_tokens=skip_special_tokens, **kwargs)
        ids = list(token_ids)
        # Backend.decode: mistral_common uses decode(tokens, special_token_policy=...); HF uses decode(ids, skip_special_tokens=...)
        if hasattr(self.backend, "decode"):
            try:
                return self.backend.decode(ids, skip_special_tokens=skip_special_tokens, **kwargs)
            except TypeError:
                try:
                    return self.backend.decode(ids)
                except Exception:
                    pass
        # mistral_common: InstructTokenizer.decode or raw tokenizer id_to_piece
        it = getattr(self.backend, "instruct_tokenizer", None)
        if it is not None:
            if hasattr(it, "decode"):
                try:
                    return it.decode(ids)
                except Exception:
                    pass
            tok = getattr(it, "tokenizer", it)
            if hasattr(tok, "id_to_piece"):
                return "".join(tok.id_to_piece(i) for i in ids)
        return " ".join(str(i) for i in ids)
