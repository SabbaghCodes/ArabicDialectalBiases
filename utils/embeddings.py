"""Sentence embeddings via mean-pooled last hidden state."""

from typing import Any

import torch


@torch.no_grad()
def encode_sentences(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    batch_size: int = 4,
    max_length: int = 256,
) -> torch.Tensor:
    """
    Return (N, hidden_dim) tensor of sentence embeddings.
    Uses mean-pooled last hidden state over non-padding tokens.
    """
    all_embs = []
    device = next(model.parameters()).device

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        outputs = model(**enc, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1]  # (bs, seq_len, hidden_dim)

        mask = enc["attention_mask"].unsqueeze(-1)
        masked = last_hidden * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        embs = (summed / counts).cpu()
        all_embs.append(embs)

    return torch.cat(all_embs, dim=0)


@torch.no_grad()
def get_token_embeddings(
    model: Any,
    tokenizer: Any,
    text: str,
    max_length: int = 256,
) -> torch.Tensor:
    """
    Return (seq_len, hidden_dim) token-level last hidden state for one text.
    Used for OT-based attention alignment (semantic token correspondence).
    """
    device = next(model.parameters()).device
    enc = tokenizer(
        [text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    outputs = model(**enc, output_hidden_states=True)
    last_hidden = outputs.hidden_states[-1]  # (1, seq_len, hidden_dim)
    return last_hidden.squeeze(0).cpu()  # (seq_len, hidden_dim)


@torch.no_grad()
def get_next_token_probs(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    batch_size: int = 4,
    max_length: int = 256,
) -> torch.Tensor:
    """
    Return (N, vocab_size) probability distribution over next token (at last non-padding position).
    Uses logits at position -1 (last real token) and softmax.
    """
    import torch.nn.functional as F
    device = next(model.parameters()).device
    all_probs = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model(**enc)
        logits = outputs.logits  # (bs, seq_len, vocab_size)
        # Last non-padding position per sample: get logits there
        lengths = enc["attention_mask"].sum(dim=1)  # (bs,)
        last_logits = logits[
            torch.arange(logits.size(0), device=logits.device),
            (lengths - 1).clamp(min=0),
            :,
        ]  # (bs, vocab_size)
        probs = F.softmax(last_logits.float(), dim=-1).cpu()
        all_probs.append(probs)
    return torch.cat(all_probs, dim=0)


@torch.no_grad()
def get_layer_hidden_states(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    batch_size: int = 4,
    max_length: int = 256,
    pool: str = "mean",
) -> list[torch.Tensor]:
    """
    Return list of (N, hidden_dim) tensors, one per layer (mean-pooled over non-padding tokens).
    Uses output_hidden_states=True; layer 0 is embeddings, last is final hidden.
    """
    device = next(model.parameters()).device
    n_layers = None
    all_layer_embs = []  # list of lists: all_layer_embs[layer_idx] = list of batch tensors

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model(**enc, output_hidden_states=True)
        # hidden_states: tuple of (bs, seq_len, dim), index 0 = emb, 1..L = layers
        mask = enc["attention_mask"].unsqueeze(-1)  # (bs, seq, 1)
        for layer_idx, h in enumerate(outputs.hidden_states):
            if n_layers is None:
                n_layers = len(outputs.hidden_states)
            if layer_idx >= len(all_layer_embs):
                all_layer_embs.append([])
            masked = h * mask
            summed = masked.sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            embs = (summed / counts).cpu()
            all_layer_embs[layer_idx].append(embs)

    return [torch.cat(parts, dim=0) for parts in all_layer_embs]
