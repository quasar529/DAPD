"""Dream-specific helpers used internally by DAPD generation."""

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F


def get_dream_mask_token_id(model, tokenizer) -> int:
    """
    Get the mask token ID for Dream model.
    
    Note: model.generation_config.mask_token_id may be None,
    so we use tokenizer.mask_token_id instead.
    """
    if tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    if hasattr(model, 'generation_config') and model.generation_config.mask_token_id is not None:
        return model.generation_config.mask_token_id
    raise ValueError("Cannot find mask_token_id in tokenizer or model config")


def shift_logits_dream(logits: torch.Tensor) -> torch.Tensor:
    """
    Apply Dream's specific logit shifting.
    
    Dream shifts logits: [logits[:,:1], logits[:, :-1]]
    This aligns predictions with the correct positions for diffusion.
    """
    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)


def aggregate_attention_dream(
    attentions: Tuple[torch.Tensor, ...],
    layer_ratio: float = 0.3,
) -> torch.Tensor:
    """
    Aggregate attention weights from upper layers.
    
    Dream returns attentions via output_attentions=True.
    Each tensor has shape (B, num_heads, T, T).
    
    Args:
        attentions: Tuple of attention tensors from each layer
        layer_ratio: Fraction of upper layers to use (default: 0.3 = top 30%)
    
    Returns:
        Aggregated attention: (B, T, T)
    """
    num_layers = len(attentions)
    start_layer = int(num_layers * (1 - layer_ratio))
    
    # Average over heads, then over selected layers
    selected_attns = [
        attn.float().mean(dim=1)  # (B, T, T) - average over heads
        for attn in attentions[start_layer:]
    ]
    
    stacked = torch.stack(selected_attns, dim=0)  # (num_selected_layers, B, T, T)
    aggregated = stacked.mean(dim=0)  # (B, T, T)
    
    return aggregated


def sample_tokens_dream(
    logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Select Dream token predictions and confidence for the paper DAPD path.
    
    Args:
        logits: Logits tensor (T, vocab_size) or (B, T, vocab_size)
    
    Returns:
        confidence: Confidence scores for each token
        predictions: Greedy token IDs
    """
    probs = F.softmax(logits, dim=-1)
    confidence, predictions = probs.max(dim=-1)
    return confidence, predictions


# ============================================================================
# DreamAttentionCaptureHook: LLaDA-style Q/K attention capture for Dream
# ============================================================================


class DreamAttentionCaptureHook:
    """
    Capture Q and K tensors from Dream's attention layers for manual attention computation.
    
    Uses PyTorch's register_forward_pre_hook to safely capture Q/K without modifying
    forward methods (avoids recursion issues).
    
    This mirrors LLaDA's AttentionCaptureHook to provide consistent attention calculation
    across both models. When activated, this computes attention as:
        softmax(QK^T / sqrt(d_k))  [WITHOUT attention mask]
    
    This differs from Dream's output_attentions=True which includes attention mask.
    
    Usage:
        hook = DreamAttentionCaptureHook()
        hook.register(model)
        outputs = model(input_ids)  # output_attentions=False for efficiency
        attention = hook.compute_attention_weights(layer_ratio=0.3)
        hook.remove()
    """
    
    def __init__(self):
        self.captured_qk: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.layer_configs: List[Dict[str, Any]] = []
        self._handles = []
        self._layers = []
        self._layer_ratio = 0.3
    
    def register(self, model, layer_ratio: float = 0.3):
        """
        Register forward hooks on Dream's attention layers to capture post-RoPE Q, K.
        
        Args:
            model: Dream model
            layer_ratio: Only capture from top layer_ratio% of layers (default: 0.3 = top 30%)
                         This significantly reduces memory usage.
        """
        self.captured_qk = []
        self.layer_configs = []
        self._handles = []
        self._layers = []
        self._layer_ratio = layer_ratio
        
        # Dream model structure: model.model.layers[i].self_attn
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            layers = model.model.layers
        elif hasattr(model, 'layers'):
            layers = model.layers
        else:
            raise ValueError(f"Cannot find layers in Dream model: {type(model)}")
        
        self._layers = list(layers)
        num_layers = len(self._layers)
        
        # Only hook the top layer_ratio% of layers to save memory
        start_layer = int(num_layers * (1 - layer_ratio))
        
        for layer_idx in range(start_layer, num_layers):
            layer = self._layers[layer_idx]
            self_attn = layer.self_attn
            
            # Get config
            num_heads = self_attn.num_heads
            num_kv_heads = self_attn.num_key_value_heads
            head_dim = self_attn.head_dim
            
            # Create hook function that captures Q, K after projection
            def make_capture_hook(layer_idx, num_heads, num_kv_heads, head_dim, self_attn_ref, hook_self):
                def capture_hook(module, args, kwargs):
                    """Pre-hook to capture Q, K before attention computation."""
                    # Extract hidden_states from args
                    hidden_states = args[0] if args else kwargs.get('hidden_states')
                    position_embeddings = kwargs.get('position_embeddings', None)
                    position_ids = kwargs.get('position_ids', None)
                    
                    if hidden_states is None:
                        return
                    
                    with torch.no_grad():
                        bsz, q_len, _ = hidden_states.size()
                        
                        # Compute Q, K projections
                        query_states = self_attn_ref.q_proj(hidden_states)
                        key_states = self_attn_ref.k_proj(hidden_states)
                        
                        query_states = query_states.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
                        key_states = key_states.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
                        
                        # Get RoPE embeddings
                        if position_embeddings is None:
                            cos, sin = self_attn_ref.rotary_emb(key_states, position_ids)
                        else:
                            cos, sin = position_embeddings
                        
                        # Apply RoPE (inline to avoid import issues)
                        cos = cos.unsqueeze(1)  # (B, 1, T, head_dim)
                        sin = sin.unsqueeze(1)
                        
                        def rotate_half(x):
                            x1 = x[..., : x.shape[-1] // 2]
                            x2 = x[..., x.shape[-1] // 2 :]
                            return torch.cat((-x2, x1), dim=-1)
                        
                        q_embed = (query_states * cos) + (rotate_half(query_states) * sin)
                        k_embed = (key_states * cos) + (rotate_half(key_states) * sin)
                        
                        # Capture post-RoPE Q, K (move to CPU to save GPU memory)
                        hook_self.captured_qk.append((
                            q_embed.detach().cpu(),
                            k_embed.detach().cpu()
                        ))
                        hook_self.layer_configs.append({
                            'n_heads': num_heads,
                            'n_kv_heads': num_kv_heads,
                            'head_dim': head_dim,
                            'layer_idx': layer_idx,
                        })
                    
                    # Return None to not modify the forward pass
                    return None
                
                return capture_hook
            
            # Register pre-hook (doesn't modify forward, just observes)
            hook_fn = make_capture_hook(layer_idx, num_heads, num_kv_heads, head_dim, self_attn, self)
            handle = self_attn.register_forward_pre_hook(hook_fn, with_kwargs=True)
            self._handles.append(handle)
    
    def remove(self):
        """Remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._layers = []
    
    def clear(self):
        """Clear captured Q, K data for next forward pass."""
        self.captured_qk = []
        self.layer_configs = []
    
    def compute_attention_weights(self, layer_ratio: float = None) -> torch.Tensor:
        """
        Compute attention weights from captured Q, K tensors.
        
        Formula: softmax(QK^T / sqrt(d_k)) - same as LLaDA
        NO attention mask applied (unlike output_attentions=True).
        
        Args:
            layer_ratio: Ignored (kept for API compatibility). 
                         We already only captured the needed layers.
        
        Returns:
            Aggregated attention weights: (batch, seq, seq)
        """
        if not self.captured_qk:
            raise ValueError("No Q, K captured. Did you run forward pass with hook registered?")
        
        # We already only captured top layer_ratio% layers, so use all captured data
        all_attn = []
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        for (q, k), config in zip(self.captured_qk, self.layer_configs):
            n_heads = config['n_heads']
            n_kv_heads = config['n_kv_heads']
            
            # Move back to GPU for computation
            q = q.to(device)
            k = k.to(device)
            
            # Handle GQA: expand K to match Q's head count (same as LLaDA)
            if n_heads != n_kv_heads:
                k = k.repeat_interleave(n_heads // n_kv_heads, dim=1)
            
            # Compute attention: softmax(QK^T / sqrt(d_k)) in float32 (same as LLaDA)
            d_k = q.size(-1)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(d_k)
            attn_weights = F.softmax(scores, dim=-1)  # (B, n_heads, T, T)
            
            # Average over heads
            attn_avg = attn_weights.mean(dim=1)  # (B, T, T)
            all_attn.append(attn_avg)
            
            # Free memory immediately
            del q, k, scores, attn_weights
        
        # Average over selected layers
        if all_attn:
            target_device = all_attn[0].device
            all_attn = [a.to(target_device) for a in all_attn]
        
        stacked = torch.stack(all_attn, dim=0)  # (num_layers, B, T, T)
        aggregated = stacked.mean(dim=0)  # (B, T, T)
        
        # Clear captured data after use
        self.clear()
        
        return aggregated


__all__ = [
    "DreamAttentionCaptureHook",
    "aggregate_attention_dream",
    "get_dream_mask_token_id",
    "sample_tokens_dream",
    "shift_logits_dream",
]
