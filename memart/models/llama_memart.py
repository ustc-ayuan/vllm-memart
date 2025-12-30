# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MemArt LLaMA model - uses MemArt attention backend."""

# Import the base LlamaModel from vllm
from vllm.model_executor.models.llama import (
    LlamaForCausalLM as BaseLlamaForCausalLM,
    LlamaModel as BaseLlamaModel,
    LlamaAttention as BaseLlamaAttention,
    LlamaDecoderLayer as BaseLlamaDecoderLayer,
)

# Re-export everything from base model
from vllm.model_executor.models.llama import *  # noqa: F403, F401

from typing import Optional

from vllm.attention import Attention, AttentionType
from vllm.config import CacheConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import QuantizationConfig
from transformers import LlamaConfig

logger = init_logger(__name__)


class LlamaAttentionMemArt(BaseLlamaAttention):
    """LlamaAttention with MemArt attention backend."""

    def __init__(
        self,
        config: LlamaConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000,
        rope_scaling=None,
        max_position_embeddings: int = 8192,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        bias_o_proj: bool = False,
        cache_config: Optional[CacheConfig] = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        # Call parent __init__ but we'll override the attention layer
        super().__init__(
            config=config,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=prefix,
            attn_type=attn_type,
        )

        # Override the attention layer to use MemArt backend
        # We need to force the attention backend to use MemArt
        from vllm.attention.selector import global_force_attn_backend
        from vllm.platforms.interface import _Backend

        # Force MemArt backend (we'll register it as a custom backend)
        # For now, we'll use a workaround by setting a custom attention class
        logger.info(
            f"LlamaAttentionMemArt initialized for layer {prefix}, "
            "using MemArt attention backend"
        )

        # The actual backend selection happens in Attention.__init__
        # We can't easily override it here, so we'll rely on the registration
        # mechanism to inject the backend


class LlamaDecoderLayerMemArt(BaseLlamaDecoderLayer):
    """LlamaDecoderLayer with MemArt attention."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config: Optional[LlamaConfig] = None,
    ) -> None:
        # Temporarily store the config
        self._vllm_config = vllm_config
        self._prefix = prefix
        self._config = config or vllm_config.model_config.hf_config

        # Initialize parent but we'll override self_attn
        super().__init__(vllm_config=vllm_config, prefix=prefix, config=config)

        # Replace self_attn with MemArt version
        from vllm.model_executor.models.utils import extract_layer_index

        layer_idx = extract_layer_index(prefix)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        hidden_size = self._config.hidden_size
        rope_theta = getattr(self._config, "rope_theta", 10000)
        rope_scaling = getattr(self._config, "rope_scaling", None)
        max_position_embeddings = getattr(
            self._config, "max_position_embeddings", 8192
        )
        attention_bias = getattr(self._config, "attention_bias", False) or getattr(
            self._config, "bias", False
        )
        bias_o_proj = attention_bias

        if getattr(self._config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        # Replace with MemArt attention
        self.self_attn = LlamaAttentionMemArt(
            config=self._config,
            hidden_size=hidden_size,
            num_heads=self._config.num_attention_heads,
            num_kv_heads=getattr(
                self._config, "num_key_value_heads", self._config.num_attention_heads
            ),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=attention_bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
        )


class LlamaModelMemArt(BaseLlamaModel):
    """LlamaModel with MemArt attention backend."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        # We need to override the layer creation to use MemArt layers
        # This is tricky because the base class creates layers in make_layers
        # We'll need to patch it or override the entire __init__

        # For now, call parent and then replace layers
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # Replace decoder layers with MemArt versions
        from vllm.model_executor.models.utils import make_layers

        config = vllm_config.model_config.hf_config
        num_layers = config.num_hidden_layers

        # Create MemArt decoder layers
        self.layers = make_layers(
            LlamaDecoderLayerMemArt,
            num_layers,
            vllm_config,
            prefix,
        )


class LlamaForCausalLMMemArt(BaseLlamaForCausalLM):
    """LlamaForCausalLM with MemArt attention backend."""

    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
        # Override model to use MemArt version
        super().__init__(vllm_config=vllm_config)
        # Replace the model with MemArt version
        self.model = LlamaModelMemArt(vllm_config=vllm_config, prefix="model")
