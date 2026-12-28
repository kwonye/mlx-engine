from dataclasses import dataclass
from typing import Any

from mlx_vlm.kv_quant import kv_bits_for_model
from mlx_vlm.models.cache import KVCache, make_prompt_cache, should_quantize_kv_layer


@dataclass(frozen=True)
class VlmKVQuantization:
    bits: int
    group_size: int
    start: int

    @staticmethod
    def _eligible(index: int, cache: Any, num_layers: int) -> bool:
        # Only standard full-attention caches can be replaced without losing
        # window or model-specific state. Follow mlx-vlm's final-layer policy.
        return type(cache) is KVCache and should_quantize_kv_layer(index, num_layers)

    def validate_model(self, model) -> None:
        caches = make_prompt_cache(getattr(model, "language_model", model))
        if kv_bits_for_model(model, self.bits) is None or not any(
            self._eligible(i, cache, len(caches)) for i, cache in enumerate(caches)
        ):
            raise ValueError("This vision model does not support KV cache quantization")

    def apply(self, caches: list[Any]) -> None:
        for i, cache in enumerate(caches):
            if self._eligible(i, cache, len(caches)) and cache.offset >= self.start:
                caches[i] = cache.to_quantized(
                    group_size=self.group_size, bits=self.bits
                )
