"""Evaluate the single causally supported weight candidate under fixed lab generation."""
from lab import generate
if __name__=='__main__':
    patch='patches/L23_end_component.safetensors'
    print(generate('end_component_L23_fit32_8k',split='fit',ids=range(32),patch=patch,max_tokens=8192),flush=True)
    print(generate('end_component_L23_validation_32k',split='validation',patch=patch,max_tokens=32768),flush=True)
