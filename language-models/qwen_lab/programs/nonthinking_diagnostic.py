"""Own fit-only diagnostic of question answering without an open thinking block."""
from lab import generate
if __name__=='__main__':
    print(generate('fit32_nonthinking_8k',split='fit',ids=range(32),mode='nonthinking',max_tokens=8192),flush=True)
