import torch
from torch import nn
from transformers import GPT2Model


class GPT2(nn.Module):
    """Frozen GPT-2 backbone, truncated to the first `layers` blocks.

    The whole model is frozen (attention, MLP, every LayerNorm and the positional
    embeddings); no LoRA is applied. The model is fed `inputs_embeds` only, so the
    token-embedding table is replaced by Identity when `drop_wte` is set.

    `llm_path` is a local directory or a Hugging Face model id (default: 'gpt2').
    """

    def __init__(self, llm_path='gpt2', layers=None, drop_wte=True):
        super().__init__()

        print(f"Loading GPT-2 from: {llm_path}")
        self.llm = GPT2Model.from_pretrained(llm_path)
        self.dim = self.llm.config.n_embd   # 768

        if layers is not None:
            self.llm.h = self.llm.h[:layers]

        if drop_wte:
            self.llm.wte = nn.Identity()

        for param in self.llm.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.FloatTensor, attention_mask=None):
        return self.llm(inputs_embeds=x, attention_mask=attention_mask,
                        output_hidden_states=True).hidden_states[-1]


class Transformer(nn.Module):
    """Ablation backbone ("trainable Transformer"): a randomly initialised, fully trainable
    Transformer encoder with the same width as GPT-2."""

    def __init__(self, causal=False, layers=None):
        super().__init__()

        self.dim = 768
        num_layers = 3 if layers is None else layers

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.dim, nhead=12, batch_first=True)
        self.llm = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=num_layers)
        self.causal = bool(causal)

    def forward(self, x: torch.FloatTensor, attention_mask=None):
        mask = None
        if self.causal:
            mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), device=x.device, dtype=x.dtype)
        return self.llm(x, mask=mask)
