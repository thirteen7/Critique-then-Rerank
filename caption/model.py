"""Caption decoder used by both supervised CE and self-critical training."""
import torch
from torch import nn
from torch.nn import functional as F

from vendor.rscama.model_decoder import DecoderTransformer


class ChangeCaptioner(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.decoder = DecoderTransformer('transformer_decoder', 768, len(vocab), 42, vocab, 8, 1, .1)
        # The training vocabulary uses 0 for BOS/EOS/PAD; the official vocabulary
        # has separate special IDs. This mapping preserves the original logits.
        self.register_buffer('output_ids', torch.tensor([3, 1] + list(range(4, len(vocab)))), persistent=False)

    def logits(self, features, prefix):
        old = torch.where(prefix >= 2, prefix + 2, prefix).clone()
        old[:, 0] = 2
        length = prefix.shape[1]
        causal = torch.triu(torch.full((length, length), float('-inf'), device=prefix.device), 1)
        d = self.decoder
        x = d.position_encoding(d.vocab_embedding(old.T))
        x = d.transformer(x, features.permute(2, 0, 1), tgt_mask=causal, tgt_key_padding_mask=old.eq(0))
        return d.wdc(d.dropout(x)).transpose(0, 1).index_select(-1, self.output_ids)

    def forward(self, features, prefix):
        if prefix.ndim == 3:
            prefix = prefix.reshape(-1, prefix.shape[-1])
        features = features.repeat_interleave(prefix.shape[0] // features.shape[0], 0)
        return self.logits(features, prefix).log_softmax(-1)

    def sample(self, features, method='greedy', sample_n=1):
        features = features.repeat_interleave(sample_n, 0)
        prefix = torch.zeros(features.shape[0], 1, dtype=torch.long, device=features.device)
        active = torch.ones(features.shape[0], dtype=torch.bool, device=features.device)
        sequences, logps = [], []
        for _ in range(42):
            lp = self.logits(features, prefix)[:, -1].log_softmax(-1)
            token = lp.detach().argmax(1) if method == 'greedy' else torch.distributions.Categorical(logits=lp.detach()).sample()
            token = torch.where(active, token, torch.zeros_like(token))
            sequences.append(token)
            logps.append(lp * active[:, None])
            active = active & token.ne(0)
            prefix = torch.cat([prefix, token[:, None]], 1)
            if not active.any():
                break
        return (F.pad(torch.stack(sequences, 1), (0, 42-len(sequences))),
                F.pad(torch.stack(logps, 1), (0, 0, 0, 42-len(logps))))


def load_captioner(vocab, weights, device):
    model = ChangeCaptioner(vocab)
    state = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    if 'model' in state:
        model.load_state_dict(state['model'])
    elif 'decoder_dict' in state:
        model.decoder.load_state_dict(state['decoder_dict'])
    else:
        model.decoder.load_state_dict(state)
    return model.to(device)
