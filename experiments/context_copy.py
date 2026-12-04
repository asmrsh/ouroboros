"""Mix a learned distribution over the input context with LM logits."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import LogitsProcessor


class ContextCopy(nn.Module):
    def __init__(self, width, rank, special_ids):
        super().__init__()
        self.query = nn.Linear(width, rank, bias=False)
        self.key = nn.Linear(width, rank, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.constant_(self.gate.bias, -2.0)
        self.scale = rank ** -0.5
        self.register_buffer("special_ids", torch.tensor(special_ids, dtype=torch.long), persistent=False)

    def allowed(self, ids):
        return ~torch.isin(ids, self.special_ids)

    def scores(self, query, keys, allowed):
        raw = self.query(query).float() @ keys.float().transpose(-2, -1) * self.scale
        return raw.masked_fill(~allowed, -1e9).log_softmax(dim=-1)

    def mix(self, query, generated, copied, can_copy):
        gate = self.gate(query).float().squeeze(-1).masked_fill(~can_copy, -1e9)
        if generated.ndim > gate.ndim:
            gate = gate.unsqueeze(-1)
        return torch.logaddexp(generated + F.logsigmoid(-gate), copied + F.logsigmoid(gate))

    def loss(self, hidden, logits, tokens, targets, positions, prefix_lengths, weights=None):
        context = torch.arange(len(tokens))
        allowed = (context < prefix_lengths.unsqueeze(1)) & self.allowed(tokens)
        query = hidden[positions]
        attention = self.scores(query, self.key(hidden), allowed)
        matching = tokens == targets.unsqueeze(1)
        copied = attention.masked_fill(~(matching & allowed), -1e9).logsumexp(dim=-1)
        generated = logits.float().log_softmax(dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -self.mix(query, generated, copied, allowed.any(dim=-1))
        return loss.mean() if weights is None else (loss * weights).sum() / weights.sum()


class CopyProcessor(LogitsProcessor):
    def __init__(self, head, prefix):
        self.head = head
        self.prefix = prefix
        self.allowed = head.allowed(prefix)
        self.keys = None
        self.query = None

    def capture(self, _module, _inputs, output):
        hidden = output.last_hidden_state.float()
        self.query = hidden[:, -1]
        if self.keys is None:
            self.keys = self.head.key(hidden[:, :self.prefix.shape[1]])

    def __call__(self, input_ids, scores):
        attention = self.head.scores(self.query.unsqueeze(1), self.keys, self.allowed.unsqueeze(1)).squeeze(1)
        copied = torch.zeros_like(scores, dtype=torch.float32)
        copied.scatter_add_(1, self.prefix, attention.exp() * self.allowed)
        generated = scores.float().log_softmax(dim=-1)
        return self.head.mix(self.query, generated, copied.clamp_min(1e-30).log(), self.allowed.any(dim=-1))
