"""The four neural networks. Input shape: (batch, 8 channels, 365 days). Output: one logit per meter."""
import torch
import torch.nn as nn


def conv_block(c_in, c_out, k, pool=True):
    layers = [nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.GELU()]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


def head(n_in, p=0.3):
    return nn.Sequential(nn.Dropout(p), nn.Linear(n_in, 64), nn.GELU(), nn.Linear(64, 1))


class CNN1D(nn.Module):
    """Detects local shapes: a sudden step down, a burst of near-zero days, a tamper flag."""
    def __init__(self, c=8):
        super().__init__()
        self.body = nn.Sequential(conv_block(c, 32, 7), conv_block(32, 64, 5), conv_block(64, 128, 3, pool=False))
        self.head = head(256)

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(1)


class BiLSTM(nn.Module):
    """Reads the year forwards and backwards (on weekly-averaged plus daily inputs)."""
    def __init__(self, c=8, hidden=48):
        super().__init__()
        self.pool = nn.AvgPool1d(3)                      # 365 days -> 121 steps keeps training fast
        self.rnn = nn.LSTM(c, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = head(hidden * 4)

    def forward(self, x):
        h, _ = self.rnn(self.pool(x).transpose(1, 2))
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1)).squeeze(1)


class CNNBiLSTMAttention(nn.Module):
    """Proposed GridPulse model: CNN (local shape) -> BiLSTM (long context) -> attention (which days matter)."""
    def __init__(self, c=8, hidden=48):
        super().__init__()
        self.cnn = nn.Sequential(conv_block(c, 32, 7), conv_block(32, 64, 5))          # 365 -> 91 steps
        self.rnn = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Sequential(nn.Linear(hidden * 2, 48), nn.Tanh(), nn.Linear(48, 1))
        self.head = head(hidden * 4)

    def forward(self, x, return_attention=False):
        h, _ = self.rnn(self.cnn(x).transpose(1, 2))
        w = torch.softmax(self.att(h).squeeze(-1), dim=1)
        context = (h * w.unsqueeze(-1)).sum(1)
        out = self.head(torch.cat([context, h.amax(1)], 1)).squeeze(1)
        return (out, w) if return_attention else out


class PatchTransformer(nn.Module):
    """Transformer encoder on weekly patches (one token = 7 days)."""
    def __init__(self, c=8, d=64):
        super().__init__()
        self.patch = nn.Conv1d(c, d, kernel_size=7, stride=7)                          # 52 tokens
        self.pos = nn.Parameter(torch.randn(1, 52, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.2, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = head(d * 2)

    def forward(self, x):
        tokens = self.patch(x).transpose(1, 2)
        h = self.enc(tokens + self.pos[:, :tokens.size(1)])      # also works on shorter histories
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1)).squeeze(1)


MODELS = {"cnn": CNN1D, "bilstm": BiLSTM, "hybrid": CNNBiLSTMAttention, "transformer": PatchTransformer}
LABELS = {"baseline": "Logistic Regression (baseline)", "cnn": "1D-CNN", "bilstm": "BiLSTM",
          "hybrid": "CNN + BiLSTM + Attention", "transformer": "Transformer"}
