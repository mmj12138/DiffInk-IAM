"""Independent trajectory recognizers. No weights are shared with the generator."""
import torch
from torch import nn

from model.blocks import Encoder
from model.ocr import ChineseHandwritingOCR
from model.writer import WriterStyleClassifier


class MaskedOCR(ChineseHandwritingOCR):
    def forward(self, features, mask):
        x = self.input_proj(features.transpose(1, 2))
        if x.size(1) > self.pos_encoder.pe.size(1):
            raise ValueError('OCR sequence exceeds positional encoding capacity')
        x = self.pos_encoder(x)
        x = self.transformer(x, src_key_padding_mask=~mask)
        return self.output_fc(x).transpose(0, 1)


class StableWriter(WriterStyleClassifier):
    def pool(self, features, mask):
        weight = mask.unsqueeze(1).to(features.dtype)
        count = weight.sum(2).clamp_min(1)
        mean = (features * weight).sum(2) / count
        var = ((features - mean.unsqueeze(2)).square() * weight).sum(2) / count
        std = var.clamp_min(1e-8).sqrt()
        maximum = features.masked_fill(~mask.unsqueeze(1), float('-inf')).max(2).values
        return torch.cat([self.norm(mean), self.norm(maximum), self.norm(std)], 1)

    def forward(self, features, mask):
        return self.mlp(self.dropout(self.pool(features, mask)))

    def extract_style_feature(self, features, mask):
        return self.mlp[0](self.pool(features, mask))


class TrajectoryRecognizer(nn.Module):
    def __init__(self, config, task, characters, writers):
        super().__init__()
        self.task = task
        dims = config['hidden_dims']
        self.encoder = Encoder(in_channels=5, hidden_dims=dims)
        if task == 'ocr':
            self.head = MaskedOCR(dims[-1], config['ocr_hidden_dim'],
                                  config['ocr_num_heads'], config['ocr_num_layers'],
                                  len(characters) + 1,
                                  dropout=config.get('ocr_dropout', 0.1))
        elif task == 'writer':
            self.head = StableWriter(dims[-1], len(writers),
                                     dropout=config.get('writer_dropout', 0.1))
        else:
            raise ValueError(task)

    def features(self, sequences):
        # Original Encoder uses GroupNorm over time. Encode each unpadded line
        # separately so its representation never depends on batch padding.
        encoded = [self.encoder(x.T.unsqueeze(0)).squeeze(0).T for x in sequences]
        lengths = torch.tensor([len(x) for x in encoded], device=encoded[0].device)
        padded = nn.utils.rnn.pad_sequence(encoded, batch_first=True).transpose(1, 2)
        mask = torch.arange(padded.size(2), device=padded.device)[None] < lengths[:, None]
        return padded, mask, lengths

    def forward(self, sequences):
        features, mask, lengths = self.features(sequences)
        return self.head(features, mask), lengths
