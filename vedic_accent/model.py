"""BiLSTM accent model.

Step 1 reads the verse word by word and gives every word a context vector.
Step 2 reads each word letter by letter and gives every letter one accent label.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MORPH_FEATURES = ("case", "gender", "number", "tense", "mood", "person")
ALL_FEATURES = ("lemma", "upos", "deprel") + MORPH_FEATURES
MAX_UNITS_PER_WORD = 128


class HeadAttention(nn.Module):
    """Mixes the vector of each word with the vector of its syntactic head."""

    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim * 2, dim)

    def forward(self, words, head_index):
        index = head_index.clamp(0, words.size(1) - 1).unsqueeze(-1).expand(-1, -1, words.size(2))
        head = torch.gather(words, 1, index)
        gate = torch.sigmoid(self.query(words) + self.key(head))
        return self.out_proj(torch.cat([words, gate * self.value(head)], dim=-1))


class BiLSTMAccentModel(nn.Module):
    """BiLSTM over words followed by a BiLSTM over the letters of each word.

    vocab_sizes: sizes of the vocabularies "unit", "char" and of every used feature.
    features:    grammar features to use; an empty tuple gives the letters-only model.
    """

    def __init__(self, vocab_sizes, features=(), use_head=False, num_labels=3,
                 char_dim=64, cnn_filters=32, lemma_dim=64, upos_dim=24, deprel_dim=24, morph_dim=8,
                 word_hidden=200, word_layers=2, unit_dim=96, position_dim=16, unit_hidden=128,
                 dropout=0.2):
        super().__init__()
        unknown = set(features) - set(ALL_FEATURES)
        if unknown:
            raise ValueError(f"unknown grammar features: {sorted(unknown)}")
        self.features = [f for f in ALL_FEATURES if f in features]
        # Input order of the feature vectors: lemma, part of speech, morphology, dependency label.
        self.features = [f for f in self.features if f != "deprel"] + [f for f in self.features if f == "deprel"]

        self.char_emb = nn.Embedding(vocab_sizes["char"] + 2, char_dim, padding_idx=0)
        self.char_convs = nn.ModuleList([nn.Conv1d(char_dim, cnn_filters, k) for k in (2, 3, 4)])
        dims = {"lemma": lemma_dim, "upos": upos_dim, "deprel": deprel_dim}
        self.feature_embs = nn.ModuleDict({
            f: nn.Embedding(vocab_sizes[f] + 1, dims.get(f, morph_dim), padding_idx=0) for f in self.features
        })
        for emb in self.feature_embs.values():
            nn.init.normal_(emb.weight, std=0.05)
            with torch.no_grad():
                emb.weight[0].zero_()

        word_in = 3 * cnn_filters + sum(e.embedding_dim for e in self.feature_embs.values())
        self.word_lstm = nn.LSTM(word_in, word_hidden, num_layers=word_layers, batch_first=True,
                                 bidirectional=True, dropout=dropout if word_layers > 1 else 0.0)
        word_out = 2 * word_hidden
        self.head_attention = HeadAttention(word_out) if use_head else None
        self.word_accent_head = nn.Linear(word_out, 2)      # training aid: is the word accented at all?

        self.unit_emb = nn.Embedding(vocab_sizes["unit"] + 2, unit_dim, padding_idx=0)
        self.position_emb = nn.Embedding(MAX_UNITS_PER_WORD + 2, position_dim, padding_idx=0)
        self.unit_proj = nn.Linear(word_out + unit_dim + position_dim, unit_hidden)
        self.unit_lstm = nn.LSTM(unit_hidden, unit_hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * unit_hidden, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, num_labels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        """Returns label scores [verse, word, unit, label] and word scores [verse, word, 2]."""
        chars, units = batch["chars"], batch["units"]
        n_verses, n_words, n_chars = chars.shape
        n_units = units.size(2)

        x = self.char_emb(chars.reshape(n_verses * n_words, n_chars)).transpose(1, 2)
        shape = torch.cat([F.relu(conv(x)).max(dim=2).values for conv in self.char_convs], dim=1)
        parts = [shape.view(n_verses, n_words, -1)]
        parts += [self.feature_embs[f](batch["features"][f]) for f in self.features]
        words, _ = self.word_lstm(self.dropout(torch.cat(parts, dim=-1)))
        if self.head_attention is not None:
            words = self.head_attention(words, batch["head"])

        context = words.unsqueeze(2).expand(-1, -1, n_units, -1)
        position = self.position_emb(batch["position"].clamp(0, MAX_UNITS_PER_WORD))
        y = F.relu(self.unit_proj(torch.cat([context, self.unit_emb(units), position], dim=-1)))
        y, _ = self.unit_lstm(y.view(n_verses * n_words, n_units, -1))
        return self.classifier(y.view(n_verses, n_words, n_units, -1)), self.word_accent_head(words)
