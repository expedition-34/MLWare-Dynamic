import torch
import torch.nn as nn

class QuadTrackLSTM(nn.Module):
    def __init__(self, vocab_sizes, embed_dims, hidden_dim=128, num_classes=2, num_layers=2):
        super(QuadTrackLSTM, self).__init__()
        
        # 1. Independent Embeddings for each of the four execution tracks
        self.pid_embed = nn.Embedding(vocab_sizes['pids'], embed_dims['pids'], padding_idx=0)
        self.level_embed = nn.Embedding(vocab_sizes['levels'], embed_dims['levels'], padding_idx=0)
        self.module_embed = nn.Embedding(vocab_sizes['modules'], embed_dims['modules'], padding_idx=0)
        self.func_embed = nn.Embedding(vocab_sizes['functions'], embed_dims['functions'], padding_idx=0)
        
        # Calculate concatenated step dimension
        total_embed_dim = embed_dims['pids'] + embed_dims['levels'] + embed_dims['modules'] + embed_dims['functions']
        
        # 2. Deep Bidirectional LSTM Core (2 layers x 2 directions = 4 structural layers under the hood)
        self.lstm = nn.LSTM(
            input_size=total_embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if num_layers > 1 else 0.0
        )
        
        # 3. Final Binary Classifier Head (GELU activated for smoother negative gradient tracking)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, batch_data):
        # Embed each parallel track row
        p_emb = self.pid_embed(batch_data["pids"])
        l_emb = self.level_embed(batch_data["levels"])
        m_emb = self.module_embed(batch_data["modules"])
        f_emb = self.func_embed(batch_data["functions"])
        
        # Concatenate features along the feature dimension axis (dim=-1)
        # Combined shape: [Batch_Size, Max_Seq_Len, Total_Embed_Dim]
        combined_features = torch.cat([p_emb, l_emb, m_emb, f_emb], dim=-1)
        
        # Pack the padded sequences so the LSTM skips wasting operations on padding zeroes
        lengths = batch_data["lengths"].cpu()
        packed_input = nn.utils.rnn.pack_padded_sequence(
            combined_features, lengths, batch_first=True, enforce_sorted=False
        )
        
        packed_output, (hn, cn) = self.lstm(packed_input)
        
        # Concatenate forward and backward final hidden states from the top layer
        # hn shape: [num_layers * num_directions, batch_size, hidden_dim]
        out_features = torch.cat([hn[-2], hn[-1]], dim=-1)
        
        # Classify the threat superfamily output
        logits = self.classifier(out_features)
        return logits