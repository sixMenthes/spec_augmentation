import torch
import torch.nn as nn

class SpectrogramTransformer(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SpectrogramTransformer, self).__init__()
        
        # Convolutional feature extractor
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Transformer for sequence modeling
        self.transformer = nn.Transformer(
            d_model=64,  # Embedding size
            nhead=8,     # Number of attention heads
            num_encoder_layers=4,
            dim_feedforward=128,
            dropout=0.1
        )
        
        # Fully connected classifier
        self.fc = nn.Sequential(
            nn.Linear(64 * (input_dim // 4), 256),  # Adjust input_dim for pooled size
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        # Input shape: (batch_size, 1, freq_bins, time_steps)
        batch_size, _, freq_bins, time_steps = x.size()

        # Extract features using CNN
        features = self.conv_block(x)  # Shape: (batch_size, 64, freq_bins/4, time_steps/4)
        features = features.permute(0, 3, 1, 2)  # Shape: (batch_size, time_steps/4, 64, freq_bins/4)

        # Flatten frequency dimension for Transformer
        features = features.view(batch_size, time_steps // 4, -1)  # Shape: (batch_size, seq_len, embedding_dim)

        # Transformer expects shape (seq_len, batch_size, embedding_dim)
        features = features.permute(1, 0, 2)

        # Pass through Transformer
        transformer_out = self.transformer(features)  # Shape: (seq_len, batch_size, embedding_dim)

        # Pooling and classification
        transformer_out = transformer_out.mean(dim=0)  # Pool across sequence (average pooling)
        logits = self.fc(transformer_out)  # Shape: (batch_size, num_classes)

        return logits
