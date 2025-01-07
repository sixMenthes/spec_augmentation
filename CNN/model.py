import torch
import torch.nn as nn

class SpectrogramTransformer(nn.Module):
    def __init__(self, input_freq, input_time, num_classes):
        super(SpectrogramTransformer, self).__init__()
        
        # Convolutional feature extractor
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Reduces both freq and time by half

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Further reduction by half
        )

        # Calculate the reduced dimensions after CNN layers
        reduced_freq = input_freq // 4
        reduced_time = input_time // 4
        embedding_dim = 64 * reduced_freq  # Flattened frequency dimension

        # Transformer for sequence modeling
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=8,
                dim_feedforward=256,
                dropout=0.1
            ),
            num_layers=4
        )
        
        # Fully connected classifier
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        # Input shape: (batch_size, 1, freq_bins, time_steps)
        batch_size, _, freq_bins, time_steps = x.size()

        # Extract features using CNN
        features = self.conv_block(x)  # Shape: (batch_size, 64, freq_bins/4, time_steps/4)

        # Flatten frequency dimension for Transformer
        features = features.view(batch_size, 64 * (freq_bins // 4), -1)  # Shape: (batch_size, embedding_dim, seq_len)

        # Transformer expects shape (seq_len, batch_size, embedding_dim)
        features = features.permute(2, 0, 1)  # Shape: (seq_len, batch_size, embedding_dim)

        # Pass through Transformer
        transformer_out = self.transformer(features)  # Shape: (seq_len, batch_size, embedding_dim)

        # Pooling and classification
        transformer_out = transformer_out.mean(dim=0)  # Pool across sequence (average pooling)
        logits = self.fc(transformer_out)  # Shape: (batch_size, num_classes)

        return logits
