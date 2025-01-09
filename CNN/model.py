import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import math

class SpectrogramTransformer(nn.Module):
    def __init__(self, input_freq, input_time, num_classes):
        super(SpectrogramTransformer, self).__init__()
        
        # Reduced number of features in CNN
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # First reduction
            
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Second reduction
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        
        # Calculate reduced dimensions
        self.reduced_freq = input_freq // 4
        self.embedding_dim = 64 * self.reduced_freq  # Reduced from 128 to 64
        
        # Position encoding
        self.pos_encoder = PositionalEncoding(self.embedding_dim)
        
        # Transformer with reduced parameters
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=8,
            dim_feedforward=512,  # Reduced from 1024
            dropout=0.3,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)  # Reduced from 6
        
        # Classifier with reduced dimensions
        self.fc = nn.Sequential(
            nn.Linear(self.embedding_dim, 256),  # Reduced from 512
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        self.layer_norm = nn.LayerNorm(self.embedding_dim)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Use gradient checkpointing for CNN
        if self.training:
            features = checkpoint.checkpoint(self._forward_conv, x)
        else:
            features = self._forward_conv(x)
        
        # Flatten frequency dimension
        features = features.view(batch_size, -1, 64 * features.size(2))
        
        # Add positional encoding
        features = self.pos_encoder(features)
        
        # Use gradient checkpointing for transformer
        if self.training:
            features = checkpoint.checkpoint(self._forward_transformer, features)
        else:
            features = self._forward_transformer(features)
        
        # Global average pooling
        features = torch.mean(features, dim=1)
        
        # Classification
        logits = self.fc(features)
        
        return logits
    
    def _forward_conv(self, x):
        return self.conv_block(x)
    
    def _forward_transformer(self, x):
        x = self.transformer(x)
        return self.layer_norm(x)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(1, max_len, d_model)  # Changed to include batch dimension
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term[:d_model//2])
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]