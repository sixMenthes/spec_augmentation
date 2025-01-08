import torch
import torch.nn as nn

class SpectrogramTransformer(nn.Module):
    def __init__(self, input_freq, input_time, num_classes):
        super(SpectrogramTransformer, self).__init__()
        
        # Improved CNN feature extractor with more gradual downsampling
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # First reduction
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Second reduction
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        
        # Calculate reduced dimensions
        self.reduced_freq = input_freq // 4
        self.embedding_dim = 128 * self.reduced_freq  # Using more features
        
        # Position encoding will be created dynamically in forward pass
        self.pos_encoder = PositionalEncoding(self.embedding_dim)
        
        # Transformer with improved parameters
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=8,
            dim_feedforward=1024,  # Increased capacity
            dropout=0.3,
            batch_first=True,
            activation='gelu'  # Changed to GELU
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)  # More layers
        
        # Improved classifier with gradual reduction
        self.fc = nn.Sequential(
            nn.Linear(self.embedding_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Layer normalization for final features
        self.layer_norm = nn.LayerNorm(self.embedding_dim)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Extract features using CNN
        features = self.conv_block(x)
        
        # Flatten frequency dimension for Transformer
        features = features.view(batch_size, -1, 128 * features.size(2))
        
        # Add positional encoding
        features = self.pos_encoder(features)
        
        # Apply transformer
        features = self.transformer(features)
        
        # Layer normalization
        features = self.layer_norm(features)
        
        # Global average pooling across time
        features = torch.mean(features, dim=1)
        
        # Classification
        logits = self.fc(features)
        
        return logits

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model//2])
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]