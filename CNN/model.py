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
        reduced_freq = input_freq // 4
        reduced_time = input_time // 4
        embedding_dim = 128 * reduced_freq  # Using more features
        
        # Position encoding
        self.pos_embedding = nn.Parameter(torch.randn(1, reduced_time, embedding_dim))
        
        # Transformer with improved parameters
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=8,
            dim_feedforward=1024,  # Increased capacity
            dropout=0.3,
            batch_first=True,
            activation='gelu'  # Changed to GELU
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)  # More layers
        
        # Improved classifier with gradual reduction
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Layer normalization for final features
        self.layer_norm = nn.LayerNorm(embedding_dim)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Extract features using CNN
        features = self.conv_block(x)
        
        # Flatten frequency dimension for Transformer
        features = features.view(batch_size, -1, 128 * features.size(2))
        
        # Add positional encoding
        features = features + self.pos_embedding
        
        # Apply transformer
        features = self.transformer(features)
        
        # Layer normalization
        features = self.layer_norm(features)
        
        # Global average pooling across time
        features = torch.mean(features, dim=1)
        
        # Classification
        logits = self.fc(features)
        
        return logits