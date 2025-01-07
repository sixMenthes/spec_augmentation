import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn.functional import cross_entropy
from model import SpectrogramTransformer
from dataloader import AudioDataset

# Paths and configurations
csv_path = "./test_undersampled_cvafri_mfa_10_10307.csv"
sample_rate = 16000
batch_size = 32

# Initialize datasets
train_dataset = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation=True, split="train")
test_dataset = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation=False, split="test")

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)


# Model, optimizer, and device setup
input_dim = 188  # Mel frequency bins
input_time = 186
num_classes = len(train_dataset.class_labels)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SpectrogramTransformer(input_dim, input_time, num_classes).to(device)
optimizer = Adam(model.parameters(), lr=1e-3)

# Training loop
def train(model, loader, optimizer, device):
    model.train()
    epoch_loss = 0.0
    for batch in loader:
        inputs, labels = batch
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = cross_entropy(outputs, labels.argmax(dim=1))  # Use one-hot labels
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(loader)

# Evaluation loop
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels.argmax(dim=1)).sum().item()
            total += labels.size(0)
    return correct / total

# Train and evaluate
for epoch in range(10):  # Number of epochs
    train_loss = train(model, train_loader, optimizer, device)
    test_accuracy = evaluate(model, test_loader, device)
    print(f"Epoch {epoch+1}: Loss = {train_loss:.4f}, Test Accuracy = {test_accuracy:.4f}")
