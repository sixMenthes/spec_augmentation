import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn.functional import cross_entropy
from model import SpectrogramTransformer
from dataloader import AudioDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import csv
from datetime import datetime

# Paths and configurations
csv_path = "/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/dataset_without_nigerian.csv"
sample_rate = 16000
# Reduce batch size
batch_size = 16  # Reduced from 32

# Initialize datasets
train_dataset = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation=True, split="train")
test_dataset = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation=False, split="test")


# DataLoader with memory pinning
train_loader = DataLoader(train_dataset, 
                         batch_size=batch_size, 
                         shuffle=True, 
                         num_workers=4,
                         pin_memory=True)  # Added pin_memory
test_loader = DataLoader(test_dataset, 
                        batch_size=batch_size, 
                        shuffle=False, 
                        num_workers=4,
                        pin_memory=True)

# Empty cache before training
torch.cuda.empty_cache()

# Optional: Set memory allocator settings
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'

# Training loop remains the same
# Model, optimizer, and device setup
input_dim = 188  # Mel frequency bins
input_time = 186
num_classes = len(train_dataset.class_labels)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SpectrogramTransformer(input_dim, input_time, num_classes).to(device)
optimizer = Adam(model.parameters(), lr=1e-3)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

# Training loop
def train(model, loader, optimizer, device):
    model.train()
    epoch_loss = 0.0
    correct = 0
    total = 0
    
    for batch in loader:
        inputs, labels = batch
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = cross_entropy(outputs, labels.argmax(dim=1))
        
        loss.backward()
        # Add gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Calculate accuracy
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels.argmax(dim=1)).sum().item()
        total += labels.size(0)
        epoch_loss += loss.item()
    
    return epoch_loss / len(loader), correct / total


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

def evaluate_with_logging(model, loader, test_indices, device, output_file= 'random_02.csv', output_dir='evaluation_results'):
    """
    test_indices : numpy.ndarray or list
        Original indices from train_test_split for mapping back to original dataset
    """
    model.eval()
    correct, total = 0, 0
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, output_file)
    
    with torch.no_grad(), open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        # Write header
        writer.writerow(['Original_Dataset_Index', 'Sample_Index', 'Predicted_Class', 'True_Class', 'Correct_Prediction'])
        
        sample_idx = 0
        for batch in loader:
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Get model predictions
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            true_classes = torch.argmax(labels, dim=1)
            
            # Update accuracy metrics
            batch_correct = (preds == true_classes)
            correct += batch_correct.sum().item()
            total += labels.size(0)
            
            # Log each prediction with original dataset index
            for i in range(labels.size(0)):
                writer.writerow([
                    test_indices[sample_idx + i],  # Original dataset index
                    sample_idx + i,                # Sequential index in test set
                    preds[i].item(),
                    true_classes[i].item(),
                    batch_correct[i].item()
                ])
            
            sample_idx += labels.size(0)
    
    accuracy = correct / total
    print(f"Evaluation completed. Results saved to: {output_file}")
    print(f"Overall accuracy: {accuracy:.4f}")
    
    return accuracy, output_file

# Example usage:
"""
# When using sklearn's train_test_split:
X_train, X_test, y_train, y_test, train_indices, test_indices = train_test_split(
    X, y, 
    train_size=0.8, 
    random_state=42,
    return_train=True  # This returns indices
)

# Then when evaluating:
accuracy, log_file = evaluate_with_logging(
    model=model,
    loader=test_loader,
    test_indices=test_indices,
    device=device,
    output_dir='model_evaluation_logs'
)
"""

# Training script
best_accuracy = 0.0
patience = 0
max_patience = 10  # Early stopping patience

for epoch in range(25):  # Increased epochs
    train_loss, train_acc = train(model, train_loader, optimizer, device)
    test_accuracy = evaluate(model, test_loader, device)
    
    # Scheduler step based on validation accuracy
    scheduler.step(test_accuracy)
    
    # Early stopping
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        patience = 0
        # Save best model
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience += 1
    
    print(f"Epoch {epoch+1}: Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, Test Accuracy = {test_accuracy:.4f}")
    
    if patience >= max_patience:
        print("Early stopping triggered")
        break

"""
Testing procedure. From 0.2 to 0.5 masking, comparison between random masking and targeted masking. 

"""
test_indices = "placeholder"
masking = 0.2

while masking <= 0.5:

    randt = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation="specAugment", percent_masked=masking, split="test"),
    targt_f1f2 = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation="formantMask",formants_masked=("f1", "f2"), percent_masked=masking, split="test"),
    targt_f3f5 = AudioDataset(csv_file=csv_path, sample_rate=sample_rate, augmentation="formantMask",formants_masked=("f3", "f4", "f5"), percent_masked=masking, split="test")

    tests = {randt, targt_f1f2, targt_f3f5}

    for test in tests:
        accuracy, log_file = evaluate_with_logging(
        model=model,
        loader=test_loader,
        test_indices=test_indices,
        device=device,
        output_file=f"{test}_0{int(masking*10)}.csv",
        output_dir='model_evaluation_logs'
        )

