from sklearn.model_selection import train_test_split
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn.functional import cross_entropy
from model import SpectrogramTransformer
from dataloader import AudioDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import csv
from datetime import datetime
import os

# Paths and configurations
csv_path = "../undersampled_cvafri_mfa_10_10307.csv"
sample_rate = 16000
batch_size = 16

# Load dataset for splitting
df = pd.read_csv(csv_path)
labels = df["accents"]  # Adjust column name if necessary

# Generate train-test split and indices
train_indices, test_indices = train_test_split(
    range(len(df)), test_size=0.2, random_state=42, stratify=labels
)

# Initialize datasets with explicit indices
train_dataset = AudioDataset(
    csv_file=csv_path, sample_rate=sample_rate, augmentation=True, split="train", test_indices=test_indices
)
test_dataset = AudioDataset(
    csv_file=csv_path, sample_rate=sample_rate, augmentation=False, split="test", test_indices=test_indices
)

# DataLoader with memory pinning
train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
)

# Empty cache before training
torch.cuda.empty_cache()

# Set memory allocator settings
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

# Model, optimizer, and device setup
input_dim = 188  # Mel frequency bins
input_time = 186
num_classes = len(train_dataset.class_labels)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SpectrogramTransformer(input_dim, input_time, num_classes).to(device)
optimizer = Adam(model.parameters(), lr=1e-3)
scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, verbose=True)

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
        if len(inputs.shape) == 5:
            inputs = inputs.squeeze(1)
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
            if len(inputs.shape) == 5:
                inputs = inputs.squeeze(1)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels.argmax(dim=1)).sum().item()
            total += labels.size(0)
    return correct / total

def evaluate_with_logging(model, loader, test_indices, device, output_file='random_02.csv', output_dir='evaluation_results'):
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
    csv_file_path = os.path.join(output_dir, output_file)
    accuracy_file_path = os.path.join(output_dir, f"accuracy_{timestamp}.txt")

    with torch.no_grad(), open(csv_file_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        # Write header
        writer.writerow(['Original_Dataset_Index', 'Sample_Index', 'Predicted_Class', 'True_Class', 'Correct_Prediction'])

        sample_idx = 0
        for batch in loader:
            inputs, labels = batch
            if len(inputs.shape) == 5:
                inputs = inputs.squeeze(1)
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

    # Save accuracy to a text file
    with open(accuracy_file_path, 'w') as acc_file:
        acc_file.write(f"Accuracy: {accuracy:.4f}\n")

    print(f"Evaluation completed. Results saved to: {csv_file_path}")
    print(f"Accuracy saved to: {accuracy_file_path}")
    print(f"Overall accuracy: {accuracy:.4f}")

    return accuracy, csv_file_path, accuracy_file_path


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

def col_train():
    # Training script with early stopping
    best_accuracy = 0.0
    patience = 0
    max_patience = 10
    log_file = f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    for epoch in range(25):
        train_loss, train_acc = train(model, train_loader, optimizer, device)
        test_accuracy = evaluate(model, test_loader, device)
        
        scheduler.step(test_accuracy)
        
        log_message = f"Epoch {epoch+1}: Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, Test Accuracy = {test_accuracy:.4f}\n"
        print(log_message, end="")
        
        with open(log_file, "a") as f:
            f.write(log_message)
        
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            patience = 0
            torch.save(model.state_dict(), "best_model.pth")
            with open(log_file, "a") as f:
                f.write(f"New best model saved with accuracy: {test_accuracy:.4f}\n")
        else:
            patience += 1
        
        if patience >= max_patience:
            with open(log_file, "a") as f:
                f.write("Early stopping triggered\n")
            break

    """
    Testing procedure. From 0.2 to 0.5 masking, comparison between random masking and targeted masking. 

    """
masking = 0.1
while masking <= 0.5:
    # Remove the trailing commas to avoid creating tuples
    randt = AudioDataset(
        csv_file=csv_path, 
        sample_rate=sample_rate, 
        augmentation="specAugment", 
        percent_masked=masking, 
        split="test",
        test_indices=test_indices  # Don't forget to pass test_indices
    )
    
    targt_f1f2 = AudioDataset(
        csv_file=csv_path, 
        sample_rate=sample_rate, 
        augmentation="formantMask",
        formants_masked=("f1", "f2"), 
        percent_masked=masking, 
        split="test",
        test_indices=test_indices
    )
    
    targt_f3f5 = AudioDataset(
        csv_file=csv_path, 
        sample_rate=sample_rate, 
        augmentation="formantMask",
        formants_masked=("f3", "f4", "f5"), 
        percent_masked=masking, 
        split="test",
        test_indices=test_indices
    )

    # Create a dictionary of datasets with their names
    tests = {
        "random": randt,
        "f1f2": targt_f1f2,
        "f3f5": targt_f3f5
    }

    # Iterate through the tests with their names
    for test_name, dataset in tests.items():
        # Create a proper DataLoader for each test dataset
        test_loader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=4, 
            pin_memory=True
        )
        
        accuracy, log_file, acc_file = evaluate_with_logging(
            model=model,
            loader=test_loader,
            test_indices=test_indices,
            device=device,
            output_file=f"{test_name}_0{int(masking*10)}.csv",
            output_dir='model_evaluation_logs'
        )
        
    masking += 0.1

