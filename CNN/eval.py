from sklearn.model_selection import train_test_split
import pandas as pd
import torch
from torch.utils.data import DataLoader
from model import SpectrogramTransformer
from dataloader import AudioDataset
import csv
from datetime import datetime
import os

# Paths and configurations
csv_path = "../undersampled_cvafri_mfa_10_10307.csv"
sample_rate = 16000
batch_size = 16

# Load dataset for splitting
df = pd.read_csv(csv_path)
labels = df["accents"]

# Generate train-test split and indices
train_indices, test_indices = train_test_split(
    range(len(df)), test_size=0.2, random_state=42, stratify=labels
)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize a test dataset to get num_classes
test_dataset = AudioDataset(
    csv_file=csv_path, sample_rate=sample_rate, augmentation=False, split="test", test_indices=test_indices
)

# Model setup
input_dim = 188  # Mel frequency bins
input_time = 186
num_classes = len(test_dataset.class_labels)

# Initialize model and load weights
model = SpectrogramTransformer(input_dim, input_time, num_classes).to(device)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

def evaluate_with_logging(model, loader, test_indices, device, output_file='random_02.csv', output_dir='evaluation_results'):
    """
    test_indices : numpy.ndarray or list
        Original indices from train_test_split for mapping back to original dataset
    """
    model.eval()
    correct, total = 0, 0

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_file_path = os.path.join(output_dir, output_file)
    accuracy_file_path = os.path.join(output_dir, f"accuracy_{timestamp}.txt")

    with torch.no_grad(), open(csv_file_path, 'w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['Original_Dataset_Index', 'Sample_Index', 'Predicted_Class', 'True_Class', 'Correct_Prediction'])

        sample_idx = 0
        for batch in loader:
            inputs, labels = batch
            if len(inputs.shape) == 5:
                inputs = inputs.squeeze(1)
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            true_classes = torch.argmax(labels, dim=1)

            batch_correct = (preds == true_classes)
            correct += batch_correct.sum().item()
            total += labels.size(0)

            for i in range(labels.size(0)):
                writer.writerow([
                    test_indices[sample_idx + i],
                    sample_idx + i,
                    preds[i].item(),
                    true_classes[i].item(),
                    batch_correct[i].item()
                ])

            sample_idx += labels.size(0)

    accuracy = correct / total

    with open(accuracy_file_path, 'w') as acc_file:
        acc_file.write(f"Accuracy: {accuracy:.4f}\n")

    print(f"Evaluation completed. Results saved to: {csv_file_path}")
    print(f"Accuracy saved to: {accuracy_file_path}")
    print(f"Overall accuracy: {accuracy:.4f}")

    return accuracy, csv_file_path, accuracy_file_path

# Run evaluation with different masking configurations
def run_evaluation():
    masking = 0.1
    while masking <= 0.5:
        # Create test datasets with different masking strategies
        randt = AudioDataset(
            csv_file=csv_path, 
            sample_rate=sample_rate, 
            augmentation="specAugment", 
            percent_masked=masking, 
            split="test",
            test_indices=test_indices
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

        tests = {
            "random": randt,
            "f1f2": targt_f1f2,
            "f3f5": targt_f3f5
        }

        for test_name, dataset in tests.items():
            test_loader = DataLoader(
                dataset, 
                batch_size=batch_size, 
                shuffle=False, 
                num_workers=4, 
                pin_memory=True
            )
            
            print(f"\nEvaluating {test_name} masking at {masking:.1f}")
            accuracy, log_file, acc_file = evaluate_with_logging(
                model=model,
                loader=test_loader,
                test_indices=test_indices,
                device=device,
                output_file=f"{test_name}_0{int(masking*10)}.csv",
                output_dir='model_evaluation_logs'
            )
            
        masking += 0.1

if __name__ == "__main__":
    run_evaluation()