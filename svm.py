import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load the data
file_path = "formant_data.csv"  # Replace with your CSV file path
data = pd.read_csv(file_path)

# Specify the feature columns (e.g., F1, F2, F3, ...)
feature_columns = [col for col in data.columns if col.startswith("F")]
X = data[feature_columns]

# Preprocess labels for accents and speakers
accent_labels = data["accents"]
speaker_labels = data["speaker"]

# Encode labels
accent_encoder = LabelEncoder()
speaker_encoder = LabelEncoder()

y_accent = accent_encoder.fit_transform(accent_labels)
y_speaker = speaker_encoder.fit_transform(speaker_labels)

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split for accent classification
X_train_accent, X_test_accent, y_train_accent, y_test_accent = train_test_split(
    X_scaled, y_accent, test_size=0.2, random_state=42
)

# Train-test split for speaker classification
X_train_speaker, X_test_speaker, y_train_speaker, y_test_speaker = train_test_split(
    X_scaled, y_speaker, test_size=0.2, random_state=42
)

# Initialize the SVM classifier
svm_accent = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
svm_speaker = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)

# Train the SVM for accent classification
svm_accent.fit(X_train_accent, y_train_accent)
y_pred_accent = svm_accent.predict(X_test_accent)

# Train the SVM for speaker classification
svm_speaker.fit(X_train_speaker, y_train_speaker)
y_pred_speaker = svm_speaker.predict(X_test_speaker)

# Evaluate the models
print("Accent Classification Results:")
print(classification_report(y_test_accent, y_pred_accent, target_names=accent_encoder.classes_))
print(f"Accuracy: {accuracy_score(y_test_accent, y_pred_accent):.2f}")
print(f"Precision: {precision_score(y_test_accent, y_pred_accent):.2f}")
print(f"Recall: {recall_score(y_test_accent, y_pred_accent):.2f}")
print(f"F-1 Score: {f1_score(y_test_accent, y_pred_accent):.2f}")




print("\nSpeaker Classification Results:")
print(classification_report(y_test_speaker, y_pred_speaker, target_names=speaker_encoder.classes_))
print(f"Accuracy: {accuracy_score(y_test_speaker, y_pred_speaker):.2f}")
print(f"Precision: {precision_score(y_test_speaker, y_pred_speaker):.2f}")
print(f"Recall: {recall_score(y_test_speaker, y_pred_speaker):.2f}")
print(f"F-1 Score: {f1_score(y_test_speaker, y_pred_speaker):.2f}")



