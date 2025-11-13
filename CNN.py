# -*- coding: utf-8 -*-
"""
Created on Thu Dec  5 01:12:59 2024

@author: aidan kim
"""
import matplotlib.pyplot as plt
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def show_spectrogram(spectrogram, label=None):
    """
    Display a single spectrogram.
    
    Args:
        spectrogram (np.array): Spectrogram data to visualize.
        label (str, optional): Label of the spectrogram.
    """
    plt.figure(figsize=(10, 6))
    plt.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(label='Amplitude')
    plt.xlabel("Time")
    plt.ylabel("Frequency")
    if label is not None:
        plt.title(f"Spectrogram - Label: {label}")
    else:
        plt.title("Spectrogram")
    plt.show()


# Load spectrogram data
spectrogram_file = "spectrogram_features.json"
with open(spectrogram_file, "r") as f:
    data = json.load(f)

# Prepare features and labels
spectrograms = []
labels = []

for entry in data:
    spectrograms.append(np.array(entry["spectrogram"]))  # Convert to NumPy array
    labels.append(entry["label"])  # Genre label

# Pad or truncate spectrograms
max_time_length = max(s.shape[1] for s in spectrograms)  # Determine maximum time length
padded_spectrograms = []
for s in spectrograms:
    if s.shape[1] < max_time_length:
        padded_spectrogram = np.pad(s, ((0, 0), (0, max_time_length - s.shape[1])), mode="constant")
    else:
        padded_spectrogram = s[:, :max_time_length]
    padded_spectrograms.append(padded_spectrogram)

# Convert to numpy arrays
padded_spectrograms = np.array(padded_spectrograms)
labels = np.array(labels)

# Reshape spectrograms for PyTorch (add channel dimension)
padded_spectrograms = padded_spectrograms[:, np.newaxis, :, :]  # Shape: (samples, 1, n_mels, max_time_length)

# Encode labels
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    padded_spectrograms, labels_encoded, test_size=0.2, random_state=42, stratify=labels_encoded
)

# Custom Dataset class
class SpectrogramDataset(Dataset):
    def __init__(self, spectrograms, labels):
        self.spectrograms = torch.tensor(spectrograms, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.spectrograms[idx], self.labels[idx]

# Create datasets and dataloaders
train_dataset = SpectrogramDataset(X_train, y_train)
test_dataset = SpectrogramDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=80, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=80, shuffle=False)

# Define the CNN model
class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

        # Placeholder for the fully connected layer
        self.fc1 = None
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))

        # Dynamically calculate input size for fully connected layer
        if self.fc1 is None:
            self.fc1 = nn.Linear(x.view(x.size(0), -1).size(1), 128)
            self.fc1.to(x.device)

        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN(num_classes=len(label_encoder.classes_)).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop with loss tracking
epochs = 150
train_loss = []  # List to store average loss for each epoch

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if (batch_idx + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    average_loss = running_loss / len(train_loader)
    train_loss.append(average_loss)  # Store the average loss for this epoch
    print(f"Epoch [{epoch + 1}/{epochs}], Loss: {average_loss:.4f}")

# Plot the training loss
plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs + 1), train_loss, label='Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.grid(True)
plt.show()

# Evaluation
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Classification report
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))

# Save the model
torch.save(model.state_dict(), "cnn_music_genre_classifier.pth")
print("Model saved as cnn_music_genre_classifier.pth")

labels = [1,2,3,4,5]

unique_labels = np.unique(labels)

# Visualize one spectrogram for each label
for label in unique_labels:
    # Find the first spectrogram with the current label
    index = labels.index(label)  # Find index of the first occurrence of this label
    spectrogram_to_show = spectrograms[index]
    
    # Display the spectrogram
    show_spectrogram(spectrogram_to_show, label=label)
    
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Generate the confusion matrix
conf_matrix = confusion_matrix(all_labels, all_preds)

# Plot the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
plt.title("Confusion Matrix")
plt.show()