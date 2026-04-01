
!pip install medmnist
import medmnist
import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt
import random


# Instantiate the training dataset
training_data = medmnist.dataset.DermaMNIST(
    root="sample_data",
    split='train',
    download=True,
    transform=torchvision.transforms.ToTensor()
)

# Instantiate the validation dataset
val_data = medmnist.dataset.DermaMNIST(
    root="sample_data",
    split='val',
    download=True,
    transform=torchvision.transforms.ToTensor()
)

# Instantiate the test dataset
test_data = medmnist.dataset.DermaMNIST(
    root="sample_data",
    split='test',
    download=True,
    transform=torchvision.transforms.ToTensor()
)

print("MedMNIST Synapse datasets (train, val, test) loaded successfully.")
print(f"Training dataset size: {len(training_data)}")
print(f"Validation dataset size: {len(val_data)}")
print(f"Test dataset size: {len(test_data)}")

# Setting seed
seed=52
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

set_seed(seed)

from torch.utils.data import DataLoader

# Seeding for reproducible results
g = torch.Generator().manual_seed(seed)

batch_size = 64

train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True, generator=g,
                              worker_init_fn=seed_worker, num_workers=2)
val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=2)
test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=2)

from collections import defaultdict

Class_names = ["Actinic keratoses", "Basal cell carcinoma", "Benign keratosis",
               "Dermatofibroma", "Melanoma", "Nevus", "Vascular lesion"]

num_classes = 7
images_per_class = 2

# Dictionary
class_to_indices = defaultdict(list)

# Find samples from each class from training set
for idx, (image, label) in enumerate(training_data):
    label_value = label.item() if hasattr(label, 'item') else label

    # We keep only 2 samples from each class
    if len(class_to_indices[label_value]) < images_per_class:
        class_to_indices[label_value].append(idx)

    # We stop when we find two
    if len(class_to_indices) == num_classes and all(len(indices) >= images_per_class for indices in class_to_indices.values()):
        break

print("Found samples:")
for cls, indices in sorted(class_to_indices.items()):
    print(f"  Class {cls}: {len(indices)} samples")

# Check if we found all classes
if len(class_to_indices) < num_classes:
    print(f"\n Warning: Only found {len(class_to_indices)} out of {num_classes} classes")
    print(f"Missing classes: {set(range(num_classes)) - set(class_to_indices.keys())}")


# Visualize samples
fig, axes = plt.subplots(images_per_class, num_classes, figsize=(14, 4))
fig.suptitle('2 Samples per Class', fontsize=14, fontweight='bold')

for class_id in range(num_classes):
    indices = class_to_indices.get(class_id, [])

    for row in range(images_per_class):
        ax = axes[row, class_id]

        if row < len(indices):
            idx = indices[row]
            image_tensor, label = training_data[idx]
            image_array = image_tensor.numpy()
            image_array_permuted = np.transpose(image_array, (1, 2, 0)) # Permute the dimensions from (C, H, W) to (H, W, C) for matplotlib display
                                                                         # For DermaMNIST, images are (3, 28, 28) -> (28, 28, 3)
            # Plot
            ax.imshow(image_array_permuted)

            # Titles
            if row == 0:
                ax.set_title(f'Class {class_id}\n {Class_names[class_id]}', fontsize=10, fontweight='bold')
        else:
            # No sample found for this class
            ax.text(0.5, 0.5, 'No sample', ha='center', va='center', fontsize=10)
            if row == 0:
                ax.set_title(f'Class {class_id}', fontsize=10, fontweight='bold')

        ax.axis('off')

plt.tight_layout()
plt.show()

training_labels = []

for i in range(len(training_data)):
  training_labels.append(training_data[i][1].item())

unique, counts = np.unique(training_labels, return_counts=True)
total = len(training_labels)
percentages = (counts / total) * 100

# Plot
plt.figure(figsize=(10, 5))
bars = plt.bar(['Akiec', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC'], counts, color=['skyblue', 'green', 'orange', 'red', 'purple', 'brown', 'pink'])

# Add percentages on top of bars
for bar, pct in zip(bars, percentages):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{pct:.1f}%',
             ha='center', va='bottom')

plt.xlabel("Skin Conditions (7 Classes)")
plt.ylabel("Number of image samples")
plt.title("Class Distribution in DermaMNIST Training Set")
plt.show()

val_labels = []

for i in range(len(val_data)):
  val_labels.append(val_data[i][1].item())

unique, counts = np.unique(val_labels, return_counts=True)
total = len(val_labels)
percentages = (counts / total) * 100

# Plot
plt.figure(figsize=(10, 5))
bars = plt.bar(['Akiec', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC'], counts, color=['skyblue', 'green', 'orange', 'red', 'purple', 'brown', 'pink'])

# Add percentages on top of bars
for bar, pct in zip(bars, percentages):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{pct:.1f}%',
             ha='center', va='bottom')

plt.xlabel("Skin Conditions (7 Classes)")
plt.ylabel("Number of image samples")
plt.title("Class Distribution in DermaMNIST Validation Set")
plt.show()

test_labels = []

for i in range(len(test_data)):
  test_labels.append(test_data[i][1].item())

unique, counts = np.unique(test_labels, return_counts=True)
total = len(test_labels)
percentages = (counts / total) * 100

# Plot
plt.figure(figsize=(10, 5))
bars = plt.bar(['Akiec', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'VASC'], counts, color=['skyblue', 'green', 'orange', 'red', 'purple', 'brown', 'pink'])

# Add percentages on top of bars
for bar, pct in zip(bars, percentages):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{pct:.1f}%',
             ha='center', va='bottom')

plt.xlabel("Skin Conditions (7 Classes)")
plt.ylabel("Number of image samples")
plt.title("Class Distribution in DermaMNIST Test Set")
plt.show()

def train_loop(model, dataloader, optimizer, criterion, device):

    model.train() # Βάζουμε το μοντέλο σε training mode

    total_loss = 0
    correct = 0
    total = 0


    # διατρέχουμε τα training δεδομένα
    for batch, (images, labels) in enumerate(dataloader):

        images = images.to(device)
        labels = labels.to(device).squeeze() # Squeeze labels here

        output = model(images) # forward pass (input -> model -> prediction)
        loss = criterion(output, labels) # loss function
        total_loss += loss.item()

        optimizer.zero_grad() # Μηδενίζει τα προηγούμενα gradients
        loss.backward() # Backpropagation
        optimizer.step() # Parameter update

        # Optional: κρατάμε τις σωστές προβλέψεις για να υπολογίσουμε το Accuracy
        preds = output.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if batch % 100 == 0:
          current = batch * dataloader.batch_size + len(images)
          print(f"loss: {loss.item():>7f}  [{current:>5d}/{len(dataloader.dataset):>5d}]")


    return total_loss / len(dataloader), correct / total

def test_loop(model, dataloader, criterion, device):

    model.eval() # Βαζουμε το μοντέλο σε evaluation mode (πχ δεν θα εφαρμοστεί dropout)
    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad(): # Δεν χρειαζόμαστε τα gradients κατά την αξιολόγηση. Επιταχύνει την διαδικασία.
        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device).squeeze() # Squeeze labels here

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # Optional: κρατάμε τις προβλέψεις ώστε να υπολογίσουμε διάφορες μετρικές αξιολόγησης
            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())


    avg_loss = total_loss / len(dataloader) # loss per batch
    accuracy = correct / total

    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Calculate class weights due to class imbalance
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(training_labels),
    y=training_labels
)

print(f"Original weights: {class_weights}")

# Soften with cube root
class_weights = np.power(class_weights, 1/3)

print(f"Softened weights: {class_weights}")

class_weights = torch.FloatTensor(class_weights).to(device)

"""## 1.) Simple CNN Architecture (without regularization/normalization)
- Training setup (lr=1e-3, no weight decay, no dropout, no BatchNorm)
- Adam optimizer

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.metrics import f1_score
import seaborn as sns

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, # 3 channel γιατί έχουμε rgb εικόνες
                               out_channels=32, # πόσα φίλτρα
                               kernel_size=3, # 3 * 3
                               padding=1
                               )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # μετα απο ενα convolutional layer θα έχουμε: ((input_size - kernel size + 2 * padding) / stride) + 1
        # (28 - 3 + 2*1) / 1 + 1 = 28
        # output size: [batch, 32, 28, 28]

        # μετά το max pooling: 28/2 = 14
        # οποτε outpute: [batch, 32, 14, 14]

        # μετα το 2ο conv layer: (14−3+2∗1)/1+1=14
        # shape: [batch, 64, 14, 14]

        # μετα το 2ο max pool: 14 / 2 = 7
        # shape: [batch, 64, 7, 7]

        # μετα το 3ο conv layer: (7−3+2∗1)/1+1=7
        # shape: [batch, 128, 7, 7]

        # μετα το 3ο max pool: 7 / 2 = 3.5 -> 3
        # shape: [batch, 128, 3, 3]

        # άρα 128 channels, 3, 3 -> flatten 128*3*3

        flatten_dim = 128 * 3 * 3
        self.fc1 = nn.Linear(flatten_dim, 7)

    def forward(self, x):

        # το input έχει μορφη (batch, 3, 28, 28)


        x = self.conv1(x) # [batch, 32, 28, 28]
        x = F.relu(x)
        x = self.pool(x)  # [batch, 32, 14, 14]

        x = self.conv2(x) # [batch, 64, 14, 14]
        x = F.relu(x)
        x = self.pool(x)  # [batch, 64, 7, 7]

        x = self.conv3(x) # [batch, 128, 7, 7]
        x = F.relu(x)
        x = self.pool(x) #  [batch, 128, 3, 3]

        x = x.flatten(1) #  preserves batch dimension, flattens the rest

        x = self.fc1(x)
        return x

# Train and Test criterion
criterion_train = nn.CrossEntropyLoss(weight=class_weights.to(device))
criterion_test = nn.CrossEntropyLoss()

set_seed(seed)

epochs = 45
learning_rate = 1e-3

best_val_accuracy = 0

# Initialize dictionary for results
all_results_simple = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

print(f'Training SimpleCNN')

model = SimpleCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      all_results_simple['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_simple['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      all_results_simple['history']['val_loss'].append(val_loss)                # Save to dictionary
      all_results_simple['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         all_results_simple['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

best_model = SimpleCNN().to(device)
best_model.load_state_dict(torch.load('best_model.pth'))

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
all_results_simple['test_loss'] = test_loss
all_results_simple['test_accuracy'] = test_accuracy

all_results_simple['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
all_results_simple['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

# Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(all_results_simple['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(all_results_simple['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Simple CNN)', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(all_results_simple['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(all_results_simple['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Simple CNN)', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Simple CNN)\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## 2.) CNN with Batch Normalization
- BatchNorm after every Conv2D
- Dropout=0
- lr=5e-4, weight_decay=0
"""

class BatchNorm_DropoutCNN(nn.Module):
    def __init__(self, dropout_p=0):
        super(BatchNorm_DropoutCNN, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, # 3 channel γιατί έχουμε rgb εικόνες
                               out_channels=32, # πόσα φίλτρα
                               kernel_size=3, # 3 * 3
                               padding=1
                               )

        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.dropout = nn.Dropout(dropout_p)

        # μετα απο ενα convolutional layer θα έχουμε: ((input_size - kernel size + 2 * padding) / stride) + 1
        # (28 - 3 + 2*1) / 1 = 28
        # output size: [batch, 32, 28, 28]

        # μετά το max pooling: 28/2 = 14
        # οποτε outpute: [batch, 32, 14, 14]

        # μετα το 2ο conv layer: (14−3+2∗1)/1+1=14
        # shape: [batch, 64, 14, 14]

        # μετα το 2ο max pool: 14 / 2 = 7
        # shape: [batch, 64, 7, 7]

        # άρα 64 channels, 7, 7 -> flatten 64*7*7

        flatten_dim = 128 * 3 * 3
        self.fc1 = nn.Linear(flatten_dim, 7)

    def forward(self, x):

        # το input έχει μορφη (batch, 3, 28, 28)


        x = self.conv1(x) # [batch, 32, 28, 28]
        x = self.bn1(x)   # Batch Norm
        x = F.relu(x)
        x = self.pool(x)  # [batch, 32, 14, 14]

        x = self.conv2(x) # [batch, 64, 14, 14]
        x = self.bn2(x)   # Batch Norm
        x = F.relu(x)
        x = self.pool(x)  # [batch, 64, 7, 7]

        x = self.conv3(x) # [batch, 128, 7, 7]
        x = self.bn3(x)   # Batch Norm
        x = F.relu(x)
        x = self.pool(x) #  [batch, 128, 3, 3]

        x = x.flatten(1) #  preserves batch dimension, flattens the rest

        x = self.dropout(x) # disables a percentage of nodes

        x = self.fc1(x)
        return x

print(model)

set_seed(seed)

epochs = 45
learning_rate = 5e-4

best_val_accuracy = 0

# Initialize dictionary for results
all_results_batchnorm = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

print(f'Training with Batch Normalization')

model = BatchNorm_DropoutCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      all_results_batchnorm['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_batchnorm['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      all_results_batchnorm['history']['val_loss'].append(val_loss)                # Save to dictionary
      all_results_batchnorm['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         all_results_batchnorm['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

best_model = BatchNorm_DropoutCNN().to(device)
best_model.load_state_dict(torch.load('best_model.pth'))

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
all_results_batchnorm['test_loss'] = test_loss
all_results_batchnorm['test_accuracy'] = test_accuracy

all_results_batchnorm['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
all_results_batchnorm['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

# Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(all_results_batchnorm['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(all_results_batchnorm['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title('Training and Validation Loss (Batch Normalization)', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(all_results_batchnorm['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(all_results_batchnorm['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Batch Normalization)', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Batch Normalization)\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## 3.) CNN with Batch Normalization & Dropout
- Different percentages for Dropout (0.2, 0.5, 0.7)
- lr=5e-4, weight_decay=0


"""

set_seed(seed)

epochs = 45
learning_rate = 5e-4
dropout_p = [0.2, 0.5, 0.7]

all_results_dropout = {} # Initialize dictionary for results

for p in dropout_p:

  best_val_accuracy = 0

  all_results_dropout[p] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with dropout {p}')

  model = BatchNorm_DropoutCNN(dropout_p = p).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      all_results_dropout[p]['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_dropout[p]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      all_results_dropout[p]['history']['val_loss'].append(val_loss)                # Save to dictionary
      all_results_dropout[p]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         all_results_dropout[p]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = BatchNorm_DropoutCNN(dropout_p = p).to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  all_results_dropout[p]['test_loss'] = test_loss
  all_results_dropout[p]['test_accuracy'] = test_accuracy

  all_results_dropout[p]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  all_results_dropout[p]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(all_results_dropout[p]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(all_results_dropout[p]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Dropout p={p})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(all_results_dropout[p]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(all_results_dropout[p]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Dropout p={p})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Dropout p={p})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## 4.) CNN with Batch Normalization and Weight Decay
- dropout=0
- weight decay = [1e-4, 1e-3 και 1e-2]
"""

set_seed(seed)

epochs = 45
learning_rate = 5e-4
weight_decay = [1e-4, 1e-3, 1e-2]

all_results_batchnorm_wd = {} # Initialize dictionary for results

for wd in weight_decay:

  best_val_accuracy = 0

  all_results_batchnorm_wd[wd] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with Batch Normalization and Weight Decay (wd={wd})')

  model = BatchNorm_DropoutCNN().to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=wd)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      all_results_batchnorm_wd[wd]['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_batchnorm_wd[wd]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      all_results_batchnorm_wd[wd]['history']['val_loss'].append(val_loss)                # Save to dictionary
      all_results_batchnorm_wd[wd]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         all_results_batchnorm_wd[wd]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = BatchNorm_DropoutCNN().to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  all_results_batchnorm_wd[wd]['test_loss'] = test_loss
  all_results_batchnorm_wd[wd]['test_accuracy'] = test_accuracy

  all_results_batchnorm_wd[wd]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  all_results_batchnorm_wd[wd]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(all_results_batchnorm_wd[wd]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(all_results_batchnorm_wd[wd]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Batch Normalization and Weight Decay={wd})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(all_results_batchnorm_wd[wd]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(all_results_batchnorm_wd[wd]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Batch Normalization and Weight Decay={wd})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Batch Normalization and Weight Decay={wd})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## 5.) Simple CNN with Weight Decay
- dropout=0
- weight decay = [1e-4, 1e-3 και 1e-2]
"""

set_seed(seed)

epochs = 45
learning_rate = 1e-3
weight_decay = [1e-4, 1e-3, 1e-2]

all_results_simple_wd = {} # Initialize dictionary for results

for wd in weight_decay:

  best_val_accuracy = 0

  all_results_simple_wd[wd] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with Simple CNN and Weight Decay (wd={wd})')

  model = SimpleCNN().to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=wd)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      all_results_simple_wd[wd]['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_simple_wd[wd]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      all_results_simple_wd[wd]['history']['val_loss'].append(val_loss)                # Save to dictionary
      all_results_simple_wd[wd]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         all_results_simple_wd[wd]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = SimpleCNN().to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  all_results_simple_wd[wd]['test_loss'] = test_loss
  all_results_simple_wd[wd]['test_accuracy'] = test_accuracy

  all_results_simple_wd[wd]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  all_results_simple_wd[wd]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(all_results_simple_wd[wd]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(all_results_simple_wd[wd]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Simple CNN and Weight Decay={wd})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(all_results_simple_wd[wd]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(all_results_simple_wd[wd]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Simple CNN and Weight Decay={wd})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Simple CNN and Weight Decay={wd})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## 6.) CNN with BatchNorm + Dropout + Weight Decay
- Dropout = [0.2, 0.5, 0.7]
- Weight Decay = [1e-4]
- Learning rate = 1e-4 (Lower learning rate to compensate for the regularization effects)
"""

set_seed(seed)

epochs = 45
learning_rate = 1e-4
dropout_p = [0.2, 0.5, 0.7]
wd = 1e-4

all_results_bn_dropout_wd = {} # Initialize dictionary for results

for p in dropout_p:

  best_val_accuracy = 0

  all_results_bn_dropout_wd[p] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with dropout {p}')

  model = BatchNorm_DropoutCNN(dropout_p = p).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=wd)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      all_results_bn_dropout_wd[p]['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_bn_dropout_wd[p]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      all_results_bn_dropout_wd[p]['history']['val_loss'].append(val_loss)                # Save to dictionary
      all_results_bn_dropout_wd[p]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         all_results_bn_dropout_wd[p]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = BatchNorm_DropoutCNN(dropout_p = p).to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  all_results_bn_dropout_wd[p]['test_loss'] = test_loss
  all_results_bn_dropout_wd[p]['test_accuracy'] = test_accuracy

  all_results_bn_dropout_wd[p]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  all_results_bn_dropout_wd[p]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(all_results_bn_dropout_wd[p]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(all_results_bn_dropout_wd[p]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Dropout p={p}, Weight Decay={wd})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(all_results_bn_dropout_wd[p]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(all_results_bn_dropout_wd[p]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Dropout p={p}, Weight Decay={wd})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Dropout p={p}, Weight Decay={wd})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

import pandas as pd

# Combine all results into one list
all_experiments = []

row = {
    'Model Type': 'Simple CNN - lr=1e-3',
    'Test Acc': all_results_simple['test_accuracy'] * 100,
    'Balanced Acc': all_results_simple['balanced_accuracy'] * 100,
    'Train-Val Gap': all_results_simple['train-val_gap'] * 100,
    'F1 Macro': all_results_simple['f1_Macro'] * 100
}
all_experiments.append(row)

row = {
    'Model Type': 'BatchNorm - lr=5e-4',
    'Test Acc': all_results_batchnorm['test_accuracy'] * 100,
    'Balanced Acc': all_results_batchnorm['balanced_accuracy'] * 100,
    'Train-Val Gap': all_results_batchnorm['train-val_gap'] * 100,
    'F1 Macro': all_results_batchnorm['f1_Macro'] * 100
}
all_experiments.append(row)

for p in dropout_p:
    row = {
        'Model Type': f'BatchNorm + Dropout {p} - lr=5e-4',
        'Test Acc': all_results_dropout[p]['test_accuracy'] * 100,
        'Balanced Acc': all_results_dropout[p]['balanced_accuracy'] * 100,
        'Train-Val Gap': all_results_dropout[p]['train-val_gap'] * 100,
        'F1 Macro': all_results_dropout[p]['f1_Macro'] * 100
    }
    all_experiments.append(row)

for wd in weight_decay:
    row = {
        'Model Type': f'BatchNorm + Weight Decay {wd} - lr=5e-4',
        'Test Acc': all_results_batchnorm_wd[wd]['test_accuracy'] * 100,
        'Balanced Acc': all_results_batchnorm_wd[wd]['balanced_accuracy'] * 100,
        'Train-Val Gap': all_results_batchnorm_wd[wd]['train-val_gap'] * 100,
        'F1 Macro': all_results_batchnorm_wd[wd]['f1_Macro'] * 100
    }
    all_experiments.append(row)

for wd in weight_decay:
    row = {
        'Model Type': f'Simple CNN + Weight Decay {wd} - lr=1e-3',
        'Test Acc': all_results_simple_wd[wd]['test_accuracy'] * 100,
        'Balanced Acc': all_results_simple_wd[wd]['balanced_accuracy'] * 100,
        'Train-Val Gap': all_results_simple_wd[wd]['train-val_gap'] * 100,
        'F1 Macro': all_results_simple_wd[wd]['f1_Macro'] * 100
    }
    all_experiments.append(row)

for p in dropout_p:
    row = {
        'Model Type': f'BatchNorm + Dropout {p} + Weight Decay 1e-4 - lr=1e-4',
        'Test Acc': all_results_bn_dropout_wd[p]['test_accuracy'] * 100,
        'Balanced Acc': all_results_bn_dropout_wd[p]['balanced_accuracy'] * 100,
        'Train-Val Gap': all_results_bn_dropout_wd[p]['train-val_gap'] * 100,
        'F1 Macro': all_results_bn_dropout_wd[p]['f1_Macro'] * 100
    }
    all_experiments.append(row)

# Create DataFrame
comparison_df = pd.DataFrame(all_experiments)

# Style
styled_comparison = comparison_df.style.format({
    'Train Acc': '{:.2f}%',
    'Val Acc': '{:.2f}%',
    'Test Acc': '{:.2f}%',
    'Balanced Acc': '{:.2f}%',
    'Train-Val Gap': '{:.2f}%',
    'F1 Macro': '{:.2f}%'
}).background_gradient(subset=['Test Acc', 'Balanced Acc', 'F1 Macro'], cmap='Greens')\
  .background_gradient(subset=['Train-Val Gap'], cmap='RdYlGn_r')\
  .set_caption(f'Complete Model Comparison - All Experiments (seed({seed}))')

display(styled_comparison)

"""# Learning Rates Experimentation

## Simple CNN
- Understanding baseline CNN's sensitivity to different learning rate values
- Learning rate = [1e-4, 5e-4, 5e-3]
"""

set_seed(seed)

epochs = 45
learning_rate = [1e-4, 5e-4, 5e-3]

LRE_results_simple = {} # Initialize dictionary for results

for lr in learning_rate:

  best_val_accuracy = 0

  LRE_results_simple[lr] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with dropout {p}')

  model = SimpleCNN().to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      LRE_results_simple[lr]['history']['train_loss'].append(train_loss)            # Save to dictionary
      LRE_results_simple[lr]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      LRE_results_simple[lr]['history']['val_loss'].append(val_loss)                # Save to dictionary
      LRE_results_simple[lr]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         LRE_results_simple[lr]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = SimpleCNN().to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  LRE_results_simple[lr]['test_loss'] = test_loss
  LRE_results_simple[lr]['test_accuracy'] = test_accuracy

  LRE_results_simple[lr]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  LRE_results_simple[lr]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(LRE_results_simple[lr]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(LRE_results_simple[lr]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Learning rate={lr})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(LRE_results_simple[lr]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(LRE_results_simple[lr]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Learning rate={lr})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Learning rate={lr})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## Batch Normalization Only
- We want to test if lower learning rate fixes the overfitting problem
- Learning rate from 5e-4 to 1e-4
"""

set_seed(seed)

epochs = 45
learning_rate = 1e-4

best_val_accuracy = 0

# Initialize dictionary for results
LRE_results_batchnorm = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

print(f'Training with Batch Normalization')

model = BatchNorm_DropoutCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      LRE_results_batchnorm['history']['train_loss'].append(train_loss)            # Save to dictionary
      LRE_results_batchnorm['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      LRE_results_batchnorm['history']['val_loss'].append(val_loss)                # Save to dictionary
      LRE_results_batchnorm['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         LRE_results_batchnorm['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

best_model = BatchNorm_DropoutCNN().to(device)
best_model.load_state_dict(torch.load('best_model.pth'))

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
LRE_results_batchnorm['test_loss'] = test_loss
LRE_results_batchnorm['test_accuracy'] = test_accuracy

LRE_results_batchnorm['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
LRE_results_batchnorm['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes


# Training & Validation Curves and Confusion Matrix

# figure with 2 subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Train and Validation Loss curves
ax1.plot(LRE_results_batchnorm['history']['train_loss'], label='Train Loss', linewidth=2)
ax1.plot(LRE_results_batchnorm['history']['val_loss'], label='Validation Loss', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Training and Validation Loss (Batch Normalization)', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Train and Validation Accuracy curves
ax2.plot(LRE_results_batchnorm['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
ax2.plot(LRE_results_batchnorm['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title(f'Training and Validation Accuracy (Batch Normalization)', fontsize=14)
ax2.legend()
ax2.grid(True, alpha=0.3)


# Calculate confusion matrix
cm = confusion_matrix(test_labels, test_preds)

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
            cbar_kws={'label': 'Count'})
plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
plt.ylabel('True Label', fontsize=12, fontweight='bold')
plt.title(f'Confusion Matrix (Batch Normalization)\nTest Accuracy: {test_accuracy*100:.2f}%',
          fontsize=14, fontweight='bold')

"""## Batch Normalization & Dropout = [0.5, 0.7]
- Test if lower learning rate improves accuracy while maintaining great generalization
- Learning rate from 5e-4 to 1e-4
- Heavy regularization often requires lower learning rate
"""

set_seed(seed)

epochs = 45
learning_rate = 1e-4
dropout_p =  [0.5, 0.7]

LRE_results_bn_dropout = {} # Initialize dictionary for results

for p in dropout_p:

  best_val_accuracy = 0

  LRE_results_bn_dropout[p] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with dropout {p}')

  model = BatchNorm_DropoutCNN(dropout_p=p).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      LRE_results_bn_dropout[p]['history']['train_loss'].append(train_loss)            # Save to dictionary
      LRE_results_bn_dropout[p]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      LRE_results_bn_dropout[p]['history']['val_loss'].append(val_loss)                # Save to dictionary
      LRE_results_bn_dropout[p]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         LRE_results_bn_dropout[p]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = BatchNorm_DropoutCNN(dropout_p=p).to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  LRE_results_bn_dropout[p]['test_loss'] = test_loss
  LRE_results_bn_dropout[p]['test_accuracy'] = test_accuracy

  LRE_results_bn_dropout[p]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  LRE_results_bn_dropout[p]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(LRE_results_bn_dropout[p]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(LRE_results_bn_dropout[p]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (BatchNorm + Dropout p={p})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(LRE_results_bn_dropout[p]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(LRE_results_bn_dropout[p]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (BatchNorm + Dropout p={p})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (BatchNorm + Dropout p={p})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## Simple CNN & Weight Decay
- We want to test if lower learning rate will yield better results
- Weight Decay = [1e-4, 1e-3 και 1e-2]
- Learning rate from 1e-3 to 1e-4
"""

set_seed(seed)

epochs = 45
learning_rate = 1e-4
weight_decay = [1e-4, 1e-3, 1e-2]

LRE_results_simple_wd = {} # Initialize dictionary for results

for wd in weight_decay:

  best_val_accuracy = 0

  LRE_results_simple_wd[wd] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with Simple CNN and Weight Decay (wd={wd})')

  model = SimpleCNN().to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=wd)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      LRE_results_simple_wd[wd]['history']['train_loss'].append(train_loss)            # Save to dictionary
      LRE_results_simple_wd[wd]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      LRE_results_simple_wd[wd]['history']['val_loss'].append(val_loss)                # Save to dictionary
      LRE_results_simple_wd[wd]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         LRE_results_simple_wd[wd]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = SimpleCNN().to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  LRE_results_simple_wd[wd]['test_loss'] = test_loss
  LRE_results_simple_wd[wd]['test_accuracy'] = test_accuracy

  LRE_results_simple_wd[wd]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  LRE_results_simple_wd[wd]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(LRE_results_simple_wd[wd]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(LRE_results_simple_wd[wd]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Simple CNN and Weight Decay={wd})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(LRE_results_simple_wd[wd]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(LRE_results_simple_wd[wd]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Simple CNN and Weight Decay={wd})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Simple CNN and Weight Decay={wd})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## BatchNorm & Dropout & Weight Decay
- Dropout = [0.2, 0.5, 0.7]
- Weight Decay = [1e-4]
- Learning rate = 1e-3 (Test if higher learning rate yields better results)
"""

set_seed(seed)

epochs = 45
learning_rate = 1e-3
dropout_p = [0.2, 0.5, 0.7]
wd = 1e-4

LRE_results_bn_dropout_wd = {} # Initialize dictionary for results

for p in dropout_p:

  best_val_accuracy = 0

  LRE_results_bn_dropout_wd[p] = {
    'history': {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],

     },
    'test_loss': None,
    'test_accuracy': None,
    'balanced_accuracy': None,
    'train-val_gap': None,
    'f1_Macro': None
  }

  print(f'Training with dropout {p}')

  model = BatchNorm_DropoutCNN(dropout_p = p).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=wd)

  for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = train_loop(model, train_dataloader, optimizer, criterion_train, device)
      LRE_results_bn_dropout_wd[p]['history']['train_loss'].append(train_loss)            # Save to dictionary
      LRE_results_bn_dropout_wd[p]['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels = test_loop(model, val_dataloader, criterion_test, device)
      LRE_results_bn_dropout_wd[p]['history']['val_loss'].append(val_loss)                # Save to dictionary
      LRE_results_bn_dropout_wd[p]['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         LRE_results_bn_dropout_wd[p]['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model.state_dict(), 'best_model.pth')

  best_model = BatchNorm_DropoutCNN(dropout_p = p).to(device)
  best_model.load_state_dict(torch.load('best_model.pth'))

  # Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
  test_loss, test_accuracy, test_preds, test_labels = test_loop(best_model, test_dataloader, criterion_test, device)
  LRE_results_bn_dropout_wd[p]['test_loss'] = test_loss
  LRE_results_bn_dropout_wd[p]['test_accuracy'] = test_accuracy

  LRE_results_bn_dropout_wd[p]['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
  LRE_results_bn_dropout_wd[p]['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')         # Average f1 accross all classes

  #print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
  #print(f"Balanced Accuracy: {balanced_accuracy:.4f} ({balanced_accuracy*100:.2f}%)\n")


  # Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(LRE_results_bn_dropout_wd[p]['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(LRE_results_bn_dropout_wd[p]['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Dropout p={p}, Weight Decay={wd})', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(LRE_results_bn_dropout_wd[p]['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(LRE_results_bn_dropout_wd[p]['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Dropout p={p}, Weight Decay={wd})', fontsize=14)
  ax2.legend()
  ax2.grid(True, alpha=0.3)


  # Calculate confusion matrix
  cm = confusion_matrix(test_labels, test_preds)

  # Plot confusion matrix
  plt.figure(figsize=(10, 8))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], yticklabels=['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
                cbar_kws={'label': 'Count'})
  plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
  plt.ylabel('True Label', fontsize=12, fontweight='bold')
  plt.title(f'Confusion Matrix (Dropout p={p}, Weight Decay={wd})\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

# Combine all results into one list
all_experiments = []

for lr in [1e-4, 5e-4, 5e-3]:
    row = {
        'Model Type': f'SimpleCNN - Learning rate = {lr}',
        'Test Acc': LRE_results_simple[lr]['test_accuracy'] * 100,
        'Balanced Acc': LRE_results_simple[lr]['balanced_accuracy'] * 100,
        'Train-Val Gap': LRE_results_simple[lr]['train-val_gap'] * 100,
        'F1 Macro': LRE_results_simple[lr]['f1_Macro'] * 100
    }
    all_experiments.append(row)

row = {
    'Model Type': f'BatchNorm - Learning rate = 1e-4',
    'Test Acc': LRE_results_batchnorm['test_accuracy'] * 100,
    'Balanced Acc': LRE_results_batchnorm['balanced_accuracy'] * 100,
    'Train-Val Gap': LRE_results_batchnorm['train-val_gap'] * 100,
    'F1 Macro': LRE_results_batchnorm['f1_Macro'] * 100
}
all_experiments.append(row)

for p in [0.5, 0.7]:
    row = {
        'Model Type': f'BatchNorm + Dropout {p} - Learning rate = 1e-4',
        'Test Acc': LRE_results_bn_dropout[p]['test_accuracy'] * 100,
        'Balanced Acc': LRE_results_bn_dropout[p]['balanced_accuracy'] * 100,
        'Train-Val Gap': LRE_results_bn_dropout[p]['train-val_gap'] * 100,
        'F1 Macro': LRE_results_bn_dropout[p]['f1_Macro'] * 100
    }
    all_experiments.append(row)

for wd in [1e-4, 1e-3, 1e-2]:
    row = {
        'Model Type': f'Simple CNN + Weight Decay {wd} - Leanring rate = 1e-4',
        'Test Acc': LRE_results_simple_wd[wd]['test_accuracy'] * 100,
        'Balanced Acc': LRE_results_simple_wd[wd]['balanced_accuracy'] * 100,
        'Train-Val Gap': LRE_results_simple_wd[wd]['train-val_gap'] * 100,
        'F1 Macro': LRE_results_simple_wd[wd]['f1_Macro'] * 100
    }
    all_experiments.append(row)


for p in [0.2, 0.5, 0.7]:
    row = {
        'Model Type': f'BatchNorm + Dropout {p} + Weight Decay 1e-4 - lr=1e-3',
        'Test Acc': LRE_results_bn_dropout_wd[p]['test_accuracy'] * 100,
        'Balanced Acc': LRE_results_bn_dropout_wd[p]['balanced_accuracy'] * 100,
        'Train-Val Gap': LRE_results_bn_dropout_wd[p]['train-val_gap'] * 100,
        'F1 Macro': LRE_results_bn_dropout_wd[p]['f1_Macro'] * 100
    }
    all_experiments.append(row)

# Create DataFrame
comparison_df = pd.DataFrame(all_experiments)

# Style
styled_comparison = comparison_df.style.format({
    'Train Acc': '{:.2f}%',
    'Val Acc': '{:.2f}%',
    'Test Acc': '{:.2f}%',
    'Balanced Acc': '{:.2f}%',
    'Train-Val Gap': '{:.2f}%',
    'F1 Macro': '{:.2f}%'
}).background_gradient(subset=['Test Acc', 'Balanced Acc', 'F1 Macro'], cmap='Greens')\
  .background_gradient(subset=['Train-Val Gap'], cmap='RdYlGn_r')\
  .set_caption(f'Complete Model Comparison - All Experiments (seed({seed}))')

display(styled_comparison)