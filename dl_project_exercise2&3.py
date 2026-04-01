
!pip install medmnist
import medmnist
import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt
import random
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.metrics import f1_score
import seaborn as sns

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

Custom_Transforms = {
    'train': transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),                           # Add rotation
        transforms.ColorJitter(brightness=0.1, contrast=0.1),    # Add color jitter
        transforms.ToTensor(),
    ]),
    'test': transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
    ])
}

# Pretrained model transforms (includes normalization)
Pretrained_Transforms = {
    'train': transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],        # ResNet18 expects normalized images
                           std=[0.229, 0.224, 0.225]),
    ]),
    'test': transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
}

DeiT_tiny_Transforms = {
    'train': transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],        # DeiT-tiny expects normalized images
                           std=[0.229, 0.224, 0.225]),
    ]),
    'test': transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
}
# Function for creating dataloaders

def create_dataloaders(transform_type='custom', batch_size=64, seed=42):

    # Select transforms
    if transform_type == 'custom':
        transforms_dict = Custom_Transforms
    elif transform_type == 'pretrained':
        transforms_dict = Pretrained_Transforms
    elif transform_type == 'DeiT-tiny':
        transforms_dict = DeiT_tiny_Transforms
    else:
        raise ValueError("transform_type must be 'custom' or 'pretrained'")

    # Load datasets
    training_data = medmnist.dataset.DermaMNIST(root="sample_data",
                              split='train',
                             transform=transforms_dict['train'],
                             download=True)

    val_data = medmnist.dataset.DermaMNIST(root="sample_data",
                              split='val',
                             transform=transforms_dict['test'],
                             download=True)

    test_data = medmnist.dataset.DermaMNIST(root="sample_data",
                              split='test',
                             transform=transforms_dict['test'],
                             download=True)

    # Create dataloaders
    g = torch.Generator().manual_seed(seed)

    train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True, generator=g, worker_init_fn=seed_worker, num_workers=2)
    val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=2)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=2)

    print("MedMNIST Derma datasets (train, val, test) loaded successfully.")
    print(f"Training dataset size: {len(training_data)}")
    print(f"Validation dataset size: {len(val_data)}")
    print(f"Test dataset size: {len(test_data)}")

    return training_data, val_data, test_data, train_dataloader, val_dataloader, test_dataloader

training_data, val_data, test_data, train_dataloader, val_dataloader, test_dataloader = create_dataloaders(transform_type='custom', batch_size=64, seed=seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Calculate class weights due to class imbalance
from sklearn.utils.class_weight import compute_class_weight

training_labels = [labels.item() for _, labels in training_data] # Extract the scalar value

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(training_labels),
    y=training_labels
)

print(f"Original weights: {class_weights}")

# Soften with square root
class_weights = np.power(class_weights, 1/3)

print(f"Softened weights: {class_weights}")

class_weights = torch.FloatTensor(class_weights).to(device)

# One function for both training and inference/evaluation

def run_loop(model, dataloader, optimizer, criterion, device, train=True):

    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []

    for batch, (images, labels) in enumerate(dataloader):

        images = images.to(device)
        labels = labels.to(device).squeeze() # Squeeze the labels here to make them 1D

        if train:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                outputs = model(images)
                loss = criterion(outputs, labels)

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if train and batch % 100 == 0:
            current = batch * dataloader.batch_size + len(images)
            print(f"[TRAIN] loss: {loss.item():.4f} ({current}/{len(dataloader.dataset)})")

        if not train:
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Save probabilities
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    # return values based on if train is true or not

    if train:
        return avg_loss, accuracy
    else:
        return avg_loss, accuracy, np.array(all_preds), np.array(all_labels), np.array(all_probs)

!pip install grad-cam
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image

# Grad-CAM functions

CLASS_NAMES = ["Actinic keratoses", "Basal cell carcinoma", "Benign keratosis",
               "Dermatofibroma", "Melanoma", "Nevus", "Vascular lesion"]


# Denormalize eimage for visualization
def denormalize_image(image, mean, std):

    img_np = image.cpu().permute(1, 2, 0).numpy()

    # Denormalize (reverse the normalization)
    mean = np.array(mean)
    std = np.array(std)
    img_np = img_np * std + mean
    img_np = np.clip(img_np, 0, 1)

    return img_np


# Apply GradCAM to a single image
def apply_gradcam(model, image, target_layer, device='cpu'):

    model.eval()
    input_tensor = image.unsqueeze(0).to(device)

    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor)[0]

    return grayscale_cam

# Find images from test set, one that was correctly classified with high confidence and one that was incorrectly classified
def find_representative_images(test_dataloader, test_preds, test_labels, test_probs,
                              num_per_class=2, seed=seed):

    set_seed(seed)
    results = {i: {'correct': [], 'incorrect': []} for i in range(len(CLASS_NAMES))}

    # Select indices for correct and incorrect classification
    needed_indices = set()
    index_map = {}  # Maps idx -> (class, type)

    for c in range(len(CLASS_NAMES)):
        # Top N correct by confidence
        correct = np.where((test_labels == c) & (test_preds == c))[0]
        if len(correct) > 0:
            top = correct[np.argsort(test_probs[correct, c])[::-1][:num_per_class]]
            for idx in top:
                needed_indices.add(idx)
                index_map[idx] = (c, 'correct')

        # 1 random incorrect
        incorrect = np.where((test_labels == c) & (test_preds != c))[0]
        if len(incorrect) > 0:
            idx = np.random.choice(incorrect)
            needed_indices.add(idx)
            index_map[idx] = (c, 'incorrect')

    # Get only needed images
    images_dict = {}
    current_idx = 0
    for images, _ in test_dataloader:
        for i in range(images.size(0)):
            if current_idx in needed_indices:
                images_dict[current_idx] = images[i]
            current_idx += 1
            if len(images_dict) == len(needed_indices):
                break
        if len(images_dict) == len(needed_indices):
            break

    # Build results
    for idx, (class_idx, pred_type) in index_map.items():
        example = {
            'idx': idx,
            'image': images_dict[idx],
            'label': int(test_labels[idx]),
            'pred': int(test_preds[idx]),
            'conf': float(test_probs[idx, test_preds[idx]])
        }
        results[class_idx][pred_type].append(example)

    return results

def gradcam_analysis(model, test_dataloader, test_preds, test_labels, test_probs,
                          target_layer, device='cpu',
                          mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]):

    # Shows correct and incorrect side by side for each class

    representative_images = find_representative_images(
        test_dataloader, test_preds, test_labels, test_probs, num_per_class=1)

    # 7 classes × 2 examples (correct + incorrect) = 14 rows
    fig, axes = plt.subplots(14, 3, figsize=(12, 48))

    row = 0

    for c in range(7):
        # Correct example
        if len(representative_images[c]['correct']) > 0:
            ex = representative_images[c]['correct'][0]

            cam = apply_gradcam(model, ex['image'], target_layer, device)
            img = denormalize_image(ex['image'], mean, std)
            overlay = show_cam_on_image(img, cam, use_rgb=True)

            axes[row, 0].imshow(img)
            axes[row, 0].set_title(f"{CLASS_NAMES[c]} - Correct",
                                  fontsize=10, color='green', weight='bold')
            axes[row, 0].axis('off')

            axes[row, 1].imshow(cam, cmap='jet')
            axes[row, 1].axis('off')

            axes[row, 2].imshow(overlay)
            axes[row, 2].set_title(f'{ex["conf"]:.0%}', fontsize=10)
            axes[row, 2].axis('off')
        else:
            for i in range(3):
                axes[row, i].text(0.5, 0.5, 'No correct example',
                                 ha='center', va='center', fontsize=9)
                axes[row, i].axis('off')

        row += 1

        # Incorrect example
        if len(representative_images[c]['incorrect']) > 0:
            ex = representative_images[c]['incorrect'][0]

            cam = apply_gradcam(model, ex['image'], target_layer, device)
            img = denormalize_image(ex['image'], mean, std)
            overlay = show_cam_on_image(img, cam, use_rgb=True)

            axes[row, 0].imshow(img)
            axes[row, 0].set_title(f"{CLASS_NAMES[c]} - Incorrect, Pred: {CLASS_NAMES[ex['pred']]}",
                                  fontsize=10, color='red', weight='bold')
            axes[row, 0].axis('off')

            axes[row, 1].imshow(cam, cmap='jet')
            axes[row, 1].set_title('Failure case', fontsize=9, style='italic')
            axes[row, 1].axis('off')

            axes[row, 2].imshow(overlay)
            axes[row, 2].set_title(f'{ex["conf"]:.0%}', fontsize=10)
            axes[row, 2].axis('off')
        else:
            for i in range(3):
                axes[row, i].text(0.5, 0.5, 'No failures!',
                                 ha='center', va='center', fontsize=9, color='green')
                axes[row, i].axis('off')

        row += 1

    # Column titles
    fig.text(0.2, 0.99, 'Original', ha='center', fontsize=13, weight='bold')
    fig.text(0.5, 0.99, 'Heatmap', ha='center', fontsize=13, weight='bold')
    fig.text(0.8, 0.99, 'Overlay', ha='center', fontsize=13, weight='bold')

    plt.suptitle('Grad-CAM Analysis: Correct and Incorrect', fontsize=16, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.show()

# Extract activation values for a specific layer by running forward pass on test data

def get_activations(model, dataloader, target_layer, device='cpu'):


    model.eval()  # Set to eval mode
    model.to(device)

    # Store activations captured by the hook
    activation_storage = {}

    # Hook function gets called automatically during forward pass
    def hook_function(module, input, output):

        # The output is a tensor: [batch_size, num_filters, height, width]
        # Example for conv3: [64, 128, 56, 56]
        #   64 = batch size
        #   128 = number of filters in conv3
        #   56×56 = spatial dimensions after pooling

        # Detach
        # Move to CPU to save GPU memory
        relu_output = F.relu(output)
        activation_storage['current_batch'] = relu_output.detach().cpu()

    # Register the hook
    hook_handle = target_layer.register_forward_hook(hook_function)   # When layer runs, hook gets triggered

    all_activations = []  # List to store activations from all batches
    all_labels = []       # List to store corresponding labels

    # Turn off gradient computation
    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(dataloader):
            # images: [batch_size, 3, 224, 224]
            # labels: [batch_size]

            # Move images to device (GPU or CPU)
            images = images.to(device)

            # Run forward pass
            _ = model(images) # When conv3 finishes after forward passing each image, the hook is called automatically

            # hook_function saves conv3's output to activation_storage

            # Get the activations that were captured by the hook
            batch_activations = activation_storage['current_batch']

            # Shape: [batch_size, num_filters, height, width]
            # Example: [64, 128, 56, 56]

            # We want ONE number per filter per image

            # Average over both dimensions (height and width)
            avg_activations = batch_activations.mean(dim=[2, 3])  # Same result that global pooling gives us for each filter

            # Shape: [batch_size, num_filters]
            # [64, 128]: one average per filter per image

            # Store results in list
            all_activations.append(avg_activations.numpy())
            all_labels.append(labels.numpy())

            # Print progress every 10 batches
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(dataloader)} batches")

    # Remove the hook
    hook_handle.remove()

    # Concatenate activations from all batches
    all_activations = np.concatenate(all_activations, axis=0) # [total_test_images, num_filters]

    all_labels = np.concatenate(all_labels, axis=0).flatten() # [total_test_images]: total labels of test images

    print(f"✓ Extraction complete!")
    print(f"  Activations shape: {all_activations.shape}")
    print(f"  Labels shape: {all_labels.shape}")

    return all_activations, all_labels

"""# Baseline CNN Architecture"""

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
        # (224 - 3 + 2*1) / 1 + 1 = 224
        # output size: [batch, 32, 224, 224]

        # μετά το max pooling: 224/2 = 112
        # οποτε outpute: [batch, 32, 112, 112]

        # μετα το 2ο conv layer: (112−3+2∗1)/1+1=112
        # shape: [batch, 64, 112, 112]

        # μετα το 2ο max pool: 112 / 2 = 56
        # shape: [batch, 64, 56, 56]

        # μετα το 3ο conv layer: (56−3+2∗1)/1+1=56
        # shape: [batch, 128, 56, 56]

        # μετα το 3ο max pool: 56 / 2 = 28
        # shape: [batch, 128, 28, 28]

        # άρα 128 channels * 28 * 28 → flatten 128*28*28 = 100,352

        self.fc1 = nn.Linear(128 * 28 * 28, 7)  # 100,352 inputs to 7 outputs

    def forward(self, x):

        # το input έχει μορφη (batch, 3, 224, 224)


        x = self.conv1(x) # [batch, 32, 224, 224]
        x = F.relu(x)
        x = self.pool(x)  # [batch, 32, 112, 112]

        x = self.conv2(x) # [batch, 64, 112, 112]
        x = F.relu(x)
        x = self.pool(x)  # [batch, 64, 56, 56]

        x = self.conv3(x) # [batch, 128, 56, 56]
        x = F.relu(x)
        x = self.pool(x) #  [batch, 128, 28, 28]

        x = x.flatten(1)  # [batch, 100352]

        x = self.fc1(x)
        return x

set_seed(seed)

epochs = 20
learning_rate = 1e-3

# Train and Test criterion
criterion_train = nn.CrossEntropyLoss(weight=class_weights.to(device))
criterion_test = nn.CrossEntropyLoss()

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

      train_loss, train_accuracy = run_loop(model, train_dataloader, optimizer, criterion_train, device, train=True)
      all_results_simple['history']['train_loss'].append(train_loss)            # Save to dictionary
      all_results_simple['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels, _ = run_loop(model, val_dataloader, None, criterion_test, device, train=False)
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
test_loss, test_accuracy, test_preds, test_labels, test_probs = run_loop(best_model, test_dataloader, None, criterion_test, device, train=False)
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

"""## **Grad-CAM Analysis**

"""

target_layer = best_model.conv3

# Run
gradcam_analysis(
    model=best_model, test_dataloader=test_dataloader, test_preds=test_preds, test_labels=test_labels, test_probs=test_probs,
    target_layer=target_layer, device=device
)

"""## **Extract Filter Activations**
- Filter activations for each image in the test dataloader

"""

all_activations, all_labels = get_activations(best_model, test_dataloader, best_model.conv3, device)

# Find top n filters that have the highest activation average for each class
def analyze_top_filters_per_class(activations, labels, n=5):

    num_classes = len(CLASS_NAMES)
    results = {}

    print(f"TOP {n} FILTERS PER CLASS")

    for class_idx in range(num_classes):
        # Get all images of this class
        class_mask = (labels == class_idx)
        class_activations = activations[class_mask]

        if len(class_activations) == 0:
            print(f"\n{CLASS_NAMES[class_idx]}: No examples found")
            continue

        # Mean activation per filter for this class
        mean_activations = class_activations.mean(axis=0)  # Shape: [128] -> average activation for each filter

        # Find top n filters
        top_n_indices = np.argsort(mean_activations)[::-1][:n]
        top_n_values = mean_activations[top_n_indices]

        # Store results
        results[class_idx] = {
            'class_name': CLASS_NAMES[class_idx],
            'num_images': len(class_activations),
            'mean_activations': mean_activations,
            'top_filters': top_n_indices,
            'top_values': top_n_values
        }

        # Print results
        print(f"\n{CLASS_NAMES[class_idx]} ({len(class_activations)} images):")
        for rank, (filter_idx, activation_value) in enumerate(zip(top_n_indices, top_n_values), 1):
            print(f"  {rank}. Filter {filter_idx}: {activation_value:.4f}")

    return results

"""## **Filter Activation Analysis - Top 5 Filters per class**
- Visualize the top 5 filters with the highest average activation for each class
"""

results = analyze_top_filters_per_class(all_activations, all_labels, n=5)

# Find filters that discriminate between two classes
def compare_classes(results, class_a_idx, class_b_idx, n=5):
    """Find filters that distinguish class A from class B"""

    mean_a = results[class_a_idx]['mean_activations']
    mean_b = results[class_b_idx]['mean_activations']

    # Difference: positive = more active for A
    difference = mean_a - mean_b

    # Most discriminative for class A
    most_a = np.argsort(difference)[::-1][:n]

    print(f"\nFilters that distinguish {CLASS_NAMES[class_a_idx]} from {CLASS_NAMES[class_b_idx]}:")
    for filter_idx in most_a:
        print(f"  Filter {filter_idx}: {CLASS_NAMES[class_a_idx]}={mean_a[filter_idx]:.4f}, "
              f"{CLASS_NAMES[class_b_idx]}={mean_b[filter_idx]:.4f}, "
              f"Diff={difference[filter_idx]:.4f}")

compare_classes(results, 4, 5, n=5)

"""# Pre-trained model **ResNet18**

"""

set_seed(seed)
# Load the pre-trained model (ResNet18) and download the weights
# which have already been trained on ImageNet.

model_FeatExtr = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model_PartialFT = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)


# Freeze all weights of the model so training doesnt affect them
for param in model_FeatExtr.parameters():
    param.requires_grad = False

for param in model_PartialFT.parameters():
    param.requires_grad = False


# Get how many features the last fully connected layer produces
# Replace the classifier head with a new linear layer that outputs 7 classes. (for DermaMNIST dataset).
num_features = model_FeatExtr.fc.in_features     # Same for PArtialFT model
model_FeatExtr.fc = nn.Linear(num_features, 7)
model_PartialFT.fc = nn.Linear(num_features, 7)

for name, layer in model_PartialFT.named_children():
    print(name)

# FeatExtr model - Unfreeze only Classifier head
for param in model_FeatExtr.fc.parameters():
    param.requires_grad = True

# PartialFT model - Unfreeze last 2 blocks -> Layer 3, Layer 4 and Classifier head
for name, param in model_PartialFT.named_parameters():
    if "layer3" in name:
        param.requires_grad = True

for name, param in model_PartialFT.named_parameters():
    if "layer4" in name:
        param.requires_grad = True

for param in model_PartialFT.fc.parameters():
    param.requires_grad = True


# Optimizer for the trainable layers.
optimizer_FeatExtr = torch.optim.Adam(model_FeatExtr.fc.parameters(), lr=1e-3)
optimizer_PartialFT = torch.optim.Adam(filter(lambda p: p.requires_grad, model_PartialFT.parameters()), lr=1e-4)

model_FeatExtr.to(device)
model_PartialFT.to(device)

"""## Feature Extraction
- Adam optimizer, learning rate=1e-3, batch_size=64
- Training only the classifier head
"""

training_data, val_data, test_data, train_dataloader, val_dataloader, test_dataloader = create_dataloaders(transform_type='pretrained', batch_size=64, seed=seed)

# Feature Extraction Training
set_seed(seed)

best_val_accuracy = 0

# Initialize dictionary for results
ResNet18_FeatExtr_results = {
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

epochs = 20
criterion_FeatExtr_train = nn.CrossEntropyLoss(weight=class_weights)
criterion_FeatExtr_test = nn.CrossEntropyLoss()

# Train and Validation loop
for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = run_loop(model_FeatExtr, train_dataloader, optimizer_FeatExtr, criterion_FeatExtr_train, device, train=True)
      ResNet18_FeatExtr_results['history']['train_loss'].append(train_loss)            # Save to dictionary
      ResNet18_FeatExtr_results['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels, _ = run_loop(model_FeatExtr, val_dataloader, None, criterion_FeatExtr_test, device, train=False)
      ResNet18_FeatExtr_results['history']['val_loss'].append(val_loss)                # Save to dictionary
      ResNet18_FeatExtr_results['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         ResNet18_FeatExtr_results['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model_FeatExtr.state_dict(), 'best_model.pth')

model_FeatExtr.load_state_dict(torch.load('best_model.pth'))    # best model

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels, test_probs = run_loop(model_FeatExtr, test_dataloader, None, criterion_FeatExtr_test, device, train=False)
ResNet18_FeatExtr_results['test_loss'] = test_loss
ResNet18_FeatExtr_results['test_accuracy'] = test_accuracy

ResNet18_FeatExtr_results['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)
ResNet18_FeatExtr_results['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')

# Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(ResNet18_FeatExtr_results['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(ResNet18_FeatExtr_results['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Feature Extraction)', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(ResNet18_FeatExtr_results['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(ResNet18_FeatExtr_results['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Feature Extraction)', fontsize=14)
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
  plt.title(f'Confusion Matrix (Feature Extraction)\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## **Partial Fine-Tuning**
- Unfreezing layer 3 and layer 4, making them trainable along with classifier head
- Adam optimizer, learning rate=1e-4, batch_size=32
"""

# Change batch size to 32
training_data, val_data, test_data, train_dataloader, val_dataloader, test_dataloader = create_dataloaders(transform_type='pretrained', batch_size=32, seed=seed)

# Partial Fine-Tuning Training
set_seed(seed)

best_val_accuracy = 0

# Initialize dictionary for results
ResNet18_PartialFT_results = {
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

epochs = 12
criterion_PartialFT_train = nn.CrossEntropyLoss(weight=class_weights)
criterion_PartialFT_test = nn.CrossEntropyLoss()

# Train and Validation loop
for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = run_loop(model_PartialFT, train_dataloader, optimizer_PartialFT, criterion_PartialFT_train, device, train=True)
      ResNet18_PartialFT_results['history']['train_loss'].append(train_loss)            # Save to dictionary
      ResNet18_PartialFT_results['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels, _ = run_loop(model_PartialFT, val_dataloader, None, criterion_PartialFT_test, device, train=False)
      ResNet18_PartialFT_results['history']['val_loss'].append(val_loss)                # Save to dictionary
      ResNet18_PartialFT_results['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         ResNet18_PartialFT_results['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(model_PartialFT.state_dict(), 'best_model.pth')

model_PartialFT.load_state_dict(torch.load('best_model.pth'))        # best model

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels, test_probs = run_loop(model_PartialFT, test_dataloader, None, criterion_PartialFT_test, device, train=False)
ResNet18_PartialFT_results['test_loss'] = test_loss
ResNet18_PartialFT_results['test_accuracy'] = test_accuracy

ResNet18_PartialFT_results['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
ResNet18_PartialFT_results['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')

"""### **Grad-CAM Analysis**"""

target_layer = model_PartialFT.layer4

gradcam_analysis(
    model=model_PartialFT, test_dataloader=test_dataloader, test_preds=test_preds, test_labels=test_labels, test_probs=test_probs,
    target_layer=target_layer, device=device, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

"""### **Extract Filter Activations**
- Filter activations for each image in the test dataloader
"""

target_layer = model_PartialFT.layer4  # best model according to validation

all_activations_resnet, all_labels_resnet = get_activations(
    model=model_PartialFT,
    dataloader=test_dataloader,
    target_layer=target_layer,
    device=device
)

"""### **Filter Activation Analysis - Top 5 Filters per class**
- Visualize the top 5 filters with the highest average activation for each class
"""

results = analyze_top_filters_per_class(all_activations_resnet, all_labels_resnet, n=5)

# Training & Validation Curves and Confusion Matrix

  # figure with 2 subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  # Train and Validation Loss curves
  ax1.plot(ResNet18_PartialFT_results['history']['train_loss'], label='Train Loss', linewidth=2)
  ax1.plot(ResNet18_PartialFT_results['history']['val_loss'], label='Validation Loss', linewidth=2)
  ax1.set_xlabel('Epoch', fontsize=12)
  ax1.set_ylabel('Loss', fontsize=12)
  ax1.set_title(f'Training and Validation Loss (Partial Fine-Tuning)', fontsize=14)
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  # Train and Validation Accuracy curves
  ax2.plot(ResNet18_PartialFT_results['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
  ax2.plot(ResNet18_PartialFT_results['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
  ax2.set_xlabel('Epoch', fontsize=12)
  ax2.set_ylabel('Accuracy (%)', fontsize=12)
  ax2.set_title(f'Training and Validation Accuracy (Partial Fine-Tuning)', fontsize=14)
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
  plt.title(f'Confusion Matrix (Partial Fine-Tuning)\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

import pandas as pd

# Combine all results into one list
all_experiments = []

row = {
    'Model Type': 'Simple CNN',
    'Test Acc': all_results_simple['test_accuracy'] * 100,
    'Balanced Acc': all_results_simple['balanced_accuracy'] * 100,
    'Train-Val Gap': all_results_simple['train-val_gap'] * 100,
    'F1 Macro': all_results_simple['f1_Macro'] * 100
}
all_experiments.append(row)

row = {
    'Model Type': 'Feature Extraction',
    'Test Acc': ResNet18_FeatExtr_results['test_accuracy'] * 100,
    'Balanced Acc': ResNet18_FeatExtr_results['balanced_accuracy'] * 100,
    'Train-Val Gap': ResNet18_FeatExtr_results['train-val_gap'] * 100,
    'F1 Macro': ResNet18_FeatExtr_results['f1_Macro'] * 100
}
all_experiments.append(row)

row = {
    'Model Type': 'Partial Fine-Tuning',
    'Test Acc': ResNet18_PartialFT_results['test_accuracy'] * 100,
    'Balanced Acc': ResNet18_PartialFT_results['balanced_accuracy'] * 100,
    'Train-Val Gap': ResNet18_PartialFT_results['train-val_gap'] * 100,
    'F1 Macro': ResNet18_PartialFT_results['f1_Macro'] * 100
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
    'Train-Val Gap': '{:.2f}%'
}).background_gradient(subset=['Test Acc', 'Balanced Acc', 'F1 Macro'], cmap='Greens')\
  .background_gradient(subset=['Train-Val Gap'], cmap='RdYlGn_r')\
  .set_caption(f'Complete Model Comparison - All Experiments (seed({seed}))')

display(styled_comparison)

"""# DeiT-tiny Transformer"""

!pip install timm
import timm

"""## Feature Extraction
- Adam optimizer, learning rate=1e-3, batch_size=32, epochs=14
- Training only the classifier head
"""

training_data, val_data, test_data, train_dataloader, val_dataloader, test_dataloader = create_dataloaders(transform_type='pretrained', batch_size=32, seed=seed)

DeiT_tiny_model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=True,  # pretrained model
    num_classes=7
).to(device)

# Freeze all layers
for param in DeiT_tiny_model.parameters():
    param.requires_grad = False

# Unfreeze only the classifier head
for param in DeiT_tiny_model.head.parameters():
    param.requires_grad = True

optimizer_DeiT_tiny = torch.optim.Adam(DeiT_tiny_model.head.parameters(), lr=1e-3) # Adam optimizer for classifier head

# Feature Extraction Training
set_seed(seed)

best_val_accuracy = 0

# Initialize dictionary for results
DeiT_tiny_results = {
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

epochs = 14
criterion_DeiT_tiny_train = nn.CrossEntropyLoss(weight=class_weights)
criterion_DeiT_tiny_test = nn.CrossEntropyLoss()

# Train and Validation loop
for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = run_loop(DeiT_tiny_model, train_dataloader, optimizer_DeiT_tiny, criterion_DeiT_tiny_train, device, train=True)
      DeiT_tiny_results['history']['train_loss'].append(train_loss)            # Save to dictionary
      DeiT_tiny_results['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels, _ = run_loop(DeiT_tiny_model, val_dataloader, None, criterion_DeiT_tiny_test, device, train=False)
      DeiT_tiny_results['history']['val_loss'].append(val_loss)                # Save to dictionary
      DeiT_tiny_results['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         DeiT_tiny_results['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(DeiT_tiny_model.state_dict(), 'best_model.pth')

DeiT_tiny_model.load_state_dict(torch.load('best_model.pth'))        # best model

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels, test_probs = run_loop(DeiT_tiny_model, test_dataloader, None, criterion_DeiT_tiny_test, device, train=False)
DeiT_tiny_results['test_loss'] = test_loss
DeiT_tiny_results['test_accuracy'] = test_accuracy

DeiT_tiny_results['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
DeiT_tiny_results['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')


# Training & Validation Curves and Confusion Matrix

# figure with 2 subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Train and Validation Loss curves
ax1.plot(DeiT_tiny_results['history']['train_loss'], label='Train Loss', linewidth=2)
ax1.plot(DeiT_tiny_results['history']['val_loss'], label='Validation Loss', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title(f'Training and Validation Loss (Feature Extraction DeiT-tiny)', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Train and Validation Accuracy curves
ax2.plot(DeiT_tiny_results['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
ax2.plot(DeiT_tiny_results['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title(f'Training and Validation Accuracy (Feature Extraction DeiT-tiny)', fontsize=14)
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
plt.title(f'Confusion Matrix (Feature Extraction DeiT-tiny)\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

"""## **Partial Fine-Tuning**
- Unfreezing layer 3 and layer 4, making them trainable along with classifier head
- Adam optimizer, learning rate=1e-4, batch_size=16, epochs=8
"""

training_data, val_data, test_data, train_dataloader, val_dataloader, test_dataloader = create_dataloaders(transform_type='pretrained', batch_size=16, seed=seed)

set_seed(seed)

DeiT_tiny_model_FT = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=True,  # pretrained model
    num_classes=7
).to(device)

for name, layer in DeiT_tiny_model_FT.named_children():
    print(name)


# Freeze all layers
for param in DeiT_tiny_model_FT.parameters():
    param.requires_grad = False

# Unfreeze the last 4 blocks (12 blocks total)
for param in DeiT_tiny_model_FT.blocks[8:].parameters():
    param.requires_grad = True

# Unfreeze the norm layer after the blocks
for param in DeiT_tiny_model_FT.norm.parameters():
    param.requires_grad = True

# Unfreeze the classifier head
for param in DeiT_tiny_model_FT.head.parameters():
    param.requires_grad = True


optimizer_DeiT_tiny_FT = torch.optim.Adam(
    filter(lambda p: p.requires_grad, DeiT_tiny_model_FT.parameters()), lr=1e-4
)

# Partial Fine-Tuning Training
set_seed(seed)

best_val_accuracy = 0

# Initialize dictionary for results
DeiT_tiny_FT_results = {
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

epochs = 12
criterion_DeiT_tiny_FT_train = nn.CrossEntropyLoss(weight=class_weights)
criterion_DeiT_tiny_FT_test = nn.CrossEntropyLoss()

# Train and Validation loop
for t in range(epochs):
      print(f"Epoch {t+1}\n-------------------------------")

      train_loss, train_accuracy = run_loop(DeiT_tiny_model_FT, train_dataloader, optimizer_DeiT_tiny_FT, criterion_DeiT_tiny_FT_train, device, train=True)
      DeiT_tiny_FT_results['history']['train_loss'].append(train_loss)            # Save to dictionary
      DeiT_tiny_FT_results['history']['train_accuracy'].append(train_accuracy)

      val_loss, val_accuracy, all_preds, all_labels, _ = run_loop(DeiT_tiny_model_FT, val_dataloader, None, criterion_DeiT_tiny_FT_test, device, train=False)
      DeiT_tiny_FT_results['history']['val_loss'].append(val_loss)                # Save to dictionary
      DeiT_tiny_FT_results['history']['val_accuracy'].append(val_accuracy)

      print(f"Validation Loss: {val_loss:.4f}")
      print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)\n")

      # Αποθήκευση του μοντέλου με το υψηλότερο accuracy στο validation set -> Checkpoint
      if val_accuracy > best_val_accuracy:
         best_val_acc = val_accuracy
         best_train_acc = train_accuracy
         DeiT_tiny_FT_results['train-val_gap'] = (train_accuracy - val_accuracy)    # Shows us how well the model generalizes
         torch.save(DeiT_tiny_model_FT.state_dict(), 'best_model.pth')

DeiT_tiny_model_FT.load_state_dict(torch.load('best_model.pth'))        # best model

# Αξιολόγηση στο test set χρησιμοποιώντας το μοντέλο με το υψηλότερο val accuracy
test_loss, test_accuracy, test_preds, test_labels, test_probs = run_loop(DeiT_tiny_model_FT, test_dataloader, None, criterion_DeiT_tiny_FT_test, device, train=False)
DeiT_tiny_FT_results['test_loss'] = test_loss
DeiT_tiny_FT_results['test_accuracy'] = test_accuracy

DeiT_tiny_FT_results['balanced_accuracy'] = balanced_accuracy_score(test_labels, test_preds)      # Takes into account class imbalance
DeiT_tiny_FT_results['f1_Macro'] = f1_score(test_labels, test_preds, average='macro')


# Training & Validation Curves and Confusion Matrix

# figure with 2 subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Train and Validation Loss curves
ax1.plot(DeiT_tiny_FT_results['history']['train_loss'], label='Train Loss', linewidth=2)
ax1.plot(DeiT_tiny_FT_results['history']['val_loss'], label='Validation Loss', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title(f'Training and Validation Loss (Partial Fine-Tuning DeiT-tiny)', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Train and Validation Accuracy curves
ax2.plot(DeiT_tiny_FT_results['history']['train_accuracy'], label='Train Accuracy', linewidth=2)
ax2.plot(DeiT_tiny_FT_results['history']['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title(f'Training and Validation Accuracy (Partial Fine-Tuning DeiT-tiny)', fontsize=14)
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
plt.title(f'Confusion Matrix (Partial Fine-Tuning DeiT-tiny)\nTest Accuracy: {test_accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')

import pandas as pd

# Combine all results into one list
all_experiments = []

row = {
    'Model Type': 'Feature Extraction DeiT-tiny',
    'Test Acc': DeiT_tiny_results['test_accuracy'] * 100,
    'Balanced Acc': DeiT_tiny_results['balanced_accuracy'] * 100,
    'Train-Val Gap': DeiT_tiny_results['train-val_gap'] * 100,
    'F1 Macro': DeiT_tiny_results['f1_Macro'] * 100
}
all_experiments.append(row)

row = {
    'Model Type': 'Partial Fine-Tuning DeiT-tiny',
    'Test Acc': DeiT_tiny_FT_results['test_accuracy'] * 100,
    'Balanced Acc': DeiT_tiny_FT_results['balanced_accuracy'] * 100,
    'Train-Val Gap': DeiT_tiny_FT_results['train-val_gap'] * 100,
    'F1 Macro': DeiT_tiny_FT_results['f1_Macro'] * 100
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
    'Train-Val Gap': '{:.2f}%'
}).background_gradient(subset=['Test Acc', 'Balanced Acc', 'F1 Macro'], cmap='Greens')\
  .background_gradient(subset=['Train-Val Gap'], cmap='RdYlGn_r')\
  .set_caption(f'Complete Model Comparison - All Experiments (seed({seed}))')

display(styled_comparison)