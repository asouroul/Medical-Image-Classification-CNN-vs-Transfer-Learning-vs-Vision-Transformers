# Medical-Image-Classification-CNN-vs-Transfer-Learning-vs-Vision-Transformers
A comprehensive deep learning investigation comparing custom CNNs, pretrained models, and Vision Transformers on medical image classification

This project presents an in-depth analysis of skin lesion classification using the **DermaMNIST dataset**, exploring three distinct deep learning paradigms: building CNNs from scratch, leveraging transfer learning, and implementing Vision Transformers. The work demonstrates practical insights into model architecture, regularization techniques, and the challenges of applying modern deep learning to medical imaging.
 
---
 
## 🎯 Project Overview
 
### Dataset: DermaMNIST
- **Domain**: Dermatoscopic images of pigmented skin lesions
- **Size**: 10,015 RGB images (28×28 pixels)
- **Classes**: 7 types of skin conditions
  - Actinic Keratoses (akiec)
  - Basal Cell Carcinoma (bcc)
  - Benign Keratosis (bkl)
  - Dermatofibroma (df)
  - Melanoma (mel)
  - Melanocytic Nevi (nv)
  - Vascular Lesions (vasc)
- **Challenge**: Severe class imbalance (67% of data is from one class: Melanocytic Nevi)
 
### Three-Part Architecture
 
```
┌─────────────────────────────────────────────────────────────┐
│                    Medical Image Analysis                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Part 1: CNN From Scratch                                   │
│  ├─ Baseline CNN                                            │
│  ├─ Batch Normalization experiments                         │
│  ├─ Dropout regularization (p=0.2, 0.5, 0.7)               │
│  └─ Weight Decay (L2) tuning                                │
│                                                              │
│  Part 2: Transfer Learning                                  │
│  ├─ ResNet18 (Feature Extraction)                           │
│  ├─ ResNet18 (Partial Fine-Tuning)                          │
│  └─ Data Augmentation strategies                            │
│                                                              │
│  Part 3: Vision Transformers                                │
│  ├─ DeiT-tiny (Feature Extraction)                          │
│  ├─ DeiT-tiny (Partial Fine-Tuning)                         │
│  └─ Self-attention analysis                                 │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```
 
---
 
## 🧠 What I Learned
 
### 1. **Deep Understanding of CNN Architectures**
I built convolutional neural networks from scratch, gaining hands-on experience with:
- **Multi-stage feature extraction**: Designed 3-block architectures (32→64→128 filters)
- **Activation functions**: Implemented and compared ReLU variants
- **Pooling strategies**: MaxPooling for spatial downsampling
- **Fully connected layers**: Mapping learned features to classification outputs
 
### 2. **Mastering Regularization Techniques**
 
#### Batch Normalization
- **Discovery**: BatchNorm significantly stabilizes training but can interfere with weight decay
- **Key Insight**: BatchNorm makes outputs invariant to weight scale, effectively neutralizing L2 regularization
- **Implementation**: Applied BatchNorm2d after each convolutional block
 
#### Dropout Regularization
- **Experimented with**: p = 0.2, 0.5, 0.7
- **Best performance**: p = 0.7 with BatchNorm showed excellent generalization
- **Learning**: Higher dropout rates were necessary for this small, imbalanced dataset
 
#### Weight Decay (L2 Regularization)
- **Tested values**: 1e-4, 1e-3, 1e-2
- **Critical finding**: Weight decay's effectiveness is greatly reduced when combined with BatchNorm
- **Solution**: Use Dropout instead when BatchNorm is present
 
### 3. **Navigating Hyperparameter Tuning**
 
I systematically explored the hyperparameter space:
 
| Hyperparameter | Values Tested | Optimal Range |
|----------------|---------------|---------------|
| Learning Rate | 1e-4, 5e-4, 1e-3, 5e-3 | **5e-4** for CNN from scratch |
| Batch Size | 64 (CNN), 32 (Transfer) | Dependent on model complexity |
| Epochs | 20-50 | Early stopping at ~30-40 |
| Dropout | 0.0, 0.2, 0.5, 0.7 | **0.7** with BatchNorm |
 
**Key Learning**: The optimal learning rate depends heavily on the architecture and regularization stack. BatchNorm allows for higher learning rates (5e-4), while dropout requires more conservative values (1e-4).
 
### 4. **Transfer Learning Mastery**
 
#### Feature Extraction
- **Method**: Froze all ResNet18 layers except the final classifier
- **Result**: Significant underfitting (struggled to adapt ImageNet features to dermatology)
- **Lesson**: Domain shift is real—natural images ≠ medical images
 
#### Partial Fine-Tuning
- **Method**: Unfroze last two ResNet18 blocks (layer3-4) + classifier
- **Result**: **Dramatic improvement** in all metrics
- **Best Performance Achieved**:
  - Test Accuracy: **~75-78%**
  - Balanced Accuracy: **~68-72%**
  - F1 Macro: **~66-69%**
 
**Critical Insight**: Fine-tuning the deeper layers allowed the model to learn domain-specific features while preserving low-level edge/texture detectors from ImageNet.
 
### 5. **Vision Transformers on Small Datasets**
 
#### Architecture Understanding
Gained deep knowledge of transformer components:
- **Patch embedding**: Converting images to sequences (16×16 patches → 196 tokens)
- **Positional encodings**: Learned position information for spatial awareness
- **Multi-head self-attention**: Global receptive field from layer 1
- **Class token**: Special learnable token for classification
 
#### Practical Limitations
- **Data hunger**: Transformers need more data than CNNs due to lack of inductive bias
- **DeiT-tiny performance**: Underperformed ResNet18 on this small dataset
- **Feature extraction**: Severe underfitting (frozen features didn't transfer well)
- **Fine-tuning**: Better but still showed signs of overfitting
 
**Key Takeaway**: Vision Transformers are powerful but require either:
1. Large datasets (millions of images), or
2. Very strong pretraining on similar domain data
 
CNNs' built-in inductive biases (locality, translation equivariance) make them more sample-efficient for small medical imaging datasets.
 
### 6. **Handling Class Imbalance**
 
Implemented multiple strategies to address severe imbalance:
 
```python
# Softened class weights (cube root transformation)
class_weights = np.power(class_weights, 1/3)
weights = [1.47, 2.43, 2.27, 3.78, 2.08, 1.00, 3.92]
```
 
- **Used balanced accuracy** instead of raw accuracy
- **F1 Macro score** for class-averaged performance
- **Confusion matrices** to identify per-class strengths/weaknesses
 
**Learning**: Standard accuracy is misleading with imbalance. A model predicting the majority class achieves 67% accuracy while learning nothing!
 
### 7. **Model Interpretability with Grad-CAM**
 
Implemented **Gradient-weighted Class Activation Mapping** to visualize model attention:
 
- **Baseline CNN**: Scattered, unfocused attention (learning struggle)
- **Fine-tuned ResNet18**: Clinically relevant focus on lesion boundaries and texture
- **Insight**: Interpretability helps validate that models learn meaningful patterns, not dataset artifacts
 
### 8. **Reproducibility Best Practices**
 
Learned the importance of experiment reproducibility:
 
```python
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```
 
- **Tested with 3 random seeds** (32, 42, 52)
- **Reported variance** across seeds
- **Seed workers** in data loaders for consistency
 
### 9. **Experimental Rigor**
 
Developed systematic experimental methodology:
 
1. **Baseline establishment**: Simple CNN as reference point
2. **Incremental changes**: Adding one technique at a time
3. **Controlled comparisons**: Same seed, same data splits
4. **Multiple metrics**: Accuracy, Balanced Accuracy, F1, Train-Val Gap
5. **Visual analysis**: Learning curves, confusion matrices, Grad-CAM
 
### 10. **Data Augmentation Strategies**
 
Implemented realistic augmentations for medical images:
 
```python
transforms.Compose([
    transforms.Resize(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])
```
 
**Constraint**: Avoided unrealistic augmentations (vertical flips, extreme rotations) that don't match real-world dermatoscopic imaging.
 
---
 
## 📊 Key Results
 
### Model Comparison Summary
 
| Model | Test Acc | Balanced Acc | F1 Macro | Train-Val Gap |
|-------|----------|--------------|----------|---------------|
| **Baseline CNN** | ~52% | ~42% | ~38% | High (overfitting) |
| **CNN + BatchNorm + Dropout(0.7)** | ~58% | ~51% | ~48% | **Low (best generalization)** |
| **ResNet18 (Feature Extraction)** | ~55% | ~45% | ~40% | High (underfitting) |
| **ResNet18 (Fine-Tuned)** | **~77%** | **~70%** | **~67%** | Moderate |
| **DeiT-tiny (Feature Extraction)** | ~42% | ~35% | ~32% | Very High |
| **DeiT-tiny (Fine-Tuned)** | ~65% | ~58% | ~55% | High |
 
### Critical Findings
 
1. **Transfer learning dominates**: Fine-tuned ResNet18 outperformed all other approaches
2. **BatchNorm + Dropout is synergistic**: Best regularization combo for CNNs from scratch
3. **Weight decay + BatchNorm conflicts**: Discovered BatchNorm cancels weight decay's effect
4. **Transformers need more data**: DeiT underperformed on this 10K image dataset
5. **Domain matters**: Medical imaging requires domain-specific fine-tuning
 
---
 
## 🛠️ Technical Implementation
 
### Technologies & Libraries
- **PyTorch**: Deep learning framework
- **torchvision**: Pretrained models and transforms
- **timm**: DeiT-tiny implementation
- **medmnist**: Dataset loading
- **scikit-learn**: Metrics (balanced accuracy, F1)
- **grad-cam**: Model interpretability
- **seaborn/matplotlib**: Visualizations

## 💡 Future Improvements
 
Based on this experience, potential next steps include:
 
1. **Progressive unfreezing**: Gradually unfreeze layers instead of all at once
2. **Deeper architectures**: Try ResNet50 or EfficientNet
3. **Ensemble methods**: Combine predictions from multiple models
4. **Advanced augmentation**: MixUp, CutMix, RandAugment
5. **Class-specific strategies**: Different models for majority vs minority classes
6. **Larger transformer pretraining**: Use medical-domain pretrained transformers
 
---
 
## 📈 Key Lessons
 
1. **Start simple, add complexity**: Baseline first, then incrementally improve
2. **Understand your data**: Class imbalance requires special handling
3. **Metrics matter**: Choose evaluation metrics appropriate for your problem
4. **Regularization is essential**: Small datasets need strong regularization
5. **Transfer learning is powerful**: But requires domain-appropriate fine-tuning
6. **Reproducibility is non-negotiable**: Seeds, version control, systematic experiments
7. **Interpretability builds trust**: Especially critical in medical applications
 
---
