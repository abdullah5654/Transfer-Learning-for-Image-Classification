# Transfer-Learning-for-Image-Classification
📌 **Project Overview**

This project demonstrates transfer learning using MobileNetV2 on two popular benchmark datasets:

CIFAR-10 (colored images, 10 categories)

Fashion-MNIST (grayscale images, 10 clothing categories)

The model uses a pre-trained MobileNetV2 as the feature extractor, with custom layers added for classification. Both initial training and fine-tuning are performed to improve accuracy.

🚀 **Features**

Load and preprocess CIFAR-10 or Fashion-MNIST datasets.

Resize images to 96x96 for MobileNetV2 input.

Apply transfer learning with frozen MobileNetV2 layers.

Fine-tune deeper layers for better performance.

Evaluate performance with accuracy, classification report, and confusion matrix.

Save trained model for future inference.

📂 **Dataset**

CIFAR-10: 60,000 images (32x32) across 10 categories (airplane, cat, dog, etc.).

Fashion-MNIST: 70,000 grayscale images (28x28) across 10 categories (t-shirt, trouser, shoe, etc.).

Dataset is automatically downloaded using tf.keras.datasets.

🏗️ **Model Architecture**

Pre-trained MobileNetV2 (ImageNet weights, include_top=False).

Conv2D Layer to handle grayscale/low-channel images.

Global Average Pooling.

Dense (128 units, ReLU).

Dropout (0.3).

Output Dense Layer (softmax activation for multi-class classification).

⚡ Training Process

Initial Training:

MobileNetV2 frozen.

Train only custom layers for 3 epochs.

Fine-tuning:

Unfreeze deeper MobileNetV2 layers.

Train model with a smaller learning rate (1e-5) for 2 epochs.

📊** Evaluation**

Accuracy on test set.

Classification Report (Precision, Recall, F1-score).

Confusion Matrix with heatmap visualization.

🛠️ **Requirements**

Python 3.9+

TensorFlow 2.x

NumPy

Matplotlib

Seaborn

scikit-learn
