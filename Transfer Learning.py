import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np

# ---------------------
# 1. Load Dataset (Change here for Fashion-MNIST or CIFAR-10)
# ---------------------
dataset_name = "cifar10"   # 🔁 "fashion_mnist" bhi try kar sakte ho

if dataset_name == "cifar10":
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
                   'Dog', 'Frog', 'Horse', 'Ship', 'Truck']
    IMG_SIZE = 96   # Resize for MobileNetV2
elif dataset_name == "fashion_mnist":
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    # Fashion MNIST is grayscale -> expand dims
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    IMG_SIZE = 96

# Normalize
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Resize to MobileNet input
x_train = tf.image.resize(x_train, (IMG_SIZE, IMG_SIZE))
x_test = tf.image.resize(x_test, (IMG_SIZE, IMG_SIZE))

# ---------------------
# 2. Prepare Dataset
# ---------------------
BATCH_SIZE = 32
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ---------------------
# 3. Load Pre-trained Model (MobileNetV2)
# ---------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # Freeze base

# ---------------------
# 4. Custom Model
# ---------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(3, (3, 3), padding="same", input_shape=(IMG_SIZE, IMG_SIZE, x_train.shape[-1])),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

print("\n🚀 Training initial model...")
history = model.fit(train_ds, validation_data=test_ds, epochs=3)

# ---------------------
# 5. Fine-tuning
# ---------------------
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

print("\n🚀 Fine-tuning model...")
model.fit(train_ds, validation_data=test_ds, epochs=2)

# ---------------------
# 6. Evaluation
# ---------------------
loss, acc = model.evaluate(test_ds)
print(f"\n✅ Test Accuracy: {acc:.4f}")

# Predictions
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=class_names))

cm = confusion_matrix(y_test, y_pred_classes)
sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# ---------------------
# 7. Save Model
# ---------------------
model.save(f"{dataset_name}_transfer_learning.h5")
print(f"\n💾 Model saved as {dataset_name}_transfer_learning.h5")
