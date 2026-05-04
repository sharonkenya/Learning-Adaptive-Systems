import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load the MNIST dataset (Digits 0-9)
mnist = tf.keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# 2. Preprocessing: Normalize pixel values to range [0, 1]
X_train, X_test = X_train / 255.0, X_test / 255.0

# 3. Build the Sequential Model
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),    # Flatten 2D image to 1D vector
    layers.Dense(128, activation='relu'),    # Hidden layer 1
    layers.Dropout(0.2),                     # Regularization to prevent overfitting
    layers.Dense(10, activation='softmax')   # Output layer (10 classes for digits 0-9)
])

# 4. Compile the model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the model
print("Training the model...")
model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

# 6. Evaluate and print final test accuracy
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")