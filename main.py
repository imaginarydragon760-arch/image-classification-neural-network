import gzip
import pickle
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Activation Function
# =====================================================
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
# =====================================================
# Image Variations
# =====================================================

def add_gaussian_noise(image, sigma=0.2):
    noise = np.random.normal(0, sigma, image.shape)
    return np.clip(image + noise, 0, 1)


def increase_brightness(image, amount=0.2):
    return np.clip(image + amount, 0, 1)


def decrease_brightness(image, amount=0.2):
    return np.clip(image - amount, 0, 1)


def change_contrast(image, factor=1.5):
    image = image.reshape(28,28)
    mean = np.mean(image)
    image = (image - mean) * factor + mean
    return np.clip(image,0,1).reshape(784)

# =====================================================
# Load MNIST Dataset
# =====================================================
print("Loading MNIST Dataset...")

with gzip.open("mnist.pkl.gz", "rb") as f:
    training_data, validation_data, test_data = pickle.load(
        f,
        encoding="latin1"
    )

print("Dataset Loaded Successfully!")

# =====================================================
# Dataset Information
# =====================================================

print("\nTraining Images :", len(training_data[0]))
print("Training Labels :", len(training_data[1]))

print("\nValidation Images :", len(validation_data[0]))
print("Validation Labels :", len(validation_data[1]))

print("\nTest Images :", len(test_data[0]))
print("Test Labels :", len(test_data[1]))
# =====================================================
# Display the First Training Image
# =====================================================

image = training_data[0][0]

label = training_data[1][0]

print("\nFirst Label :", label)

print("Image Shape :", image.shape)

print("First 20 Pixel Values:")

print(image[:20])

# plt.imshow(image.reshape(28,28), cmap="gray")

# plt.title(f"Digit : {label}")

# plt.axis("off")

# plt.show()
# =====================================================
# Input Layer
# =====================================================

x = image.reshape(784,1)

print("\nInput Layer")

print("Input Shape :", x.shape)

# =====================================================
# Network Architecture
# =====================================================

# =====================================================
# Network Architecture
# =====================================================

input_size = 784
hidden_size = 30
output_size = 10

print("\nNetwork Architecture")
print(f"Input Layer  : {input_size}")
print(f"Hidden Layer : {hidden_size}")
print(f"Output Layer : {output_size}")
# =====================================================
# Initialize Weights
# =====================================================

weights_input_hidden = np.random.randn(hidden_size, input_size) * 0.01

weights_hidden_output = np.random.randn(output_size, hidden_size) * 0.01
# =====================================================
# Initialize Biases
# =====================================================

bias_hidden = np.zeros((hidden_size, 1))

bias_output = np.zeros((output_size, 1))
# =====================================================
# Check Shapes
# =====================================================

print("\nWeight and Bias Shapes")

print("Input → Hidden Weights :", weights_input_hidden.shape)

print("Hidden Bias            :", bias_hidden.shape)

print("Hidden → Output Weights:", weights_hidden_output.shape)

print("Output Bias            :", bias_output.shape)
# =====================================================
# Hidden Layer Input
# =====================================================

z_hidden = np.dot(weights_input_hidden, x) + bias_hidden

print("\nHidden Layer Input (Z¹)")
print("Shape :", z_hidden.shape)
# =====================================================
# Hidden Layer Activation
# =====================================================

a_hidden = sigmoid(z_hidden)

print("\nHidden Layer Activation (A¹)")
print("Shape :", a_hidden.shape)
# =====================================================
# Output Layer Input
# =====================================================

z_output = np.dot(weights_hidden_output, a_hidden) + bias_output

print("\nOutput Layer Input (Z²)")
print("Shape :", z_output.shape)
# =====================================================
# Final Output
# =====================================================

a_output = sigmoid(z_output)

print("\nFinal Output (A²)")
print("Shape :", a_output.shape)

print(a_output)
# =====================================================
# Prediction
# =====================================================

prediction = np.argmax(a_output)

print("\nPredicted Digit :", prediction)

print("Actual Digit    :", label)
# =====================================================
# Prediction Function
# =====================================================

def predict(image):

    x = image.reshape(784,1)

    z_hidden = np.dot(weights_input_hidden, x) + bias_hidden
    a_hidden = sigmoid(z_hidden)

    z_output = np.dot(weights_hidden_output, a_hidden) + bias_output
    a_output = sigmoid(z_output)

    return np.argmax(a_output)
# =====================================================
# Target Vector
# =====================================================

target = np.zeros((10,1))

target[label] = 1

print("\nTarget Vector")

print(target)
# =====================================================
# Loss Function
# =====================================================

loss = 0.5 * np.sum((a_output - target) ** 2)

print("\nLoss")

print(loss)
print("\nPrediction")

print(a_output)

print("\nTarget")

print(target)

print("\nLoss")

print(loss)
# : Backpropagation
# =====================================================

print("\n==============================")
print("BACKPROPAGATION")
print("==============================")

# -----------------------------------------------------
# Step 1 : Output Layer Error
# dL/da = (Prediction - Target)
# -----------------------------------------------------

dL_da = a_output - target

print("\nStep 1 : Output Error")
print("Shape :", dL_da.shape)
print(dL_da)

# -----------------------------------------------------
# Step 2 : Sigmoid Derivative at Output Layer
# σ'(z) = a(1-a)
# -----------------------------------------------------

da_dz = a_output * (1 - a_output)

print("\nStep 2 : Sigmoid Derivative")
print("Shape :", da_dz.shape)
print(da_dz)

# -----------------------------------------------------
# Step 3 : Output Delta
# δ² = dL/da × σ'(z)
# -----------------------------------------------------

delta_output = dL_da * da_dz

print("\nStep 3 : Output Delta")
print("Shape :", delta_output.shape)
print(delta_output)

# -----------------------------------------------------
# Step 4 : Gradient of Hidden→Output Weights
# dW² = δ² × (A¹)ᵀ
# -----------------------------------------------------

dW_output = np.dot(delta_output, a_hidden.T)

print("\nStep 4 : Gradient of Hidden→Output Weights")
print("Shape :", dW_output.shape)

# -----------------------------------------------------
# Step 5 : Gradient of Output Bias
# db² = δ²
# -----------------------------------------------------

db_output = delta_output

print("\nStep 5 : Gradient of Output Bias")
print("Shape :", db_output.shape)

# -----------------------------------------------------
# Step 6 : Hidden Layer Error
# δ¹ = (W²)ᵀδ² ⊙ σ'(Z¹)
# -----------------------------------------------------

delta_hidden = np.dot(
    weights_hidden_output.T,
    delta_output
)

delta_hidden = delta_hidden * a_hidden * (1 - a_hidden)

print("\nStep 6 : Hidden Layer Delta")
print("Shape :", delta_hidden.shape)

# -----------------------------------------------------
# Step 7 : Gradient of Input→Hidden Weights
# dW¹ = δ¹ × Xᵀ
# -----------------------------------------------------

dW_hidden = np.dot(delta_hidden, x.T)

print("\nStep 7 : Gradient of Input→Hidden Weights")
print("Shape :", dW_hidden.shape)

# -----------------------------------------------------
# Step 8 : Gradient of Hidden Bias
# db¹ = δ¹
# -----------------------------------------------------

db_hidden = delta_hidden

print("\nStep 8 : Gradient of Hidden Bias")
print("Shape :", db_hidden.shape)

print("\n==============================")
print("BACKPROPAGATION COMPLETE")
print("==============================")

# =====================================================
# Update Output Layer
# =====================================================
learning_rate = 0.1

weights_hidden_output -= learning_rate * dW_output

bias_output -= learning_rate * db_output
# =====================================================
# Update Hidden Layer
# =====================================================

weights_input_hidden -= learning_rate * dW_hidden

bias_hidden -= learning_rate * db_hidden

print("\nWeights Updated Successfully!")

# =====================================================
# Training Loop
# =====================================================

epochs = 30
learning_rate = 0.1

print("\nStarting Training...\n")

for epoch in range(epochs):

    total_loss = 0

    # Loop through every training image
    for image, label in zip(training_data[0], training_data[1]):

        # ============================================
        # Input
        # ============================================
        x = image.reshape(784, 1)

        # ============================================
        # One-Hot Target Vector
        # ============================================
        target = np.zeros((10, 1))
        target[label] = 1

        # ============================================
        # Forward Propagation
        # ============================================

        # Hidden Layer
        z_hidden = np.dot(weights_input_hidden, x) + bias_hidden
        a_hidden = sigmoid(z_hidden)

        # Output Layer
        z_output = np.dot(weights_hidden_output, a_hidden) + bias_output
        a_output = sigmoid(z_output)

        # ============================================
        # Loss Function
        # ============================================

        loss = 0.5 * np.sum((a_output - target) ** 2)

        total_loss += loss

        # ============================================
        # Backpropagation
        # ============================================

        # Output Layer Error
        delta_output = (a_output - target) * (a_output * (1 - a_output))

        # Hidden → Output Gradients
        dW_output = np.dot(delta_output, a_hidden.T)
        db_output = delta_output

        # Hidden Layer Error
        delta_hidden = np.dot(
            weights_hidden_output.T,
            delta_output
        ) * (a_hidden * (1 - a_hidden))

        # Input → Hidden Gradients
        dW_hidden = np.dot(delta_hidden, x.T)
        db_hidden = delta_hidden

        # ============================================
        # Gradient Descent
        # ============================================

        weights_hidden_output -= learning_rate * dW_output
        bias_output -= learning_rate * db_output

        weights_input_hidden -= learning_rate * dW_hidden
        bias_hidden -= learning_rate * db_hidden

    # ============================================
    # Print Epoch Result
    # ============================================

    print(f"Epoch {epoch+1:2d}/{epochs}   Loss = {total_loss:.4f}")

print("\nTraining Completed Successfully!")
# =====================================================
# Testing
# =====================================================
 
correct = 0
total = len(test_data[0])
for image, label in zip(test_data[0], test_data[1]):
    x = image.reshape(784, 1)

    # Forward Propagation
    z_hidden = np.dot(weights_input_hidden, x) + bias_hidden
    a_hidden = sigmoid(z_hidden)

    z_output = np.dot(weights_hidden_output, a_hidden) + bias_output
    a_output = sigmoid(z_output)

    prediction = np.argmax(a_output)

    if prediction == label:
        correct += 1
    accuracy = (correct / total) * 100

print("\nTesting Complete")
print(f"Correct Predictions : {correct}")
print(f"Total Images        : {total}")
print(f"Accuracy            : {accuracy:.2f}%")

#------------------Test on Original Images---------------------------
correct = 0

for image, label in zip(test_data[0], test_data[1]):

    prediction = predict(image)

    if prediction == label:
        correct += 1

print("Original Accuracy:",
      100 * correct / len(test_data[0]))

#------------------Test on Noisy Images---------------------------
noise_levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

for sigma in noise_levels:

    correct = 0

    for image, label in zip(test_data[0], test_data[1]):

        noisy = add_gaussian_noise(image, sigma)

        prediction = predict(noisy)

        if prediction == label:
            correct += 1

    accuracy = 100 * correct / len(test_data[0])

    print(f"Noise σ={sigma:.2f} : {accuracy:.2f}%")

#-------------------Test with Increased Brightness---------------------------
brightness_levels = [0.1, 0.2, 0.3, 0.4, 0.5]

for amount in brightness_levels:

    correct = 0

    for image, label in zip(test_data[0], test_data[1]):

        bright = increase_brightness(image, amount)

        prediction = predict(bright)

        if prediction == label:
            correct += 1

    accuracy = 100 * correct / len(test_data[0])

    print(f"Brightness +{amount*100:.0f}% : {accuracy:.2f}%")
#-------------------Test with Decreased Brightness---------------------------
brightness_levels = [0.1, 0.2, 0.3, 0.4, 0.5]

for amount in brightness_levels:

    correct = 0

    for image, label in zip(test_data[0], test_data[1]):

        bright = decrease_brightness(image, amount)

        prediction = predict(bright)

        if prediction == label:
            correct += 1

    accuracy = 100 * correct / len(test_data[0])

    print(f"Brightness -{amount*100:.0f}% : {accuracy:.2f}%")
index = 0

plt.figure(figsize=(10,2))

plt.subplot(1,2,1)
plt.imshow(test_data[0][index].reshape(28,28), cmap="gray")
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(add_gaussian_noise(test_data[0][index]).reshape(28,28), cmap="gray")
plt.title("Noise")

#plt.show()
