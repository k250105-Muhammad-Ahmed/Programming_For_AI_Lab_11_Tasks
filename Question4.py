import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

digits = load_digits()
X, y = digits.data, digits.target

print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", len(digits.target_names))

fig, axes = plt.subplots(1, 5, figsize=(10, 3))
for i in range(5):
  axes[i].imshow(digits.images[i], cmap="gray")
  axes[i].set_title(f"Label: {y[i]}")
  axes[i].axis("off")
plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

architectures = [(10,), (64,), (128, 64), (256, 128, 64)]
models = {}

print("\nModel Comparison:")
for arch in architectures:
  mlp = MLPClassifier(hidden_layer_sizes=arch, max_iter=500, random_state=42)
  start_time = time.time()
  mlp.fit(X_train, y_train)
  train_time = time.time() - start_time

  acc = accuracy_score(y_test, mlp.predict(X_test))
  total_params = sum(W.size + b.size for W, b in zip(mlp.coefs_, mlp.intercepts_))
  models[arch] = mlp

  print(f"Hidden {str(arch):15s} | Accuracy: {acc:.4f} | Params:"
    f" {total_params:6d} | Time: {train_time:.4f}s"
  )

target_mlp = models[(128, 64)]
print("\nShapes for (128, 64) model:")
for i, (W, b) in enumerate(zip(target_mlp.coefs_, target_mlp.intercepts_)):
  print(f"Layer {i + 1}: W{i + 1} shape = {W.shape}, b{i + 1} shape = {b.shape}")

flow = [X_test.shape[1]] + [W.shape[1] for W in target_mlp.coefs_]
print("Data flow of one sample:", " -> ".join(map(str, flow)))


def relu(Z):
  return np.maximum(0, Z)


def softmax(Z):
  E = np.exp(Z - np.max(Z, axis=1, keepdims=True))
  return E / np.sum(E, axis=1, keepdims=True)


def manual_predict_proba(X_sample, model):
  A = X_sample
  for i in range(len(model.coefs_) - 1):
    A = relu(A @ model.coefs_[i] + model.intercepts_[i])
  Z_out = A @ model.coefs_[-1] + model.intercepts_[-1]
  return softmax(Z_out)


sample_X = X_test[:5]
manual_probs = manual_predict_proba(sample_X, target_mlp)
sklearn_probs = target_mlp.predict_proba(sample_X)

print("\nManual probabilities (first 5 test samples):")
print(np.round(manual_probs, 4))
print("Matches sklearn predict_proba:", np.allclose(manual_probs, sklearn_probs))