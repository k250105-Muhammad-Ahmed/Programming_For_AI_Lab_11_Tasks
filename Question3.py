import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPClassifier

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_or = np.array([0, 1, 1, 1])
y_nand = np.array([1, 1, 1, 0])
y_xor = np.array([0, 1, 1, 0])

def step(z):
  return 1 if z >= 0 else 0

def train_perceptron(X, y, lr=0.1, epochs=20):
  w = np.zeros(2)
  b = 0.0
  for _ in range(epochs):
    for xi, target in zip(X, y):
      error = target - step(np.dot(w, xi) + b)
      w += lr * error * xi
      b += lr * error
  return w, b

print("Part 1 Single Perceptron Results")
for name, y in [("OR", y_or), ("NAND", y_nand), ("XOR", y_xor)]:
  w, b = train_perceptron(X, y)
  preds = [step(np.dot(w, xi) + b) for xi in X]
  learned = preds == y.tolist()
  print(f"{name:4s} -> Predictions: {preds} | Learned correctly? {learned}")


W1 = np.array([
    [1.0, -1.0],  
    [1.0, -1.0],
])  
b1 = np.array([-0.5, 1.5])


W2 = np.array([[1.0], [1.0]])
b2 = np.array([-1.5])

step_vec = np.vectorize(step)
H = step_vec(X @ W1 + b1)  
Y_hat = step_vec(H @ W2 + b2)  

print("\nPart 2: 2-2-1 Hand-Crafted XOR Truth Table ")
print("x1 | x2 | h1 (OR) | h2 (NAND) | Output (XOR)")
print("-" * 44)
for i in range(len(X)):
  print(f" {X[i, 0]} |  {X[i, 1]} |    {H[i, 0]}    |     {H[i, 1]}     |      {Y_hat[i, 0]}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for i in range(len(X)):
  marker = "o" if y_xor[i] == 1 else "s"
  color = "tab:blue" if y_xor[i] == 1 else "tab:red"
  axes[0].scatter(X[i, 0], X[i, 1], c=color, marker=marker, s=120, edgecolors="k")
  axes[0].text(X[i, 0] + 0.05, X[i, 1] + 0.05, f"({X[i,0]},{X[i,1]}) -> {y_xor[i]}")
axes[0].set_title("Input Space (x1, x2) — Not Linearly Separable")
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_xlim(-0.3, 1.4)
axes[0].set_ylim(-0.3, 1.4)
axes[0].grid(True, alpha=0.3)

for i in range(len(H)):
  marker = "o" if y_xor[i] == 1 else "s"
  color = "tab:blue" if y_xor[i] == 1 else "tab:red"
  offset = 0.06 if i == 2 else 0.0  
  axes[1].scatter(H[i, 0], H[i, 1], c=color, marker=marker, s=120, edgecolors="k")
  axes[1].text(H[i, 0] + 0.05, H[i, 1] + 0.04 + offset, f"x=({X[i,0]},{X[i,1]}) -> {y_xor[i]}")

h1_vals = np.linspace(-0.2, 1.4, 100)
axes[1].plot(h1_vals, 1.5 - h1_vals, "g--", label="Decision Boundary (h1 + h2 = 1.5)")
axes[1].set_title("Hidden Space (h1, h2) — Linearly Separable")
axes[1].set_xlabel("h1 (OR)")
axes[1].set_ylabel("h2 (NAND)")
axes[1].set_xlim(-0.3, 1.5)
axes[1].set_ylim(-0.3, 1.5)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nPart 4: MLPClassifier Runs Solved (Seeds 0 to 9) ")
for hidden_size in [(2,), (4,)]:
  solved_count = 0
  for seed in range(10):
    mlp = MLPClassifier(hidden_layer_sizes=hidden_size, activation="tanh", solver="lbfgs", max_iter=1000, random_state=seed)
    mlp.fit(X, y_xor)
    if np.array_equal(mlp.predict(X), y_xor):
      solved_count += 1
  print(f"hidden_layer_sizes={hidden_size}: Solved {solved_count}/10 runs")