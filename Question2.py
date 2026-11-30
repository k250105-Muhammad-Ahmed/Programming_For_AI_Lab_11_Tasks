import numpy as np


def relu(Z):
  return np.maximum(0, Z)


def sigmoid(Z):
  return 1 / (1 + np.exp(-Z))


def softmax(Z):
  E = np.exp(Z - Z.max(axis=1, keepdims=True))
  return E / E.sum(axis=1, keepdims=True)


def init_params(layer_sizes, seed=7):
  np.random.seed(seed)
  params = {}
  total_params = 0

  for l in range(1, len(layer_sizes)):
    n, m = layer_sizes[l - 1], layer_sizes[l]
    params[f"W{l}"] = np.random.randn(n, m) * 0.5
    params[f"b{l}"] = np.zeros((1, m))

    layer_params = n * m + m
    total_params += layer_params
    print(
        f"Layer {l}: W{l} shape = {params[f'W{l}'].shape}, "
        f"b{l} shape = {params[f'b{l}'].shape} -> {layer_params} params"
    )

  print(f"Total parameters confirmed: {total_params}\n")
  return params


def forward(X, params, hidden_act="relu"):
  cache = {"A0": X}
  A = X
  num_layers = len(params) // 2
  act_fn = relu if hidden_act == "relu" else sigmoid

  for l in range(1, num_layers + 1):
    Z = A @ params[f"W{l}"] + params[f"b{l}"]
    A = softmax(Z) if l == num_layers else act_fn(Z)

    cache[f"Z{l}"] = Z
    cache[f"A{l}"] = A
    print(f"After Layer {l} ({hidden_act if l < num_layers else 'softmax'}): shape = {A.shape}")

  return A, cache


layer_sizes = [3, 4, 3, 2]
np.random.seed(7)
X = np.random.rand(6, 3)

params = init_params(layer_sizes, seed=7)

print("=== Forward Pass (ReLU) ===")
probs_relu, cache_relu = forward(X, params, hidden_act="relu")
print("Output probabilities:\n", np.round(probs_relu, 4))
print("Predicted classes:", np.argmax(probs_relu, axis=1))
print("Row sums:", np.round(probs_relu.sum(axis=1), 6))

zeros_relu = (cache_relu["A1"] == 0).sum() + (cache_relu["A2"] == 0).sum()
print(f"Exact zeros in hidden layers (ReLU): {zeros_relu}\n")

print("=== Forward Pass (Sigmoid) ===")
probs_sig, cache_sig = forward(X, params, hidden_act="sigmoid")
zeros_sig = (cache_sig["A1"] == 0).sum() + (cache_sig["A2"] == 0).sum()
print(f"Exact zeros in hidden layers (Sigmoid): {zeros_sig}")