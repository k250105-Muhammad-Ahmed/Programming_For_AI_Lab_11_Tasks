import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0,z)

def tanh(z):
    return np.tanh(z)

def sigmoid_derivative(z):
  s = sigmoid(z)
  return s * (1 - s)


def tanh_derivative(z):
  t = tanh(z)
  return 1 - t**2


def relu_derivative(z):
  return np.where(z > 0, 1.0, 0.0)

def neuron(x, w, b, activation):
    z=np.dot(x,w)+b

    key=activation.lower()

    activations = {"sigmoid": sigmoid, "tanh": tanh, "relu": relu}
    
    if key not in activations:
       raise ValueError("Invalid key")
           
    output=activations[key](z)

    print(f"{key.upper():<7} | z = {z:.4f} | output = {output:.4f}")
    return output,z

def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

x = np.array([0.6, -0.3, 0.8, 0.1])
w = np.array([0.5, 0.9, -0.4, 0.7])
b = -0.2

activationDer = {"sigmoid": sigmoid_derivative, "tanh": tanh_derivative, "relu": relu_derivative}
activations=['sigmoid','tanh','relu']
z=None
for act in activations:
   output,z=neuron(x,w,b,act)
   print(f"Derivative {act.upper()} | {(activationDer[act](z)):.4f}")

z_range = np.linspace(-6, 6, 400)

fig,axes=plt.subplots(1,2,figsize=(13,5))

axes[0].plot(z_range, sigmoid(z_range), label="Sigmoid: sigma(z)", lw=2)
axes[0].plot(z_range, tanh(z_range), label="Tanh: tanh(z)", lw=2)
axes[0].plot(z_range, relu(z_range), label="ReLU: max(0, z)", lw=2)
axes[0].axhline(0, color="gray", lw=0.8)
axes[0].axvline(0, color="gray", lw=0.8)
axes[0].set_title("Activation Functions ( in [-6, 6])")
axes[0].set_xlabel("Weighted Sum (z)")
axes[0].set_ylabel("Activation Output f(z)")
axes[0].set_ylim(-1.5, 6.2)
axes[0].legend()


axes[1].plot(z_range, sigmoid_derivative(z_range), label="Sigmoid': sigma'(z)", lw=2)
axes[1].plot(z_range, tanh_derivative(z_range), label="Tanh': tanh'(z)", lw=2)
axes[1].plot(z_range, relu_derivative(z_range), label="ReLU': ReLU'(z)", lw=2)
axes[1].axhline(0, color="gray", lw=0.8)
axes[1].axvline(0, color="gray", lw=0.8)
axes[1].set_title("Derivatives of Activation Functions (z in [-6, 6])")
axes[1].set_xlabel("Weighted Sum (z)")
axes[1].set_ylabel("Derivative f'(z)")
axes[1].set_ylim(-0.1, 1.2)
axes[1].legend()

plt.tight_layout()
plt.show()

print("Softmax Results: ")
scores=np.array([[3.0, 1.0,0.2, -1.0]])
ZVal=softmax(scores)
print(ZVal)
print(round(np.sum(ZVal),4))
print("After 100: ")
scores=scores+100
ZVal=softmax(scores)
print(ZVal)
print(round(np.sum(ZVal),4))