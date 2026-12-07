
import numpy as np
import matplotlib.pyplot as plt

sequence_length = 50

W = 0.5
h_previous = 0.0

hidden_states = []

# Forward pass
for t in range(sequence_length):
    a_t = W * h_previous
    h_t = np.tanh(a_t)

    hidden_states.append(h_t)
    h_previous = h_t

# Backward pass
gradients = np.zeros(sequence_length)

# Start with a gradient of 1 at the final hidden state
dh = 1.0

for t in reversed(range(sequence_length)):
    h_t = hidden_states[t]

    # Derivative of tanh
    tanh_derivative = 1 - h_t ** 2

    # Gradient through the recurrent connection
    dh = dh * tanh_derivative * W

    gradients[t] = dh

# Display selected gradients
print("Gradient magnitudes:")

for t in [0, 4, 9, 19, 29, 39, 49]:
    print(f"Time step {t + 1}: {abs(gradients[t]):.12f}")

# Plot gradient magnitudes
plt.figure(figsize=(10, 5))
plt.plot(range(1, sequence_length + 1), np.abs(gradients))
plt.xlabel("Time step")
plt.ylabel("Gradient magnitude")
plt.title("Vanishing Gradient in a Vanilla RNN")
plt.yscale("log")
plt.grid(True)
plt.show()
