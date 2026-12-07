
import numpy as np

# Define architecture
input_size = 1
hidden_size = 2
output_size = 1

# Define input sequence
X = np.array([
    [1.0],
    [0.0],
    [1.0]
])

sequence_length = X.shape[0]

# Initialize weights with reproducible random values
np.random.seed(42)

U = np.random.randn(hidden_size, input_size) * 0.1
W = np.random.randn(hidden_size, hidden_size) * 0.1
V = np.random.randn(output_size, hidden_size) * 0.1

# Initialize biases
b_h = np.zeros((hidden_size, 1))
b_y = np.zeros((output_size, 1))

# Initialize initial hidden state
h0 = np.zeros((hidden_size, 1))


# Define the RNN cell
def rnn_cell(x_t, h_previous, U, W, b_h):
    input_contribution = U @ x_t
    recurrent_contribution = W @ h_previous

    a_t = input_contribution + recurrent_contribution + b_h
    h_t = np.tanh(a_t)

    return h_t


# Define sigmoid activation
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Define binary cross-entropy loss
def binary_cross_entropy(y_pred, y_true):
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return np.mean(loss)


# Forward pass through the entire sequence
def rnn_forward(X, U, W, V, b_h, b_y, h0, y_true):

    h_previous = h0.copy()

    # Store h0 as the first hidden state
    hidden_states = [h0.copy()]
    pre_activations = []

    for t in range(len(X)):

        x_t = X[t].reshape(input_size, 1)

        a_t = U @ x_t + W @ h_previous + b_h
        h_t = np.tanh(a_t)

        pre_activations.append(a_t.copy())
        hidden_states.append(h_t.copy())

        h_previous = h_t

    # Use final hidden state for many-to-one prediction
    h_final = hidden_states[-1]

    z = V @ h_final + b_y
    y_pred = sigmoid(z)

    loss = binary_cross_entropy(y_pred, y_true)

    cache = {
        "hidden_states": hidden_states,
        "pre_activations": pre_activations,
        "y_pred": y_pred
    }

    return loss, cache


# Backpropagation through time
def rnn_backward(X, y_true, U, W, V, b_h, b_y, cache):

    hidden_states = cache["hidden_states"]
    y_pred = cache["y_pred"]

    # Initialize gradients
    dU = np.zeros_like(U)
    dW = np.zeros_like(W)
    dV = np.zeros_like(V)

    db_h = np.zeros_like(b_h)
    db_y = np.zeros_like(b_y)

    # Calculate output layer gradients
    dz = y_pred - y_true

    dV = dz @ hidden_states[-1].T
    db_y = dz.copy()

    # Gradient flowing into final hidden state
    dh = V.T @ dz

    # Backpropagate from the final time step to the first
    for t in reversed(range(len(X))):

        x_t = X[t].reshape(input_size, 1)

        h_t = hidden_states[t + 1]
        h_previous = hidden_states[t]

        # Derivative of tanh
        delta_hidden = dh * (1 - h_t ** 2)

        # Accumulate gradients for shared parameters
        dU += delta_hidden @ x_t.T
        dW += delta_hidden @ h_previous.T
        db_h += delta_hidden

        # Propagate gradient to previous hidden state
        dh = W.T @ delta_hidden

    gradients = {
        "U": dU,
        "W": dW,
        "V": dV,
        "b_h": db_h,
        "b_y": db_y
    }

    return gradients


# Numerical gradient checking
def numerical_gradient(
    X, y_true, parameters, h0, param_name, epsilon=1e-5
):

    parameter = parameters[param_name]
    numerical_grad = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):

        original_value = parameter[index]

        # Calculate loss with parameter increased
        parameter[index] = original_value + epsilon

        loss_plus, _ = rnn_forward(
            X,
            parameters["U"],
            parameters["W"],
            parameters["V"],
            parameters["b_h"],
            parameters["b_y"],
            h0,
            y_true
        )

        # Calculate loss with parameter decreased
        parameter[index] = original_value - epsilon

        loss_minus, _ = rnn_forward(
            X,
            parameters["U"],
            parameters["W"],
            parameters["V"],
            parameters["b_h"],
            parameters["b_y"],
            h0,
            y_true
        )

        # Centered finite difference
        numerical_grad[index] = (
            loss_plus - loss_minus
        ) / (2 * epsilon)

        # Restore original parameter
        parameter[index] = original_value

    return numerical_grad


# Stage 5 execution

y_true = np.array([[1.0]])

# Run forward pass
loss, cache = rnn_forward(
    X, U, W, V, b_h, b_y, h0, y_true
)

# Run backward pass
gradients = rnn_backward(
    X, y_true, U, W, V, b_h, b_y, cache
)

print("Forward pass")
print("Prediction:")
print(cache["y_pred"])
print("Loss:")
print(loss)

print("\nAnalytical gradients")

for name, gradient in gradients.items():
    print(f"\nGradient for {name}:")
    print(gradient)


# Compare analytical and numerical gradients
parameters = {
    "U": U,
    "W": W,
    "V": V,
    "b_h": b_h,
    "b_y": b_y
}

print("\nGradient checking")

for name in parameters:

    numerical_grad = numerical_gradient(
        X, y_true, parameters, h0, name
    )

    analytical_grad = gradients[name]

    numerator = np.linalg.norm(
        analytical_grad - numerical_grad
    )

    denominator = (
        np.linalg.norm(analytical_grad)
        + np.linalg.norm(numerical_grad)
        + 1e-12
    )

    relative_error = numerator / denominator

    print(f"\n{name}:")
    print("Analytical gradient:")
    print(analytical_grad)

    print("Numerical gradient:")
    print(numerical_grad)

    print("Relative error:")
    print(relative_error)
