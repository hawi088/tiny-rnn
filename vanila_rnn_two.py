
import numpy as np

input_size = 1
hidden_size = 2
output_size = 1
sequence_length = 3

X = np.array([
    [1.0],
    [0.0],
    [1.0]
])

np.random.seed(42)

U = np.random.randn(hidden_size, input_size) * 0.1
W = np.random.randn(hidden_size, hidden_size) * 0.1
V = np.random.randn(output_size, hidden_size) * 0.1

b_h = np.zeros((hidden_size, 1))
b_y = np.zeros((output_size, 1))
h0 = np.zeros((hidden_size, 1))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def binary_cross_entropy(y_pred, y_true):
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1.0 - epsilon)

    loss = -(
        y_true * np.log(y_pred)
        + (1.0 - y_true) * np.log(1.0 - y_pred)
    )

    return np.mean(loss)


def rnn_cell(x_t, h_previous, U, W, b_h):
    a_t = U @ x_t + W @ h_previous + b_h
    h_t = np.tanh(a_t)

    return h_t


def rnn_forward(X, U, W, V, b_h, b_y, h0, y_true):
    h_previous = h0.copy()
    hidden_states = [h0.copy()]
    pre_activations = []

    for t in range(len(X)):
        x_t = X[t].reshape(input_size, 1)

        a_t = U @ x_t + W @ h_previous + b_h
        h_t = np.tanh(a_t)

        pre_activations.append(a_t.copy())
        hidden_states.append(h_t.copy())

        h_previous = h_t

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


def rnn_backward(X, y_true, U, W, V, b_h, b_y, cache):
    hidden_states = cache["hidden_states"]
    y_pred = cache["y_pred"]

    dU = np.zeros_like(U)
    dW = np.zeros_like(W)
    dV = np.zeros_like(V)
    db_h = np.zeros_like(b_h)
    db_y = np.zeros_like(b_y)

    dz = y_pred - y_true

    dV = dz @ hidden_states[-1].T
    db_y = dz.copy()

    dh = V.T @ dz

    for t in reversed(range(len(X))):
        x_t = X[t].reshape(input_size, 1)

        h_t = hidden_states[t + 1]
        h_previous = hidden_states[t]

        delta_hidden = dh * (1 - h_t ** 2)

        dU += delta_hidden @ x_t.T
        dW += delta_hidden @ h_previous.T
        db_h += delta_hidden

        dh = W.T @ delta_hidden

    gradients = {
        "U": dU,
        "W": dW,
        "V": dV,
        "b_h": db_h,
        "b_y": db_y
    }

    return gradients


def numerical_gradient(X, y_true, U, W, V, b_h, b_y, h0, parameter, epsilon=1e-5):
    numerical_grad = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):
        original_value = parameter[index]

        parameter[index] = original_value + epsilon

        loss_plus, _ = rnn_forward(
            X, U, W, V, b_h, b_y, h0, y_true
        )

        parameter[index] = original_value - epsilon

        loss_minus, _ = rnn_forward(
            X, U, W, V, b_h, b_y, h0, y_true
        )

        numerical_grad[index] = (
            loss_plus - loss_minus
        ) / (2 * epsilon)

        parameter[index] = original_value

    return numerical_grad


def update_parameters(parameters, gradients, learning_rate):
    for name in parameters:
        parameters[name] -= learning_rate * gradients[name]

    return parameters


def train_rnn(X, y_true, U, W, V, b_h, b_y, h0, learning_rate, epochs):
    parameters = {
        "U": U.copy(),
        "W": W.copy(),
        "V": V.copy(),
        "b_h": b_h.copy(),
        "b_y": b_y.copy()
    }

    losses = []

    for epoch in range(epochs):
        loss, cache = rnn_forward(
            X,
            parameters["U"],
            parameters["W"],
            parameters["V"],
            parameters["b_h"],
            parameters["b_y"],
            h0,
            y_true
        )

        gradients = rnn_backward(
            X,
            y_true,
            parameters["U"],
            parameters["W"],
            parameters["V"],
            parameters["b_h"],
            parameters["b_y"],
            cache
        )

        update_parameters(parameters, gradients, learning_rate)

        losses.append(loss)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")

    final_loss, final_cache = rnn_forward(
        X,
        parameters["U"],
        parameters["W"],
        parameters["V"],
        parameters["b_h"],
        parameters["b_y"],
        h0,
        y_true
    )

    return parameters, losses, final_loss, final_cache


y_true = np.array([[1.0]])
learning_rates = [0.001, 0.01, 0.1, 1.0]
epochs = 1000

experiment_results = {}

for learning_rate in learning_rates:
    print(f"\nTraining with learning rate: {learning_rate}")

    trained_parameters, losses, final_loss, final_cache = train_rnn(
        X,
        y_true,
        U,
        W,
        V,
        b_h,
        b_y,
        h0,
        learning_rate,
        epochs
    )

    experiment_results[learning_rate] = {
        "parameters": trained_parameters,
        "losses": losses,
        "final_loss": final_loss,
        "prediction": final_cache["y_pred"]
    }

    print(f"Initial loss: {losses[0]:.6f}")
    print(f"Final loss: {final_loss:.6f}")
    print(f"Final prediction: {final_cache['y_pred'][0, 0]:.6f}")


print("\nLEARNING RATE COMPARISON")

for learning_rate, results in experiment_results.items():
    print(
        f"Learning rate: {learning_rate:<6} "
        f"Initial loss: {results['losses'][0]:.6f} "
        f"Final loss: {results['final_loss']:.6f}"
    )
