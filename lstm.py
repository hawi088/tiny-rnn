import numpy as np
input_size =  1
hidden_size =  2
output_size =  1
sequence_length =  3

X = np.array([
    [1.0],
    [0.0],
    [1.0]
])

y_true = np.array([[1.0]])

h0 = np.zeros((hidden_size, 1))
c0 = np.zeros((hidden_size, 1))

np.random.seed(42)  # For reproducibility


# Forget gate formula f_t = sigmoid(W_f * x_t + U_f * h_{t-1} + b_f)
# Forget gate parameters
W_f = np.random.randn(hidden_size , input_size) * 0.1    #learns how the current input influences the forget gate
U_f = np.random.randn(hidden_size , hidden_size) * 0.1   #learns how the previous hidden state influences the forget gate 
b_f = np.zeros((hidden_size , 1))             #learns the bias of the forget gate

# input gate formula i_t = sigmoid(W_i * x_t + U_i * h_{t-1} + b_i)
# input gate parameters
W_i = np.random.randn(hidden_size , input_size) * 0.1
U_i = np.random.randn(hidden_size , hidden_size) * 0.1
b_i = np.zeros((hidden_size , 1))

# candidate cell state formula \tilde{C}_t = tanh(W_c * x_t + U_c * h_{t-1} + b_c)
# candidate cell state parameters
W_c = np.random.randn(hidden_size , input_size) * 0.1 #learns how the current input contributes to the proposed new information
U_c = np.random.randn(hidden_size , hidden_size) * 0.1 #learns how the previous hidden state contributes to the proposed new information
b_c = np.zeros((hidden_size , 1)) #learns the bias of the candidate cell state

# output gate parameters
W_o = np.random.randn(hidden_size , input_size) * 0.1
U_o = np.random.randn(hidden_size , hidden_size) * 0.1
b_o = np.zeros((hidden_size , 1))

# Final prediction parameters
V = np.random.randn(output_size , hidden_size) * 0.1
b_y = np.zeros((output_size , 1))

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def tanh(x):
    return np.tanh(x)

x_t = X[0].reshape(-1, 1)  # Current input
h_previous = h0  # Previous hidden state
c_previous = c0  # Previous cell state

#single cell
def lstm_cell(x_t,h_previous,c_previous):
    #forget gate
    f_t = sigmoid(W_f @ x_t + U_f @ h_previous + b_f)
    #input gate
    i_t = sigmoid(W_i @ x_t + U_i @ h_previous + b_i)
    #candidate cell state
    c_candidate = tanh(W_c @ x_t + U_c @ h_previous + b_c)
    #update cell state
    c_t = f_t * c_previous + i_t * c_candidate
    #output gate
    o_t = sigmoid(W_o @ x_t + U_o @ h_previous + b_o)
    #new hidden state
    h_t = o_t * tanh(c_t)
    #save everythinf that is needed for backpropagation
    cache={
        "x_t": x_t,
        "h_previous": h_previous,
        "c_previous": c_previous,
        "f_t": f_t,
        "i_t": i_t,
        "c_candidate": c_candidate,
        "c_t": c_t,
        "o_t": o_t,
        "h_t": h_t

    }
    return h_t, c_t, cache
# store hidden states and cell states for each time step
hidden_states = []
cell_states = []

#initalize states
h_previous = h0
c_previous = c0
caches = []
#process a given sequence
for t in range(sequence_length):
    #Get current input
    x_t = X[t].reshape(input_size,1)
    #pass through the same LSTM cell
    h_t, c_t, cache = lstm_cell(
        x_t,
        h_previous,
        c_previous
    )
    #store state
    hidden_states.append(h_t)
    cell_states.append(c_t)
    caches.append(cache)

    #pass the current state to the next time step
    h_previous = h_t
    c_previous = c_t

h_final = hidden_states[-1]
#output layer
z_y = V @ h_final + b_y
y_pred = sigmoid(z_y)

def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-15  # to avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)  # clip predictions to avoid log(0)
    loss = - (y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return np.mean(loss)
loss = binary_cross_entropy(y_true, y_pred)

#activation function derivatives
def sigmoid_derivative_from_output(sigmoid_output):
    return sigmoid_output * (1 - sigmoid_output)
def tanh_derivative_from_output(tanh_output):
    return 1 - tanh_output ** 2
def output_layer_backward(y_true, y_pred, h_final):
    dz_y = y_pred - y_true  # derivative of loss w.r.t z_y
    dV = dz_y @ h_final.T  # gradient w.r.t V
    db_y = dz_y  # gradient w.r.t b_y
    dh_final = V.T @ dz_y  # gradient w.r.t h_final
    return dV, db_y, dh_final

def lstm_backward(caches, dh_final):

    # Initialize parameter gradients
    grads = {
        "W_f": np.zeros_like(W_f),
        "U_f": np.zeros_like(U_f),
        "b_f": np.zeros_like(b_f),

        "W_i": np.zeros_like(W_i),
        "U_i": np.zeros_like(U_i),
        "b_i": np.zeros_like(b_i),

        "W_c": np.zeros_like(W_c),
        "U_c": np.zeros_like(U_c),
        "b_c": np.zeros_like(b_c),

        "W_o": np.zeros_like(W_o),
        "U_o": np.zeros_like(U_o),
        "b_o": np.zeros_like(b_o),

        "V": np.zeros_like(V),
        "b_y": np.zeros_like(b_y)
    }

    # Gradients arriving from the output layer
    dh_next = dh_final
    dc_next = np.zeros_like(c0)

    # Traverse backward through time
    for cache in reversed(caches):

        # Retrieve cached values
        x = cache["x_t"]
        h_previous = cache["h_previous"]
        c_previous = cache["c_previous"]

        f_t = cache["f_t"]
        i_t = cache["i_t"]
        candidate = cache["c_candidate"]
        c = cache["c_t"]
        o = cache["o_t"]

        # 1. Hidden state -> output gate
        tanh_c = np.tanh(c)

        do = dh_next * tanh_c
        dz_o = do * sigmoid_derivative_from_output(o)

        # 2. Hidden state -> cell state
        dc = (
            dh_next * o
            * tanh_derivative_from_output(tanh_c)
            + dc_next
        )

        # 3. Cell state -> forget gate
        df = dc * c_previous
        dz_f = df * sigmoid_derivative_from_output(f_t)

        # 4. Cell state -> input gate
        di = dc * candidate
        dz_i = di * sigmoid_derivative_from_output(i_t)

        # 5. Cell state -> candidate
        d_candidate = dc * i_t
        dz_c = (
            d_candidate
            * tanh_derivative_from_output(candidate)
        )

        # Gradient to previous cell state
        dc_previous = dc * f_t

        # 6. Accumulate parameter gradients

        # Forget gate
        grads["W_f"] += dz_f @ x.T
        grads["U_f"] += dz_f @ h_previous.T
        grads["b_f"] += dz_f

        # Input gate
        grads["W_i"] += dz_i @ x.T
        grads["U_i"] += dz_i @ h_previous.T
        grads["b_i"] += dz_i

        # Candidate
        grads["W_c"] += dz_c @ x.T
        grads["U_c"] += dz_c @ h_previous.T
        grads["b_c"] += dz_c

        # Output gate
        grads["W_o"] += dz_o @ x.T
        grads["U_o"] += dz_o @ h_previous.T
        grads["b_o"] += dz_o

        # 7. Propagate gradient to previous hidden state
        dh_previous = (
            U_f.T @ dz_f
            + U_i.T @ dz_i
            + U_c.T @ dz_c
            + U_o.T @ dz_o
        )

        # Carry gradients to preceding time step
        dh_next = dh_previous
        dc_next = dc_previous

    return grads

def backward_pass(y_true, y_pred, caches):

    h_final = caches[-1]["h_t"]

    # Output layer gradients
    dV, db_y, dh_final = output_layer_backward(
        y_true,
        y_pred,
        h_final
    )

    # LSTM gradients
    grads = lstm_backward(caches, dh_final)

    # Add output layer gradients
    grads["V"] = dV
    grads["b_y"] = db_y

    return grads
