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
    return h_t, c_t
# store hidden states and cell states for each time step
hidden_states = []
cell_states = []

#initalize states
h_previous = h0
c_previous = c0

#process a given sequence
for t in range(sequence_length):
    #Get current input
    x_t = X[t].reshape(input_size,1)
    #pass through the same LSTM cell
    h_t, c_t, = lstm_cell(
        x_t,
        h_previous,
        c_previous
    )
    #store state
    hidden_states.append(h_t)
    cell_states.append(c_t)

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