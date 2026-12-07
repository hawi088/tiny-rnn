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

# Forget gate formula f_t = sigmoid(W_f * x_t + U_f * h_{t-1} + b_f)
# Forget gate parameters
W_f = np.zeros((hidden_size , input_size))    #learns how the current input influences the forget gate
U_f = np.zeros((hidden_size , hidden_size))   #learns how the previous hidden state influences the forget gate 
b_f = np.zeros((hidden_size , 1))             #learns the bias of the forget gate

# input gate formula i_t = sigmoid(W_i * x_t + U_i * h_{t-1} + b_i)
# input gate parameters
W_i = np.zeros((hidden_size , input_size))
U_i = np.zeros((hidden_size , hidden_size))
b_i = np.zeros((hidden_size , 1))

# candidate cell state formula \tilde{C}_t = tanh(W_c * x_t + U_c * h_{t-1} + b_c)
# candidate cell state parameters
W_c = np.zeros((hidden_size , input_size)) #learns how the current input contributes to the proposed new information
U_c = np.zeros((hidden_size , hidden_size)) #learns how the previous hidden state contributes to the proposed new information
b_c = np.zeros((hidden_size , 1)) #learns the bias of the candidate cell state

# output gate parameters
W_o = np.zeros((hidden_size , input_size))
U_o = np.zeros((hidden_size , hidden_size))
b_o = np.zeros((hidden_size , 1))

# Final prediction parameters
V = np.zeros((output_size , hidden_size))
b_y = np.zeros((output_size , 1))