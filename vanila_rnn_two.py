import numpy as np

#define architecture 
input_size = 1 
hidden_size = 2
output_size = 1

#define input sequence
X = np.array([
    [1.0],
    [0.0],
    [1.0]
])

#initalize weight matrices
U = np.zeros((hidden_size, input_size))  #input to hidden weight
W = np.zeros((hidden_size, hidden_size)) #hidden to hidden weight
V = np.zeros((output_size, hidden_size)) #hidden to output weight

#initialize bias vectors
b_h = np.zeros((hidden_size, 1)) #hidden bias
b_y = np.zeros((output_size, 1)) #output bias

# initalize the inital hidden state
h0 = np.zeros((hidden_size, 1))