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
#fixed seed to make initalization repreducible
np.random.seed(42)
#initalize weight matrices
U = np.random.randn(hidden_size, input_size) * 0.1  #input to hidden weight
W = np.random.randn(hidden_size, hidden_size) * 0.1 #hidden to hidden weight
V = np.random.randn(output_size, hidden_size) * 0.1 #hidden to output weight

#initialize bias vectors
b_h = np.zeros((hidden_size, 1)) #hidden bias
b_y = np.zeros((output_size, 1)) #output bias

# initalize the inital hidden state
h0 = np.zeros((hidden_size, 1))

#define the rnn cell
def rnn_cell(x_t,h_previous, U, V, b_h):
    #input contribution
    input_contribution = U@x_t
    #recurrent contribution
    recurrent_contribution = W@h_previous
    #combine contributions and add bias
    a_t = input_contribution + recurrent_contribution + b_h
    #apply activation function
    h_t = np.tanh(a_t)
    return h_t

#unroll through time
h_previous = h0
hidden_states = []

#process the sequence one input at a time
for t in range(X.shape[0]):
    #extract the current input
    x_t = X[t].reshape(-1, 1)  #reshape to column vector
    #pass the current input and the previous hidden state through the RNN cell
    h_t = rnn_cell(x_t, h_previous, U, V, b_h)
    #store the current hidden state
    hidden_states.append(h_t)
    #update the previous hidden state
    h_previous = h_t
    