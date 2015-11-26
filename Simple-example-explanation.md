# Introduction
The point of the simple example is to show the basic functionality in fannerl and FANN and how neural networks work. We are going to create an artificial neural network, ANN, and train it the [XOR](https://en.wikipedia.org/wiki/Exclusive_or) function. XOR is a logical operation that can be described as:
    1 xor 1 = 0
    1 xor 0 = 1
    0 xor 1 = 1
    0 xor 0 = 0
We want to be able to feed the ANN 1 and 1 and it should output 0 and likewise for the other data. To achieve this we need to train the ANN. 

# Setting up
We need to start fannerl to be able to create ANNs. Basically what we will do is to start an erlang process that will handle the communication with FANN which is written in C. Assume this will be added to a file.
```erlang
fannerl:start(),
```

Now we need to create our ANN. The network will need at least 2 input neurons and one output neuron. To achieve the linear separability needed to learn XOR we also need to add neurons to the hidden layer. Let's add 2 neurons.
```erlang
N = fannerl:create({2,3,1}),
```
Store the created network reference in a variable, I choose to store it in N.
 