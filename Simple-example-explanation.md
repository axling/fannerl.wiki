# Introduction
The point of the simple example is to show the basic functionality in fannerl and FANN and how neural networks work. We are going to create an artificial neural network, ANN, and train it the [XOR](https://en.wikipedia.org/wiki/Exclusive_or) function. XOR is a logical operation that can be described as:
```
    1 xor 1 = 0
    1 xor 0 = 1
    0 xor 1 = 1
    0 xor 0 = 0
```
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

We will use data that are symmetric, i.e. 1 and -1 instead of 1 and 0. Therefore we need to change the activation function. We also set the steepness to 1 as we want our output to be close to the extremes, in this case 1 and -1.
```erlang
fannerl:set_activation_function_all(N, fann_sigmoid_symmetric),
fannerl:set_activation_steepness_all(N, 1),
```
The activation function is set to `fann_sigmoid_symmetric`as the data is symmetric in relation to 0. 

# Training
Now we can get to the actual training part. We can utilize the `fannerl:train/3`function to train our ANN. For this simple example we will train the networks for a chosen amount of epochs as it is called. We use lists:foreach/2 to achieve this. Normally we would like to exit when the training reaches a chosen criteria. The criteria can be that the mean square error, MSE, gets low enough. It is usually not good to overtrain the ANN on a particular set of data as you run a high risk of overfitting your ANN towards the training data. 
```erlang
lists:foreach(
      fun(X) ->
	      ok = fannerl:train(N, {1.0, 1.0}, {-1.0}),
	      ok = fannerl:train(N, {1.0, -1.0}, {1.0}),
	      ok = fannerl:train(N, {-1.0, 1.0}, {1.0}),
	      ok = fannerl:train(N, {-1.0, -1.0}, {-1.0})
      end, lists:seq(1, 100)),
```
This will train our network 100 times. For our interest it could be good to know at this point what the MSE is. For now let's ignore this and reset the MSE so we can try our ANN towards the test data.

```erlang
fannerl:reset_mse(N),
```
# Testing
We should also change the activation function when doing the test:
```erlang
fannerl:set_activation_function_all(N, fann_threshold_symmetric),
```
The `fann_threshould_symmetric` should not be used with training as it will set any value < 0 as -1 and any value >= 0 as 1. It works well though for our example where we want this behavior.

Do the test and print the expected output and the difference:
```erlang
    {Out1} = fannerl:test(N, {1, 1}, {-1}),
    io:format("Test 1,1 -> ~p, expected -1, diff: ~p~n",
	      [Out1, abs(-1 - Out1)]),
    {Out2} = fannerl:test(N, {1, -1}, {1}),
    io:format("Test 1,1 -> ~p, expected 1, diff: ~p~n",
	      [Out2, abs(1 - Out2)]),
    {Out3} = fannerl:test(N, {-1, 1}, {1}),
    io:format("Test 1,1 -> ~p, expected 1, diff: ~p~n",
	      [Out3, abs(1 - Out3)]),
    {Out4} = fannerl:test(N, {-1, -1}, {-1}),
    io:format("Test 1,1 -> ~p, expected -1, diff: ~p~n",
	      [Out4, abs(-1 - Out4)]),
```

# Cleaning up
We should make sure the ANN that we have created is destroyed and we should stop the instance running FANN.
```erlang
fannerl:destroy(N),
fannerl:stop().
```

After this we are done with the coding part. Let's try it out!

# Running the example
I would at this point recommend you to put the code in a file with in a run/0 function, or use the simple.erl example in the fannerl repo under examples/. We need to start erlang with access to the fannerl code. If you stand in the examples folder of the fannerl repo you can start it like this:
```
> erl -pa ../ebin
# Erlang will startup and you will get the erlang shell
> c(simple).
> simple:run().
```

That should generate the following output
```
> simple:run().
It #100, MSE: 0.188231959939003
Test 1,1 -> -1.0, expected -1, diff: 0.0
Test 1,1 -> 1.0, expected 1, diff: 0.0
Test 1,1 -> 1.0, expected 1, diff: 0.0
Test 1,1 -> -1.0, expected -1, diff: 0.0
ok
```
In the example file there is a printout that will show you the iteration and the MSE data. In this case the MSe was at approx 0.19. Running the tests on the input generate a correct response. 

That's it, enjoy!