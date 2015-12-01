# Robot Example
This is a translation of the FANN [robot.c](https://github.com/libfann/fann/blob/master/examples/robot.c) example to fannerl. It is not a direct translation as we will use some different constructs in fannerl than in the C example. I will also take the opportunity to explain some basic FANN/fannerl concepts.

You can check the fannerl example [robot.erl here](https://github.com/axling/fannerl/blob/master/examples/robot.erl).

## Startup
We use the [robot.train](https://github.com/axling/fannerl/blob/master/datasets/robot.train) and [robot.test](https://github.com/axling/fannerl/blob/master/datasets/robot.test) data found in both FANN and fannerl. We will train our artificial neural network, ANN, on these datasets.

First we need to start the fannerl port which will interface FANN.
```erlang
fannerl:start(),
```
The dataset in question have 48 input neurons and 3 output neurons. We will use one hidden layer for this network and we can use the double amount of neurons in the hidden layer. We want to train the network to a certain desired error.
```erlang
NumHiddenNeuron = 96,
DesiredError = 0.001,
```
We also need to load our training data before we start any training.
```erlang
DatasetDir = code:lib_dir(fannerl, datasets),
Train = fannerl:read_train_from_file(filename:join(DatasetDir, "robot.train")),
```
We fetch the training data from the repos dataset dir. To be on the safe side we fetch the size of the inout data vector and output data vector. This will help us when we create the ANN. If we know and are certain of these values, then we could skip this step.
```erlang
TrainParams = fannerl:get_train_params(Train),
NumInput = maps:get(num_input, TrainParams),
NumOutput = maps:get(num_output, TrainParams),
```
With this data we can go ahead and create the ANN.
```erlang
Network = fannerl:create({NumInxput, NumHiddenNeuron, NumOutput},
			     #{training_algorithm => fann_train_incremental,
			       learning_momentum => 0.4
			      }),
```
Notice that we have chosen ```fann_train_incremental```as the training algorithm. This means that during the training we will update the error values after each training iteration . Other training algorithms might do this after running through all training data per epoch. The incremental way works for simpler problems but a more advanced algorithm might have to be used for more difficult problems. 
We have also set the learning momentum to 0.4. This parameter could be used to speed up the training but might also impede the training if a too large value is used.

## Training
It is quite simple to train your ANN if you have the data prepared.
```erlang
ok = fannerl:train_on_data(Network, Train, 3000, 10, DesiredError),
```
Here we train our ANN on the previously loaded dataset for 3000 epochs. We want reports printed each 10th epoch. The training will stop when the desired error is below 0.001 in this case. This will run for a maximum of 3000 epochs, most likely it will return much earlier as the desired error becomes low enough. We can follow how the error behaves through the reports.

## Testing
To check if our training has been effective we need to check our ANN towards a set of testing data. The test data should preferably be independent from the training data. If you have a dataset it is always good practice to split this up into two parts, a training set and a test set. The training data set could be a bit larger than the test set, the strategy can vary depending on the problem.
```erlang
Test = fannerl:read_train_from_file(filename:join(DatasetDir, "robot.test")),
ok = fannerl:reset_mse(Network),
{ok, Mse} = fannerl:test_data(Network, Test),
```
Start by reading the test data from robot.test in the dataset did of the fannerl repo. The we need to reset the mean square error before we run the tests. Notice that the output from the test function will be the updated mean square error. This could be good to print.
```erlang
io:format("MSE error on test data ~p~n", [Mse]),
``` 
Now if we are happy with the efficiency of our network it could be good to save the ANN so we can reuse it later
```erlang
ok = fannerl:save(Network, "robot_float.net"),
```
## Cleaning up
We are almost finished with our example, but first we need to clean up our datasets and the ANN.
```erlang
fannerl:destroy_train(Train),
fannerl:destroy_train(Test),
fannerl:destroy(Network),
```
Last but not least, stop the fannerl port.
```erlang
fannerl:stop().
```