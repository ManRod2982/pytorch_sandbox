# Basic Pytorch Neural Network

Sandbox for pytorch Neural Networks based from the official [pytorch documentation](https://docs.pytorch.org/tutorials/beginner/basics/intro.html).

Used to compare performance with [SimpleNN](https://github.com/ManRod2982/SimpleNN)

## Build

To run simply do:
```
python3 -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt
./mnist_pytorch.py
```

## Notes

Very similar performance obtained when compared to [SimpleNN](https://github.com/ManRod2982/SimpleNN) using the following architectures and MSELoss:
784x30x10 -> 96.2% accuracy
```
NeuralNetwork(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (linear_sigmoid): Sequential(
    (0): Linear(in_features=784, out_features=30, bias=True)
    (1): Sigmoid()
    (2): Linear(in_features=30, out_features=10, bias=True)
    (3): Sigmoid()
  )
)
```

784x100x10 -> 97.7
```
NeuralNetwork(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (linear_sigmoid): Sequential(
    (0): Linear(in_features=784, out_features=100, bias=True)
    (1): Sigmoid()
    (2): Linear(in_features=100, out_features=10, bias=True)
    (3): Sigmoid()
  )
)
```

SoftMAX linear classifier
784x10 with CrossEntropy loss -> 88.3%
```
NeuralNetwork(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (linear_sigmoid): Sequential(
    (0): Linear(in_features=784, out_features=100, bias=True)
  )
)
```

Convolutional Neural network

99.1%
```
NeuralNetwork(
  (cnn): Sequential(
    (0): Conv2d(1, 16, kernel_size=(4, 4), stride=(1, 1), padding=(1, 1))
    (1): ReLU()
    (2): Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1))
    (3): ReLU()
    (4): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (5): Flatten(start_dim=1, end_dim=-1)
    (6): Linear(in_features=4608, out_features=100, bias=True)
    (7): ReLU()
    (8): Linear(in_features=100, out_features=10, bias=True)
  )
)

```

Convolutional Neural Network with dropout

CNN 5x5-> CNN 3x3 -> Max pooling 2x2 -> Linear 5408x100 -> Linear 100x10

99.4%
```
NeuralNetwork(
  (cnn): Sequential(
    (0): Conv2d(1, 16, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2))
    (1): ReLU()
    (2): Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1))
    (3): ReLU()
    (4): Dropout(p=0.2, inplace=False)
    (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (6): Flatten(start_dim=1, end_dim=-1)
    (7): Linear(in_features=5408, out_features=100, bias=True)
    (8): ReLU()
    (9): Dropout(p=0.2, inplace=False)
    (10): Linear(in_features=100, out_features=10, bias=True)
  )
)

```
