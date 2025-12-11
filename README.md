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
