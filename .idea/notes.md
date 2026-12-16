## PYTORCH INTERNALS
Base Level Flow
```
Hardware -> Backend -> Autograd -> Layers -> Models
```
### What to Build
Tensors are wrappers around NumPy that adds Machine Learning Consciousness.
included 
- Tensors:-shape & Device management
- broadcasting logic 
- Matrix Multiplication
- Neural network layers
- An autograd engine that builds computation graphs and computes gradients
- Optimizers that update parameters using those gradients
- Data loaders that handle batching, shuffling, and preprocessing
- A complete training loop that ties everything together
- Tokenizers, embeddings, attention, and transformer architectures
- Profiling, quantization, and optimization techniques
```
tiny-torch/
│
├── pyproject.toml
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── tensor.py
│   ├── autograd.py
│   ├── operations.py
│   │
│   ├── nn/
│   │   ├── modules.py
│   │   ├── layers.py
│   │   └── activations.py
│   │
│   ├── optim/
│   │   └── sgd.py
│   │
│   └── utils/
│       └── initialization.py
│
└── tests/
    ├── test_tensor.py
    ├── test_autograd.py
    └── test_layers.py
```
Optimizer Implementation Notes
current SGD and Adam classes implement the same optimizer interface, but neither inherits from a shared Optimizer base class. That's perfectly fine at this stage. Once you implement more optimizers, extracting shared parameter-group handling and gradient-zeroing logic into a common base class would reduce duplication.

### nn.container
Its supposed to hold other containers similar to how inside Sequential(linear,..) holds other layers
Responsibilities:
- Store child modules in order.
- Pass output of one module to the next.
- Aggregate parameters recursively.
- Propagate train() and eval() to children.

## nn.metrics
For binary classification, one-dimensional predictions are interpreted as probabilities or binary labels, with a default threshold of 0.5.
A note on micro averaging: For single-label multiclass classification, micro precision, recall and F1 are equivalent to accuracy. Macro averaging calculates each class's metric independently and then averages the results.