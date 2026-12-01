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