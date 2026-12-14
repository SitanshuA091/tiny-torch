# TinyTorch

A lightweight, from-scratch deep learning library built with Python.

TinyTorch is an educational implementation of core deep learning abstractions, including tensors, automatic differentiation, mathematical operations, neural network layers, optimizers, and data utilities.

The project focuses on understanding how deep learning frameworks work internally by implementing their fundamental components without relying on external tensor or deep learning libraries.

## Architecture Overview

```mermaid
flowchart TD
    A["Data Pipeline"] --> B["Tensor & Operations"]
    B --> C["Automatic Differentiation"]
    C --> D["Neural Network (nn)"]
    D --> E["Loss Functions"]
    E --> F["Optimizers"]

    subgraph Data["Data"]
        A1["Dataset"]
        A2["TensorDataset"]
        A3["Subset / ConcatDataset"]
        A4["DataLoader"]
        A1 --> A2
        A1 --> A3
        A2 --> A4
        A3 --> A4
    end

    subgraph Core["Core Engine"]
        B1["Tensor"]
        B2["Mathematical Operations"]
        C1["Computational Graph"]
        C2["Backward Propagation"]
        B1 --> B2
        B2 --> C1
        C1 --> C2
    end

    subgraph NN["Neural Network"]
        D1["Module"]
        D2["Layers"]
        D3["Activations"]
        D4["Containers"]
        D1 --> D2
        D1 --> D3
        D1 --> D4
    end
```

## Core Components

### 1. Tensor Engine

The foundation of TinyTorch.

- Custom `Tensor` implementation using nested Python lists.
- Shape and data-type tracking.
- Gradient tracking through `requires_grad`.
- Tensor arithmetic and matrix multiplication.
- Broadcasting and reduction utilities.

### 2. Automatic Differentiation

A lightweight reverse-mode automatic differentiation engine.

- Computational graph construction.
- Topological ordering of graph nodes.
- Backward propagation through recorded operations.
- Gradient accumulation.
- Gradient validation and zeroing.

The implementation uses custom backward functions attached to operations rather than relying on an external autograd engine.

### 3. Mathematical Operations

Core tensor operations implemented independently.

- Addition and subtraction.
- Element-wise multiplication and division.
- Matrix multiplication.
- Scalar exponentiation.
- Broadcasting and gradient reduction.

### 4. Neural Network (`nn`)

Provides the abstractions required to construct neural networks.

**Module system**
- Base `Module` abstraction.
- Recursive parameter discovery.
- Parameter gradient zeroing.
- Training and evaluation modes.

**Layers**
- `Linear`
- `Flatten`
- `Dropout`

**Activations**
- ReLU
- Sigmoid
- Tanh
- Softmax
- Identity

**Loss functions**
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE / L1)
- Binary Cross Entropy (BCE)
- Cross Entropy

**Containers**
- `Sequential` for composing modules into ordered neural network architectures.

### 5. Optimization (`optim`)

Implements parameter update algorithms using the custom Tensor and gradient system.

- Common optimizer base class.
- Parameter validation and parameter groups.
- Per-parameter optimizer state.
- SGD with momentum and weight decay.
- Adam with moment estimation, bias correction, and configurable weight decay behavior.

### 6. Data Utilities (`data`)

Provides dataset abstractions and mini-batch loading capabilities.

- `Dataset`: Base interface for custom datasets.
- `TensorDataset`: Wraps multiple tensors as aligned samples.
- `Subset`: Provides indexed subsets of an existing dataset.
- `ConcatDataset`: Combines multiple datasets.
- `random_split`: Randomly partitions datasets into non-overlapping subsets.
- `DataLoader`: Supports mini-batch generation, shuffling, and incomplete-batch handling.

## Project Structure

```text
tiny-torch/
│
├── src/
│   └── tinytorch/
│       │
│       ├── __init__.py
│       ├── tensor.py
│       ├── operations.py
│       ├── autograd.py
│       │
│       ├── nn/
│       │   ├── __init__.py
│       │   ├── modules.py
│       │   ├── layers.py
│       │   ├── activations.py
│       │   ├── losses.py
│       │   └── containers.py
│       │
│       ├── optim/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── sgd.py
│       │   └── adam.py
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   └── dataloader.py
│       │
│       └── utils/
│           ├── __init__.py
│           └── initialization.py
│
├── tests/
│   ├── test_tensor.py
│   ├── test_operations.py
│   ├── test_autograd.py
│   ├── ...
│
├── pyproject.toml
├── README.md
└── ...
```

## Implementation Details

| Component | Implementation |
|---|---|
| Tensor storage | Nested Python lists |
| Automatic differentiation | Custom reverse-mode autograd |
| Computational graph | Dynamic graph with backward functions |
| Numerical operations | Python standard library |
| Parameter initialization | Random-based Xavier and Kaiming initialization |
| Neural network layers | Custom implementations |
| Optimizers | Custom SGD and Adam |
| Data handling | Custom Dataset and DataLoader abstractions |
| Testing | Pytest |
| Code quality | Ruff and pre-commit |

### Design Principles

- **From scratch:** Core tensor, autograd, neural network, and optimization functionality is implemented internally.
- **Modular architecture:** Each subsystem has a distinct responsibility and can be developed and tested independently.
- **Minimal dependencies:** Avoid unnecessary external dependencies in core implementations.
- **Test-driven development:** Individual components have dedicated unit tests.
- **Readable implementations:** Prefer understandable algorithms and explicit logic over framework-level complexity.

## Current Scope

TinyTorch is an ongoing learning and engineering project. Its current implementation covers the foundational building blocks of a deep learning framework.

The next development stages will focus on training utilities, evaluation metrics, and completing an end-to-end neural network training pipeline.

The objective is not to reproduce the entire PyTorch ecosystem, but to build a compact framework that makes its underlying abstractions and mechanics easier to understand.