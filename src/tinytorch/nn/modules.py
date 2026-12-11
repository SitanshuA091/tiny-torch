from tinytorch.tensor import Tensor


class Module:
    """
    Base class for all neural network modules.

    Provides:
        - Forward-call interface
        - Parameter collection
        - Gradient zeroing
        - Training and evaluation modes
    """

    def __init__(self):
        self.training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement forward().")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        """Recursively collect trainable Tensor parameters."""
        params = []
        seen = set()

        def collect(value):
            if isinstance(value, Tensor):
                if value.requires_grad and id(value) not in seen:
                    params.append(value)
                    seen.add(id(value))

            elif isinstance(value, Module):
                for child in value.__dict__.values():
                    collect(child)

            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)

            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)

        for value in self.__dict__.values():
            collect(value)

        return params

    def zero_grad(self):
        """Clear gradients of all trainable parameters."""
        for param in self.parameters():
            param.zero_grad()

    def train(self, mode=True):
        """Set training mode recursively."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a boolean.")

        self.training = mode

        for value in self.__dict__.values():
            if isinstance(value, Module):
                value.train(mode)

            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        item.train(mode)

        return self

    def eval(self):
        """Switch to evaluation mode."""
        return self.train(False)
