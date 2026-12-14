from tinytorch.nn.modules import Module


class Sequential(Module):
    """
    A sequential container of neural network modules.
    Modules are executed in the order they are provided.
    """

    def __init__(self, *modules):
        super().__init__()

        self.layers = []

        for module in modules:
            self.append(module)

    def append(self, module):
        """Append a module to the sequence."""
        if not isinstance(module, Module):
            raise TypeError("Sequential only accepts instances of Module.")

        self.layers.append(module)

    def forward(self, x):
        """Pass input through each module in sequence."""
        for module in self.layers:
            x = module(x)

        return x

    def __len__(self):
        return len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    def __getitem__(self, index):
        return self.layers[index]

    def __repr__(self):
        modules = ",\n  ".join(repr(module) for module in self.layers)

        return f"Sequential(\n  {modules}\n)"


__all__ = ["Sequential"]
