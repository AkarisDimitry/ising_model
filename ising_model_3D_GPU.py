"""Three-dimensional PyTorch entry point."""

from ising_model.cli import main

if __name__ == "__main__":
    main(default_backend="torch", default_dimensions=3)
