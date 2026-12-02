# Welcome to jinns' documentation

**jinns** is a Python package for physics-informed neural networks (PINNs) in the [JAX](https://jax.readthedocs.io/en/latest/) ecosystem. It provides an intuitive and flexible interface for

 * forward problem: learning a PDE solution.
 * inverse problem: learning the parameters of a PDE. Checkout `jinns.solve_alternate()` for fine-grained and efficient inverse problems.
 * meta-modeling: learning a family of PDE indexed by its parameters.
 * **New in jinns v1.9.2:** Second order optimizers which greatly enhances the training of PINNs. We recommend testing them as default optimizers. Checkout the notebooks [Tutorial Forward Problem](Notebooks/Tutorials/implementing_your_own_PDE_problem), [Tutorial Inverse Problem](Notebooks/Tutorials/1D_non_stationary_Burgers_JointEstimation_Vanilla) or the [documentation page](api/optimizers/preconditionners.md) to get a feeling of the improvement on toy examples :rocket:.
 * **New in jinns v1.10.3:** Discrete PINNs and Neural-Galerkin approaches for solving spatio-temporal PDEs. Checkout the notebooks [Tutorial on Neural Galerkin](Notebooks/Tutorials/NeuralGalerkin_tuto) and [Tutorial on Discrete PINNs](Notebooks/Tutorials/DiscretePINNs_tuto) or the [documentation page](api/solve/solve_time_discrete.md). We also implemented a matrix-free version of the Natural Gradient Descent and an adaptive tuning for the damping / ridge regularization of the Gram matrix!

!!! success "Pro tip"
    We recommend always trying small network with NGD optimizer rather than big network with first order methods. We also recommend using Float64 for computation whenever possible.

# Installation

```
pip install jinns
```

Requires Python 3.11+ and JAX 0.8.1+

JAX ecosystem: jinns depends on [Equinox](https://docs.kidger.site/equinox/) and [Optax](https://optax.readthedocs.io/en/latest/).

# Examples

Navigate the tutorials and example sections of the left, with many introductory notebooks, as well as advanced examples.

# News and updates

See the [changelog page](./changelog.md) for the last updates, features and bug fixes.

# Citing us

Please consider citing our work if you found it useful to yours, using this [ArXiV preprint](https://arxiv.org/abs/2412.14132)
```
@article{gangloff_jouvin2024jinns,
  title={jinns: a JAX Library for Physics-Informed Neural Networks},
  author={Gangloff, Hugo and Jouvin, Nicolas},
  journal={arXiv preprint arXiv:2412.14132},
  year={2024}
}
```
