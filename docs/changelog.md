# Changelog

* v1.10.3:

    - jinns now implements the Discrete PINNs approach for solving time-dependent PDEs. See [!111](https://gitlab.com/mia_jinns/jinns/-/merge_requests/111) and the new tutorial notebook
    - jinns now implements a matrix-free version of the Natural Gradient Descent and an adaptive tuning
    for the damping / ridge regularization of the Gram matrix. See [!112](https://gitlab.com/mia_jinns/jinns/-/merge_requests/112). Those two features are critical for addressing more complex problems!

* v1.10.2:

    - jinns now implements the Neural Galerkin approach for solving time-dependent PDEs. See [!110](https://gitlab.com/mia_jinns/jinns/-/merge_requests/110) and the new tutorial notebook
    - This version contains diverse minor fixes from [!107](https://gitlab.com/mia_jinns/jinns/-/merge_requests/107), [!108](https://gitlab.com/mia_jinns/jinns/-/merge_requests/108) and [!109](https://gitlab.com/mia_jinns/jinns/-/merge_requests/109). Expect a minor breaking change in existing code using ssBFGS because in a change in the default linesearch that is used.

* v1.10.1:

    - Breaking change: fix bug where non stationary and stationary cases were badly handled in NormalizationSamples, now `NormalizationSamples.time_slices` *must* be passed for non stationary problems. This option now offers more modeling possibilities, see NormalizationSamples documentation for more details. Previous behaviour can be recovered simply by setting `time_slices=100` in non stationary problems. See [!105](https://gitlab.com/mia_jinns/jinns/-/merge_requests/105).
    - RAR can now update the parameter batch and the DataGeneratorParameters while metamodeling with RAR. But this becomes the default behaviour but this can be deactivated with `RARParameters.update_params=False` [!104](https://gitlab.com/mia_jinns/jinns/-/merge_requests/104).

* v1.10.0:

    - Introduce a brand new implementation of Residual Adaptative Resampling [!103](https://gitlab.com/mia_jinns/jinns/-/merge_requests/103). Normalization samples are also refactored. Expect breaking changes for old code using those features. See RAR documentation and the Ornstein Uhlenbeck 2D example.

* v1.9.4:

    - Fix Neumann boundary condition not working in 1D [!102](https://gitlab.com/mia_jinns/jinns/-/merge_requests/102)
    - Add the support for metamodeling with vanilla PINN architectures (passing batchs of parameters in entry of the PINN) [!101](https://gitlab.com/mia_jinns/jinns/-/merge_requests/101)
    - Fix reload weights and biases bug [!100](https://gitlab.com/mia_jinns/jinns/-/merge_requests/100)

* v1.9.3:

    - Fix bug when passing an array of importance weights for each MC sample when computing normalization loss for PINNs.
    - Set a better default value for `print_loss_every` argument of `jinns.solve()`.
    - `pylint` is now installed with the `[dev]` extra since it is one of the pre-commit hooks.

    Changes are from [!99](https://gitlab.com/mia_jinns/jinns/-/merge_requests/99)

* v1.9.2:

    - Allow for more complex `optax` optimizers. Add a first implementation ssBroyden and ssBFGS based on Scimba implementation [project repo](https://gitlab.com/scimba/scimba). The algorithms are described in [this article](https://arxiv.org/pdf/2405.04230). Have a look at the tutorial notebooks for usage.

    Changes are from [!98](https://gitlab.com/mia_jinns/jinns/-/merge_requests/98)

* v1.9.1:

    - Fix typo which caused that the argument `sgd_learning_rate` was not used

* v1.9.0: this MR introduces natural Gradient Descent in jinns :rocket:

    -  new module `jinns.optimizers` with custom optax gradient transformation. For now we implement `vanilla_ngd` which implement natural gradient descent for PINN which dramatically improves training in all tested settings. We recommend using it when the network size is moderate (a few 1000 parameters) as it requires solving a linear system at each gradient step.

    Simply replace your optax optimizer by 
    ```
    tx = vanilla_ngd() 
    ```
    
    
    Changes are from [!96](https://gitlab.com/mia_jinns/jinns/-/merge_requests/96)

* v1.8.1:

    - `stored_weight_terms` and `stored_loss_terms` are now returned as a multidimensional array when working with several observation Data Generators or several Dynamic Losses. This can be a small breaking change in some user code. We also improve internally the way multiple Dynamic Losses or multiple observation Data Generators are handled. Changes are from [!95](https://gitlab.com/mia_jinns/jinns/-/merge_requests/95)

* v1.8.0:

    - **Breaking change**: the way to specify boundary conditions in `jinns` has changed. Old workflows are broken but numerical results should not change after a code update. We introduce a much more flexible and intuitive class `BoundaryCondition` which mimick the `DynamicLoss` classes. This resolves [#19](https://gitlab.com/mia_jinns/jinns/-/issues/19). Check out the [tutorial](https://mia_jinns.gitlab.io/jinns/Notebooks/Tutorials/implementing_your_own_PDE_problem/) and the documentation.

* v1.7.1:

    - Breaking change: change naming convention of `PINN.eq_type` attribute. It now takes value in `[ODE", "PDEStatio", "PDENonStatio"]` to be consistent with `jinns` class names. See Issue [#27](https://gitlab.com/mia_jinns/jinns/-/issues/27).
    - The possibility to specify tuples of 1D dynamic losses for a loss instead of a vectorial dynamic loss. The original motivation is that **we can now easily add an adaptative loss weight for each dynamic loss channel** while using the existing loss weight update approach of `jinns`. The possibility to **feed several datasets to a `DataGeneratorObservations`. This enables, for example, having datasets (unaligned) for each of the dynamic loss channel**. For more details see [!92](https://gitlab.com/mia_jinns/jinns/-/merge_requests/92) 
    - Breaking change: change naming convention of `PINN.eq_type` attribute. It now takes value in `[ODE", "PDEStatio", "PDENonStatio"]` to be consistent with `jinns` class names. See Issue [#27](https://gitlab.com/mia_jinns/jinns/-/issues/27).

* v1.7.0

    - This version brings up `jinns.solve_alternate()` for an efficient and fully customizable alternate optimization between the PINN parameters (internally `Params.nn_params`) and the equation parameters (internally `Params.eq_params`) (see [!89](https://gitlab.com/mia_jinns/jinns/-/merge_requests/89)). This can be a good approach for inverse problems with PINNs, check out the [tutorial notebook](https://mia_jinns.gitlab.io/jinns/Notebooks/Tutorials/GLV_JointEstimation_Alternate/). **Breaking change:** `jinns.solve` now returns the consumed `DataGeneratorObservations` and `DataGeneratorParameter` if such objects have been passed as arguments [#17](https://gitlab.com/mia_jinns/jinns/-/issues/17).

* v1.6.1

    - Fix instanciation error because the `EqParams` object should not be used in `DataGeneratorObservations` [!88](https://gitlab.com/mia_jinns/jinns/-/merge_requests/88)

* v1.6.0

    - `Params.eq_params` from `dict` to `eqx.Module` **internally** [!85](https://gitlab.com/mia_jinns/jinns/-/merge_requests/85). A list of (limited) breaking changes for the user is given at the MR link. Related issue [#22](https://gitlab.com/mia_jinns/jinns/-/issues/22)
    - Improve type hints for dataclasses by writing `__init__` methods when needed [!87](https://gitlab.com/mia_jinns/jinns/-/merge_requests/87)
    - Fix wrong imports in load/save demo notebooks. [See this issue on Github](https://github.com/mia-jinns/jinns/issues/1)


* v1.5.1

    - More (initial) conditions for LossODE. Add the possibility to handle for example a condition at t0 and tmax [!77](https://gitlab.com/mia_jinns/jinns/-/merge_requests/77)
    - Fix [inconsistent timings](https://gitlab.com/mia_jinns/jinns/-/issues?show=eyJpaWQiOiIxOCIsImZ1bGxfcGF0aCI6Im1pYV9qaW5ucy9qaW5ucyIsImlkIjoxNzAwMjcyNzh9) in `jinns.solve()`: the total elapsed time could previously be far off the sum of compilation + training time. This was due to a waste call to (non-JIT) `loss.evaluate` in the initialization. We now don't waste compute time to init the training loop and print the additional "initialization time" in order to have consistent timing with respect to user's elapsed time.
    - Fix silence `equinox` warning about `field(init=False)` [!83](https://gitlab.com/mia_jinns/jinns/-/merge_requests/83).
    - Add Quasi-random samplers [!84](https://gitlab.com/mia_jinns/jinns/-/merge_requests/84).

* v1.5.0

    - Adaptative loss weights following a user defined update scheme, see the updated intro tutorial. Breaking changes since `jinns.solve()` returns signature has changed. Moreover, we do not support vectorial loss weights any more. Users are expected to ponderate the loss of their vectorial dynamic loss directly inside the dynamic loss definition (and obviously, this new loss weight update feature will not apply).
    More details at [!73](https://gitlab.com/mia_jinns/jinns/-/merge_requests/73)
    - Minor patches [!75](https://gitlab.com/mia_jinns/jinns/-/merge_requests/75)

* v1.4.0

    - Introduce pyright and some minor code improvement and refactoring in the backend (mainly for type hints and code readability) [!72](https://gitlab.com/mia_jinns/jinns/-/merge_requests/72). Small breaking changes could be expected for more advanced `jinns` codes. New pre-commit hooks: `ruff format` and `ruff check`. You can install `ruff` simply by `pip install ruff`. Also, we highly recommend you to check the code type hints with `pyright` even though we currently have no rule concerning type checking in the pipeline.
    - Delete `SystemLossODE` and `SystemLossPDE` and associated classes [!71](https://gitlab.com/mia_jinns/jinns/-/merge_requests/71)
    - Refactor initial conditions [!69](https://gitlab.com/mia_jinns/jinns/-/merge_requests/69)
    - Minor code corrections

* v1.3.0

    - Improve PINN creation and implementation of new models, **this will break old code**. [!68](https://gitlab.com/mia_jinns/jinns/-/merge_requests/68)
    - Enhance importance sampling for MC integration [!66](https://gitlab.com/mia_jinns/jinns/-/merge_requests/66)
    - Update tests for JAX 0.5.0. which introduces a breaking change in the PRNG algorithm [!67](https://gitlab.com/mia_jinns/jinns/-/merge_requests/67). **This will break all your jinns code relying on a specific seed key**.
    - Correct `normalization_loss_apply` in a specific use-case [!65](https://gitlab.com/mia_jinns/jinns/-/merge_requests/65)
    - Authorize AOT [!63](https://gitlab.com/mia_jinns/jinns/-/merge_requests/63)

* v1.2.0

    - :rocket: **jinns** is now much faster, with computational times reduced by at least a factor 2 in the non-stationary settings. This is due to important changes in the mini-batches handling, internal changes for non-stationary PINNs and changes in DataGenerators:
        1. The philosophy in to consider `t` and `x` as always concatenated, when possible, under the most common name `t_x`.
        2. Mini-batches are now optional and not mandatory.
        3. **Old code is almost guaranteed to break**: please refer to the documentation of the new DataGenerators, updating should be straightforward.
    - Another minor breaking change is that functions of the type `create_PINN` now returns the PINN and their initial set of parameters.

* v1.1.0

    - New `DerivativeKeys*` classes for more granularity. We can now differentiation through one particular equation parameter. This introduces breaking changes:
        1. DerivativeKeys* are now initialized by default with Params or ParamsDict structure of bool to describe the derivative masks. The previous behaviour based on strings "nn_params", "eq_params", "both" is still available but the instanciation is done through the constructor  DerivativeKeys*.from_str(). This constructor also requires the main Params or ParamsDict object of the problem.
        2. DerivativeKeys* now must be passed the main Params or ParamsDict object of the problem at initialization if some keys are not specified in their PyTree form (almost always the case).
        3. The Loss*  instanciated now must be passed the main Params or ParamsDict object of the problem if the DerivativeKeys* attribute is not specified (almost always the case). This is due to the previous point.
    - New tutorial notebook using this feature for a introduction to inverse problems with jinns. See the documentation, tutorial section.

* v1.0.0

    - switch to mkdocs for doc generation and markdown docstring

    - all customs PyTrees are now Equinox Modules

    -

* v0.9.0:

    - Merge `[!43] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/43>`_ and `[!46] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/46>`_
        1. **New feature :** DataGenerators beyond cartesian products. Users can now implement their own collocation point sampling method without separating time (``t``) from space (``x``). This is useful if you want to sample uniformly over space and time, or even have any time dependent space domain / boundary.
        2. **Breaking change** to ``jinns.solve()`` which now always returns a tuple of length 9 regardless of validation being None or not.
        3. A ``verbose`` argument was introduced to remove all std output, and the best parameters with respect to the validation criterion are now being returned (they are None if ``validation`` is None).
        4. Bug correction in SystemLossODE (thanks @yjouanaud)



* v0.8.10:

    - Merge `[!44] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/44>`_

* v0.8.9:

    - Merge `[!41] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/41>`_
    which rewrite RAR sampling for the non-stationnary PDE case using cartesian
    product of time x space: `nt` and `n` can now be different for RAR, time
    and space are handled separately, all notebooks examples are updated.

* v0.8.8:

    - Add experimental PINN architectures and notebook to solve the Matérn SPDE!

* v0.8.7:

    - Merge `[!38] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/38>`_
    Introduces `validation` argument in `solve()` for user-defined validation
    strategy with possible early stopping. The validation strategy are expected
    to be `eqx.Module`, and we implement the vanilla validation loss in `jinns.
    validation.ValidationLoss`. Users are free to develop their own validation
    modules inheriting from `jinns.validation.AbstractValidationModule`.
    See the tutorial notebook.

* v0.8.6:

    - Merge `[!37] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/37>`_

* v0.8.5:

    - Merge `[!36] <https://gitlab.com/mia_jinns/jinns/-/merge_requests/36>`_

* v0.8.4:

    - Fix a bug: wrong argument in the wrapper function for heterogeneous parameter evaluation of a PDEStatio

* v0.8.3:

    - Add the possibility to load user-provided tables of parameters in DataGeneratorParameter and not only to randomly sample them.

* v0.8.2:

    - Fix a bug: it was not possible to jit a reloaded HyperPINN model.

* v0.8.1:

    - New feature: `save_pinn` and `load_pinn` in `jinns.utils` for pre-trained
    PINN models.

* v0.8.0:

    - Many performance optimizations and code improvements. All notebooks have been updated with much reduced computations times.

    - New way to handle observations with `DataGeneratorObservations` that behaves like traditional dataloaders in machine learning. Checkout the documentation and the various notebooks that use observations. The previous ways to handle observations is not supported anymore.

* v0.7.2:

    - Add check to avoid tricky broadcasting bug in observation loss in ODEs

* v0.7.1:

    - Refactoring and optimizing with `jax.tree_util.*` functions instead of `for` loops. Important speed improvement, in particular for SystemLossODE/SystemLossPDE which we recommend using instead of heavy vectorial LossODE/LossPDE.

* v0.7.0:

    - We introduce HyperPINNs (*HyperPINN: Learning parameterized differential equations with physics-informed hypernetworks*, Avila Belbute-Peres et al., 2021) for a more efficient metamodeling, have a look at the notebook!

    - We start providing functions for solving PDEs with diffrax and the line method. Check out `jinns.experimental`.

    - Diverse code improvements, code corrections and updated notebooks.

* v0.6.1:

    - Generalization and improvements of heterogeneous equation parameters (in particular, an equation parameter can now be set as a PINN output). Introduce a decorator for simpler and cleaner dynamic losses with heterogeneous parameters).

    - Inverse problems from the literature are coded in notebooks 2D_Poisson_inverse and 2D_Heat_inverse.

    - Diverse code improvements, code corrections and updated notebooks.

* v0.6.0:

    - Code refactoring: now we only pass `params` to the PINN. If we want to add some elements of `params["eq_params"]` as inputs of the PINN we can do so through a `input_transform(t, x, params)` function. See the Burgers notebook for inverse problem.

    - Set gradients is now highly modular: for each term of the loss you can chose the parameter(s) w.r.t. which you want to compute the gradient

    - We provide two utility functions for optimization: delayed and alternate schedule for two sets of parameters

    - Diverse code improvements, code corrections and updated notebooks.

* v0.5.2:

    - Fix problem in observation loss term. Add tests for observation loss term.

* v0.5.1:

    - Fix problem in observation loss term. Add tests for observation loss term.

    - Diverse code improvements and updated notebooks.

* v0.5.0:

    - SPINNs are now implemented in `jinns` in many common use cases and their results have been added to the existing notebooks! SPINNs have been proposed in *Separable Physics-Informed Neural Networks*, Cho et al., 2023.

    - New convention to handle vectorial solutions: now, when we are working with PDEs, neural networks encoding solution of one dimension must have a trailing (1,) in its shape. Same thing for the returned value of dynamic losses: one must have a trailing (1,)

    - Diverse code improvements

* v0.4.2:

    - Critical bug correction concerning the manipulation of the optimizer's `opt_state` which caused weird failures in the optimization process

* v0.4.1:

    - Generalize heterogeneity for the equation parameters. It can now be an arbitrary function provided by the user and thus depend on covariables. Update the corresponding notebook.

* v0.4.0:

    - Introduce Sobolev regularization as defined in *Convergence and error analysis of PINNs*, Doumèche et al., 2023 with a new notebook reproducing the example from the paper.
    - Minor corrections and code improvements (clarification of variables names and dictionnary entries)

* v0.3.4

    - Correct bug of 1D omega boundary batch being shuffled

* v0.3.3

    - Support other `jaxopt` optimizers than just the stochastic gradient descent from `jaxopt.OptaxSolver`. E.g. LBFGS can now be used. The argument `optax_solver` from `solve()` is now renamed `optimizer`, this can cause some scripts to break

    - Add printing of loss value along the optimization process

    - Updated notebook: inverse problem in Burgers equation

* v0.3.2

    - Improve `solve()` for storing loss values and parameters

    - Clean inverse problem notebooks. Add the updated notebook for joint estimation of viscosity and PINN in Burgers equation

    - Minor fixes

* v0.3.1

    - Check if any NaN parameter after a gradient step to be able to return the last valid parameters for debugging

    - Clean the main optimization loop. Correction: loss evaluation was performed with the parameters from the previous iteration and not the current one

* v0.3.0

    - Optimization now starts with a call to `jinns.solve()` which replaces the class `PinnSolver`. This change is not backward compatible, check out the updated notebooks and documentation!

    - Loss weights are now totally modular (to ponderate vectorial outputs, to comply with SystemLossXXX, etc.)

    - Reimplementation in jinns of *Systems Biology: Identifiability Analysis and Parameter Identification via Systems-Biology-Informed Neural Networks*, Mitchell Daneker  et al., Computational Modeling of Signaling Networks, 2023

* v0.2.1

    - Introduce non homogeneous equation parameters

    - Improve dynamic losses with generic operators

    - Minor fixes and improvements

* v0.2.0

    - Implement a vanilla version of Resisual Adaptative Resampling scheme as proposed in *DeepXDE: A deep learning library for solving differential equations*, Lu Lu et al., SIAM Review, 2021

    - Implement metamodel learning, i.e., a parameter of the PDE/ODE is input of the neural  network and the dynamic loss is minimized for all the values of that parameter. For example, this is studied in *Surrogate modeling for fluid flows based  on physics-constrained deep learning without simulation data*, Sun et al. 2020

    - Implement seq2seq learning for ODE, based on the article *Characterizing possible failure modes in physics-informed neural networks*, Krishnapriyan et al., NeurIPS 2021

    - New notebooks to illustrate these approaches

    - Minor bug fixes and code improvements
    - Doc improvements

* v0.1.0

    * Initial release
