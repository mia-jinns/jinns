import pytest

import jax
import jax.numpy as jnp
from jax import random
import equinox as eqx
import jinns
from jinns.nn import save_pinn, load_pinn
from jinns.parameters._params import _get_vmap_in_axes_params


@pytest.fixture
def save_reload(tmpdir):
    key = random.PRNGKey(2)

    eqx_list = (
        (eqx.nn.Linear, 3, 6),
        (jax.nn.swish,),
        (eqx.nn.Linear, 6, 1),
    )

    eqx_list_hyper = (
        (eqx.nn.Linear, 2, 3),  # input is of size 2 for scalar D and scalar r
        (jax.nn.tanh,),
        (
            eqx.nn.Linear,
            3,
            1000,
        ),  # 1000 is a random guess, it will automatically be filled with the correct value
    )

    key, subkey = random.split(key)

    hyperparams = ["D", "r"]
    hypernet_input_size = 2

    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
        "hyperparams": hyperparams,
        "hypernet_input_size": hypernet_input_size,
        "eqx_list_hyper": eqx_list_hyper,
    }

    u, params = jinns.nn.HyperPINN.create(**kwargs_creation)

    params = jinns.parameters.Params(
        nn_params=params,
        eq_params={"D": jnp.empty((10, 1)), "r": jnp.empty((10, 1))},
    )
    # Save
    filename = str(tmpdir.join("test"))
    save_pinn(filename, u, params, kwargs_creation)

    # Reload
    u_reloaded, params_reloaded = load_pinn(filename, type_="hyperpinn")
    return key, params, u, params_reloaded, u_reloaded


def test_equality_save_reload(save_reload):
    """
    Test if we have correctly reloaded the same model
    """
    key, params, u, params_reloaded, u_reloaded = save_reload
    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 3))
    vmap_axes_params = _get_vmap_in_axes_params(
        type(params.eq_params)(D=None, r=None), params
    )
    v_u = jax.vmap(
        u,
        (0,) + vmap_axes_params,
    )
    vmap_axes_params = _get_vmap_in_axes_params(
        type(params.eq_params)(D=None, r=None), params_reloaded
    )
    v_u_reloaded = jax.vmap(
        u_reloaded,
        (0,) + vmap_axes_params,
    )

    assert jnp.allclose(
        v_u(test_points, params),
        v_u_reloaded(test_points, params_reloaded),
    )


def test_jitting_reloaded_hyperpinn(save_reload):
    """
    This test ensures that the reloaded hyperpinn is jit-able.
    Some conversion of onp.array nodes can arise when reloading.
    See this MR : https://gitlab.com/mia_jinns/jinns/-/merge_requests/32
    jinns v0.8.2 uses eqx.field(static=True) to solve the problem.
    This tests is here for testimony.
    """

    key, _, _, params_reloaded, u_reloaded = save_reload

    v_u_reloaded = jax.vmap(
        u_reloaded,
        (0, jinns.parameters.Params(nn_params=None, eq_params={"D": 0, "r": 0})),
    )
    v_u_reloaded_jitted = jax.jit(v_u_reloaded)

    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 3))
    v_u_reloaded_jitted(test_points, params_reloaded)


@pytest.fixture
def save_reload_discrete_time(tmpdir):
    key = random.PRNGKey(2)

    eqx_list = (
        (eqx.nn.Linear, 3, 6),
        (jax.nn.swish,),
        (eqx.nn.Linear, 6, 1),
    )

    eqx_list_hyper = (
        (eqx.nn.Linear, 2, 3),  # input is of size 2 for scalar D and scalar r
        (jax.nn.tanh,),
        (
            eqx.nn.Linear,
            3,
            1000,
        ),  # 1000 is a random guess, it will automatically be filled with the correct value
    )

    hyperparams = ["D", "r"]
    hypernet_input_size = 2
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
        "hyperparams": hyperparams,
        "hypernet_input_size": hypernet_input_size,
        "eqx_list_hyper": eqx_list_hyper,
    }
    u, params1 = jinns.nn.HyperPINN.create(**kwargs_creation)
    params1 = jinns.parameters.Params(
        nn_params=params1,
        eq_params={"D": jnp.empty((10, 1)), "r": jnp.empty((10, 1))},
    )
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
        "hyperparams": hyperparams,
        "hypernet_input_size": hypernet_input_size,
        "eqx_list_hyper": eqx_list_hyper,
    }
    u, params2 = jinns.nn.HyperPINN.create(**kwargs_creation)
    params2 = jinns.parameters.Params(
        nn_params=params2,
        eq_params={"D": jnp.empty((10, 1)), "r": jnp.empty((10, 1))},
    )
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
        "hyperparams": hyperparams,
        "hypernet_input_size": hypernet_input_size,
        "eqx_list_hyper": eqx_list_hyper,
    }
    u, params3 = jinns.nn.HyperPINN.create(**kwargs_creation)
    params3 = jinns.parameters.Params(
        nn_params=params3,
        eq_params={"D": jnp.empty((10, 1)), "r": jnp.empty((10, 1))},
    )

    times_saved = jnp.array([0.0, 3.546, 7.00001])
    params = (params1, params2, params3)
    # Save
    filename = str(tmpdir.join("test"))
    save_pinn(filename, u, params, kwargs_creation, times_saved)

    # Reload
    u_reloaded, times_params_reloaded = load_pinn(filename, type_="hyperpinn")
    return key, params, u, times_saved, times_params_reloaded, u_reloaded


def test_equality_save_reload_discrete_time(save_reload_discrete_time):
    """
    Test if we have correctly reloaded the same model
    """
    key, params, u, times_saved, times_params_reloaded, u_reloaded = (
        save_reload_discrete_time
    )
    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 3))
    vmap_axes_params = _get_vmap_in_axes_params(
        type(params[0].eq_params)(D=None, r=None), params[0]
    )
    v_u = jax.vmap(
        u,
        (0,) + vmap_axes_params,
    )
    vmap_axes_params = _get_vmap_in_axes_params(
        type(times_params_reloaded[0][1].eq_params)(D=None, r=None),
        times_params_reloaded[0][1],
    )
    v_u_reloaded = jax.vmap(
        u_reloaded,
        (0,) + vmap_axes_params,
    )

    for t, p, reloaded_t_p in zip(times_saved, params, times_params_reloaded):
        reloaded_t, reloaded_p = reloaded_t_p
        assert jnp.allclose(t, reloaded_t)
        assert jnp.allclose(
            v_u(test_points, p),
            v_u_reloaded(test_points, reloaded_p),
        )
