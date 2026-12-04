import pytest

import jax
import jax.numpy as jnp
from jax import random
import equinox as eqx
import jinns
from jinns.nn import save_pinn, load_pinn


@pytest.fixture
def save_reload_with_params(tmpdir):
    key = random.PRNGKey(2)
    eqx_list = (
        (eqx.nn.Linear, 2, 8),
        (jax.nn.tanh,),
        (eqx.nn.Linear, 8, 1),
    )
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
    }
    u, params = jinns.nn.PINN_MLP.create(**kwargs_creation)

    params = jinns.parameters.Params(nn_params=params, eq_params={})
    # Save
    filename = str(tmpdir.join("test"))
    save_pinn(filename, u, params, kwargs_creation)

    # Reload
    u_reloaded, params_reloaded = load_pinn(filename, type_="pinn_mlp")
    return key, params, u, params_reloaded, u_reloaded


def test_equality_save_reload_with_params(save_reload_with_params):
    """
    Test if we have correctly reloaded the same model
    """
    key, params, u, params_reloaded, u_reloaded = save_reload_with_params
    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 2))
    v_u = jax.vmap(u, (0, None))
    v_u_reloaded = jax.vmap(u_reloaded, (0, None))

    assert jnp.allclose(
        v_u(test_points, params),
        v_u_reloaded(test_points, params_reloaded),
    )


def test_jitting_reloaded_pinn_with_params(save_reload_with_params):
    """
    This test ensures that the reloaded pinn is jit-able.
    Some conversion of onp.array nodes can arise when reloading.
    See this MR : https://gitlab.com/mia_jinns/jinns/-/merge_requests/32
    jinns v0.8.2 uses eqx.field(static=True) to solve the problem.
    This tests is here for testimony.
    """

    key, _, _, params_reloaded, u_reloaded = save_reload_with_params

    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 2))
    v_u_reloaded = jax.vmap(u_reloaded, (0, None))
    v_u_reloaded_jitted = jax.jit(v_u_reloaded)

    v_u_reloaded_jitted(test_points, params_reloaded)


@pytest.fixture
def save_reload_with_params_and_hyperparams(tmpdir):
    key = random.PRNGKey(2)
    eqx_list = (
        (eqx.nn.Linear, 6, 8),  # input is 2 + 2 + 2
        (jax.nn.tanh,),
        (eqx.nn.Linear, 8, 1),
    )
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
        "hyperparams": ["a", "b"],
    }
    u, params = jinns.nn.PINN_MLP.create(**kwargs_creation)
    key, subkey = jax.random.split(key, 2)
    test_params = jax.random.normal(subkey, shape=(10, 2))
    params = jinns.parameters.Params(
        nn_params=params, eq_params={"a": test_params, "b": test_params}
    )
    # Save
    filename = str(tmpdir.join("test"))
    save_pinn(filename, u, params, kwargs_creation)

    # Reload
    u_reloaded, params_reloaded = load_pinn(filename, type_="pinn_mlp")
    return key, params, u, params_reloaded, u_reloaded


def test_equality_save_reload_with_params_and_hyperparams(
    save_reload_with_params_and_hyperparams,
):
    """
    Test if we have correctly reloaded the same model
    """

    key, params, u, params_reloaded, u_reloaded = (
        save_reload_with_params_and_hyperparams
    )
    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 2))

    v_u = jax.vmap(
        u, (0, jinns.parameters.Params(nn_params=None, eq_params={"a": 0, "b": 0}))
    )
    v_u_reloaded = jax.vmap(
        u_reloaded,
        (0, jinns.parameters.Params(nn_params=None, eq_params={"a": 0, "b": 0})),
    )

    assert jnp.allclose(
        v_u(test_points, params),
        v_u_reloaded(test_points, params_reloaded),
    )


@pytest.fixture
def save_reload_with_params_discrete_time(tmpdir):
    key = random.PRNGKey(2)
    eqx_list = (
        (eqx.nn.Linear, 2, 8),
        (jax.nn.tanh,),
        (eqx.nn.Linear, 8, 1),
    )
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
    }
    u, params1 = jinns.nn.PINN_MLP.create(**kwargs_creation)
    params1 = jinns.parameters.Params(nn_params=params1, eq_params={})
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
    }
    u, params2 = jinns.nn.PINN_MLP.create(**kwargs_creation)
    params2 = jinns.parameters.Params(nn_params=params2, eq_params={})
    key, subkey = random.split(key)
    kwargs_creation = {
        "key": subkey,
        "eqx_list": eqx_list,
        "eq_type": "PDENonStatio",
    }
    u, params3 = jinns.nn.PINN_MLP.create(**kwargs_creation)
    params3 = jinns.parameters.Params(nn_params=params3, eq_params={})

    times_saved = jnp.array([0.0, 3.546, 7.00001])
    params = (params1, params2, params3)
    # Save
    filename = str(tmpdir.join("test"))
    save_pinn(filename, u, params, kwargs_creation, times_saved)

    # Reload
    u_reloaded, times_params_reloaded = load_pinn(filename, type_="pinn_mlp")
    return key, params, u, times_saved, times_params_reloaded, u_reloaded


def test_equality_save_reload_with_params_discrete_time(
    save_reload_with_params_discrete_time,
):
    """
    Test if we have correctly reloaded the same model
    """

    key, params, u, times_saved, times_params_reloaded, u_reloaded = (
        save_reload_with_params_discrete_time
    )
    key, subkey = jax.random.split(key, 2)
    test_points = jax.random.normal(subkey, shape=(10, 2))

    v_u = jax.vmap(u, (0, jinns.parameters.Params(nn_params=None, eq_params={})))
    v_u_reloaded = jax.vmap(
        u_reloaded,
        (0, jinns.parameters.Params(nn_params=None, eq_params={})),
    )

    for t, p, reloaded_t_p in zip(times_saved, params, times_params_reloaded):
        reloaded_t, reloaded_p = reloaded_t_p
        assert jnp.allclose(t, reloaded_t)
        assert jnp.allclose(
            v_u(test_points, p),
            v_u_reloaded(test_points, reloaded_p),
        )
