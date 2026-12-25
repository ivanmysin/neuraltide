"""
Тесты P1: view-хелперы CalibrationProblem, градиент по x0-записям и
FrozenProblem.

Покрываются: time_slice/with_objective/with_inputs/with_initial_state
дают ту же потерю, что и ручная CalibrationProblem на соответствующем
протоколе; счётчики view общие с базовой задачей; градиент по
x0-координатам проходит направленный Taylor test (float64, оба
grad_mode) и согласован с конечными разностями; FrozenProblem: свободные
координаты согласованы с FD, фиксированные исключены и заморожены.
"""

import warnings

import numpy as np
import pytest
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.optimization import (
    CalibrationProblem,
    Experiment,
    FrozenProblem,
    ObservationSpec,
    ParameterEntry,
    ParameterSpace,
    ResidualLoss,
    StateLocator,
    minimize_lbfgsb,
    taylor_test,
)
from neuraltide.populations import WilsonCowan


def _vg(problem):
    def vg(phi_np):
        ev, grad = problem.value_and_gradient(phi_np)
        return ev.loss, np.asarray(grad, dtype=np.float64)

    return vg


def _x0_values(space, fill=0.3):
    return {
        name: (
            entry.variable.numpy()
            if entry.variable is not None
            else np.full(entry.shape, fill, dtype=np.float64)
        )
        for name, entry in space.entries.items()
    }


class TestTimeSlice:
    def test_matches_manual_problem_on_slice(self, l0_problem):
        problem = l0_problem
        target = problem.objective.observations[0].target
        start, stop = 10, 50
        sliced_target = target[:, start:stop]
        sliced_loss = ResidualLoss(
            [
                ObservationSpec(
                    name="obs", population="exc", target=sliced_target, sigma=2.0
                )
            ]
        )
        view = problem.time_slice(start, stop).with_objective(sliced_loss)
        manual = CalibrationProblem(
            problem.network,
            problem.parameter_space,
            problem.t_sequence[:, start:stop],
            inputs=problem.inputs[:, start:stop],
            objective=sliced_loss,
        )
        phi0 = np.asarray(problem.pack())
        assert view.evaluate(phi0).loss == pytest.approx(
            manual.evaluate(phi0).loss, rel=1e-6
        )

    def test_slices_inputs_along_time(self, l0_problem):
        problem = l0_problem
        view = problem.time_slice(0, 30)
        assert view.t_sequence.shape[1] == 30
        assert view.inputs.shape[1] == 30
        # протокол базовой задачи не изменился
        assert problem.t_sequence.shape[1] == 60


class TestWithObjectiveAndInputs:
    def test_with_objective_matches_manual(self, l0_problem):
        problem = l0_problem
        target = problem.objective.observations[0].target
        loss2 = ResidualLoss(
            [
                ObservationSpec(
                    name="obs", population="exc", target=target * 1.5, sigma=2.0
                )
            ]
        )
        view = problem.with_objective(loss2)
        manual = CalibrationProblem(
            problem.network,
            problem.parameter_space,
            problem.t_sequence,
            inputs=problem.inputs,
            objective=loss2,
        )
        phi0 = np.asarray(problem.pack())
        assert view.evaluate(phi0).loss == pytest.approx(
            manual.evaluate(phi0).loss, rel=1e-6
        )

    def test_with_inputs_matches_manual(self, l0_problem):
        problem = l0_problem
        inputs2 = problem.inputs * 0.0
        view = problem.with_inputs(inputs2)
        manual = CalibrationProblem(
            problem.network,
            problem.parameter_space,
            problem.t_sequence,
            inputs=inputs2,
            objective=problem.objective,
        )
        phi0 = np.asarray(problem.pack())
        assert view.evaluate(phi0).loss == pytest.approx(
            manual.evaluate(phi0).loss, rel=1e-6
        )

    def test_with_initial_state_matches_manual(self, l0_problem):
        problem = l0_problem
        pop0, syn0 = problem.network.get_initial_state()
        new_pop = [tf.constant([[0.5]], dtype=pop0[0].dtype)] + list(pop0[1:])
        state = (new_pop, syn0)
        view = problem.with_initial_state(state)
        manual = CalibrationProblem(
            problem.network,
            problem.parameter_space,
            problem.t_sequence,
            inputs=problem.inputs,
            objective=problem.objective,
            initial_state=state,
        )
        phi0 = np.asarray(problem.pack())
        assert view.evaluate(phi0).loss == pytest.approx(
            manual.evaluate(phi0).loss, rel=1e-6
        )


class TestValidateHeldOut:
    def test_validate_uses_held_out_experiments(self, l0_factory):
        neuraltide.config.set_dtype(tf.float64)
        network, space, t_seq, inputs, loss = l0_factory()
        inputs_held = inputs * 0.5
        target_held = network(t_seq, inputs=inputs_held).firing_rates["exc"]
        loss_held = ResidualLoss(
            [
                ObservationSpec(
                    name="obs", population="exc", target=target_held, sigma=2.0
                )
            ]
        )
        held = Experiment(
            name="held", t_sequence=t_seq, inputs=inputs_held, objective=loss_held
        )
        problem = CalibrationProblem(
            network, space, t_seq, inputs=inputs, objective=loss, held_out=[held]
        )
        phi0 = np.asarray(problem.pack(), dtype=np.float64) + 0.1
        val = problem.validate(phi0)
        assert set(val) == {"held"}
        manual = CalibrationProblem(
            network, space, t_seq, inputs=inputs_held, objective=loss_held
        )
        assert val["held"] == pytest.approx(manual.evaluate(phi0).loss)
        # validate увеличивает n_forward на число held-out прогонов
        assert problem.n_forward >= 1

    def test_validate_empty_without_held_out(self, l0_problem):
        assert l0_problem.validate() == {}


class TestSharedCounters:
    def test_views_share_counters_with_base(self, l0_problem):
        problem = l0_problem
        # objective под срез времени (таргет срезается вместе с протоколом)
        target = problem.objective.observations[0].target[:, 5:20]
        sliced_loss = ResidualLoss(
            [ObservationSpec(name="obs", population="exc", target=target, sigma=2.0)]
        )
        base_forward = problem.n_forward
        view = problem.time_slice(5, 20).with_objective(sliced_loss)
        view.evaluate()
        assert problem.n_forward == base_forward + 1
        assert view.n_forward == problem.n_forward

        other = view.with_objective(
            ResidualLoss(
                [
                    ObservationSpec(
                        name="obs", population="exc", target=target, sigma=2.0
                    )
                ]
            )
        )
        other.evaluate()
        assert problem.n_forward == base_forward + 2

        base_grad = problem.n_gradient
        view.value_and_gradient()
        assert problem.n_gradient == base_grad + 1
        assert view.n_gradient == problem.n_gradient
        assert problem.wall_time > 0.0

    def test_views_do_not_replace_base_protocol(self, l0_problem):
        problem = l0_problem
        phi0 = np.asarray(problem.pack())
        loss_ref = problem.evaluate(phi0).loss
        problem.with_inputs(problem.inputs * 0.0).evaluate(phi0)
        assert problem.evaluate(phi0).loss == pytest.approx(loss_ref, rel=1e-6)


class TestInitialStateGradient:
    """Градиент по x0-координатам (float64)."""

    def _problem_with_x0(self, l0_factory, grad_mode="assign"):
        neuraltide.config.set_dtype(tf.float64)
        network, space, t_seq, inputs, loss = l0_factory()
        space.add_initial_state_entries(network)
        problem = CalibrationProblem(
            network, space, t_seq, inputs=inputs, objective=loss, grad_mode=grad_mode
        )
        phi0 = np.asarray(space.pack(_x0_values(space)), dtype=np.float64)
        return problem, phi0

    @pytest.mark.parametrize("grad_mode", ["assign", "chain"])
    def test_taylor_test_x0_gradient(self, l0_factory, grad_mode):
        problem, phi0 = self._problem_with_x0(l0_factory, grad_mode)
        report = taylor_test(_vg(problem), phi0)
        assert 0.9 < report["slope_R0_median"] < 1.1
        assert 1.8 < report["slope_R1_median"] < 2.2

    def test_x0_gradient_matches_fd(self, l0_factory):
        problem, phi0 = self._problem_with_x0(l0_factory)
        _, grad = problem.value_and_gradient(phi0)
        h = 1e-5
        fd = np.zeros_like(phi0)
        for i in range(phi0.shape[0]):
            step = np.zeros_like(phi0)
            step[i] = h
            fp = problem.evaluate(phi0 + step).loss
            fm = problem.evaluate(phi0 - step).loss
            fd[i] = (fp - fm) / (2.0 * h)
        # x0-координата вносит ненулевой вклад
        assert abs(fd[-1]) > 0.0
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=1e-5, atol=1e-8)

    def test_both_modes_agree_with_x0(self, l0_factory):
        problem, phi0 = self._problem_with_x0(l0_factory, grad_mode="assign")
        _, g_assign = problem.value_and_gradient(phi0)
        problem.grad_mode = "chain"
        _, g_chain = problem.value_and_gradient(phi0)
        np.testing.assert_allclose(
            np.asarray(g_assign), np.asarray(g_chain), rtol=1e-8, atol=1e-10
        )


class TestFrozenProblem:
    def _build(self, l0_factory):
        neuraltide.config.set_dtype(tf.float64)
        network, space, t_seq, inputs, loss = l0_factory()
        problem = CalibrationProblem(
            network, space, t_seq, inputs=inputs, objective=loss
        )
        return problem

    def test_free_coords_match_fd(self, l0_factory):
        problem = self._build(l0_factory)
        frozen = FrozenProblem(problem, free_names=["exc/tau", "exc/I_ext"])
        assert frozen.size == 2
        assert frozen.free_names == ["exc/tau", "exc/I_ext"]
        phi0 = np.asarray(frozen.pack(), dtype=np.float64) + 0.05
        _ev, grad = frozen.value_and_gradient(phi0)
        assert np.asarray(grad).shape == (frozen.size,)
        h = 1e-6
        fd = np.zeros_like(phi0)
        for i in range(phi0.shape[0]):
            step = np.zeros_like(phi0)
            step[i] = h
            fp = frozen.evaluate(phi0 + step).loss
            fm = frozen.evaluate(phi0 - step).loss
            fd[i] = (fp - fm) / (2.0 * h)
        np.testing.assert_allclose(np.asarray(grad), fd, rtol=1e-5, atol=1e-8)

    def test_fixed_coordinates_are_frozen(self, l0_factory):
        problem = self._build(l0_factory)
        frozen = FrozenProblem(
            problem, free_names=["exc/I_ext"], fixed={"exc/tau": 20.0}
        )
        assert frozen.size == 1
        phi0 = np.asarray(frozen.pack())
        loss_ref = frozen.evaluate(phi0).loss
        # ручное изменение замороженной переменной не влияет на frozen
        problem.parameter_space.entries["exc/tau"].variable.assign([33.0])
        assert frozen.evaluate(phi0).loss == pytest.approx(loss_ref, rel=1e-10)
        # reduced-градиент не содержит замороженных координат
        _, grad = frozen.value_and_gradient(phi0)
        assert np.asarray(grad).shape == (1,)
        # unpack возвращает только свободные записи
        assert set(frozen.unpack(phi0)) == {"exc/I_ext"}

    def test_minimize_lbfgsb_small_problem(self, l0_factory):
        """L-BFGS-B на FrozenProblem малой размерности сходится.

        Регрессия по полевому отчёту: SIGSEGV на 142 параметрах —
        масштабо-зависимый эффект больших графов; на малых пространствах
        путь корректен (см. docs/troubleshooting.md).
        """
        problem = self._build(l0_factory)
        frozen = FrozenProblem(problem, free_names=["exc/I_ext"])
        phi0 = np.asarray(frozen.pack(), dtype=np.float64) + 0.05
        result = minimize_lbfgsb(frozen, phi0, maxiter=3)
        assert result.nit <= 3
        assert result.base.loss_best < frozen.evaluate(phi0).loss

    def test_fixed_value_applied_to_evaluation(self, l0_factory):
        problem = self._build(l0_factory)
        space = problem.parameter_space
        frozen = FrozenProblem(problem, fixed={"exc/tau": 12.0})
        phi0 = np.asarray(frozen.pack())
        ev = frozen.evaluate(phi0)
        names = list(space.entries)
        tau_idx = names.index("exc/tau")
        full = np.array(problem.pack(), dtype=np.float64)  # копия (writable)
        full[tau_idx] = 12.0  # tau: identity transform в L0-сети
        assert ev.loss == pytest.approx(problem.evaluate(full).loss, rel=1e-10)
        assert set(frozen.unpack(phi0)) == {n for n in names if n != "exc/tau"}

    def test_frozen_shares_counters_and_bounds_subset(self, l0_factory):
        problem = self._build(l0_factory)
        frozen = FrozenProblem(problem, free_names=["exc/tau"])
        base_forward = problem.n_forward
        frozen.evaluate()
        assert problem.n_forward == base_forward + 1
        assert frozen.n_forward == problem.n_forward
        lo, hi = frozen.bounds_phi()
        assert lo.shape == hi.shape == (1,)
        assert lo[0] == pytest.approx(1.0)  # физический min tau (identity)
        assert hi[0] == pytest.approx(50.0)

    def test_unknown_names_raise(self, l0_factory):
        problem = self._build(l0_factory)
        with pytest.raises(ValueError, match="unknown free"):
            FrozenProblem(problem, free_names=["nope/param"])
        with pytest.raises(ValueError, match="unknown fixed"):
            FrozenProblem(problem, fixed={"nope/param": 1.0})
        with pytest.raises(ValueError, match="both free and fixed"):
            FrozenProblem(problem, free_names=["exc/tau"], fixed={"exc/tau": 8.0})

    # -- guard памяти eager-пути (Task 2, ветка NOT_REPRODUCED) ----------

    def _build_wide(self, batch=2, compiled=False):
        """Широкая сеть (size > 64) с батчевым протоколом для guard-тестов."""
        dt = 0.5
        n_pops = 35  # 2 trainable-записи на популяцию -> size = 70
        graph = NetworkGraph(dt=dt)
        graph.declare_input("in", n_units=1)
        for i in range(n_pops):
            graph.add_population(
                f"p{i}",
                WilsonCowan(
                    dt=dt,
                    params={
                        "tau": {
                            "value": [10.0],
                            "trainable": True,
                            "min": 1.0,
                            "max": 50.0,
                        },
                        "a": 1.0,
                        "theta": 0.0,
                        "w": 0.2,
                        "I_ext": {"value": [0.5], "trainable": True},
                        "max_rate": 100.0,
                    },
                    name=f"p{i}",
                ),
            )
        network = NetworkRNN(graph, EulerIntegrator())
        n_steps = 8
        dtype = neuraltide.config.get_dtype()
        t_seq = tf.constant(
            np.broadcast_to(
                (np.arange(n_steps) * dt)[None, :, None], (batch, n_steps, 1)
            ),
            dtype=dtype,
        )
        inputs = graph.pack_inputs({"in": tf.ones((batch, n_steps, 1), dtype=dtype)})
        target = network(t_seq, inputs=inputs).firing_rates["p0"]
        loss = ResidualLoss(
            [ObservationSpec(name="obs", population="p0", target=target, sigma=2.0)]
        )
        space = ParameterSpace.from_network(network)
        return CalibrationProblem(
            network,
            space,
            t_seq,
            inputs=inputs,
            objective=loss,
            compiled=compiled,
        )

    @staticmethod
    def _guard_warnings(func):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            func()
        return [w for w in rec if "repro_frozen" in str(w.message)]

    def test_eager_memory_guard_warns_large_batched_space(self):
        problem = self._build_wide(batch=2, compiled=False)
        assert problem.compiled is False
        assert problem.parameter_space.size > 64
        hits = self._guard_warnings(lambda: FrozenProblem(problem))
        assert len(hits) == 1
        assert "compiled=True" in str(hits[0].message)

    def test_eager_memory_guard_silent_when_compiled(self):
        problem = self._build_wide(batch=2, compiled=True)
        assert self._guard_warnings(lambda: FrozenProblem(problem)) == []

    def test_eager_memory_guard_silent_small_space(self, l0_problem):
        assert l0_problem.parameter_space.size <= 64
        assert self._guard_warnings(lambda: FrozenProblem(l0_problem)) == []

    def test_eager_memory_guard_silent_batch_one(self):
        problem = self._build_wide(batch=1, compiled=False)
        assert self._guard_warnings(lambda: FrozenProblem(problem)) == []


class TestNonTrainableEntries:
    """C8: non-trainable записи ParameterSpace вне φ — materialize/FrozenProblem."""

    @staticmethod
    def _manual_entry():
        return ParameterEntry(
            full_name="manual/const",
            shape=tf.TensorShape([1]),
            trainable=False,
            variable=None,
            group="population",
        )

    def _build_with_const(self, l0_factory):
        neuraltide.config.set_dtype(tf.float64)
        network, space, t_seq, inputs, loss = l0_factory()
        space.add_entry(self._manual_entry())
        problem = CalibrationProblem(
            network, space, t_seq, inputs=inputs, objective=loss
        )
        return problem

    # -- FrozenProblem -------------------------------------------------
    def test_frozen_default_free_names_are_trainable_only(self, l0_factory):
        problem = self._build_with_const(l0_factory)
        frozen = FrozenProblem(problem)
        assert frozen.free_names == ["exc/tau", "exc/I_ext", "in->exc/gsyn_max"]
        assert frozen.size == 3
        phi0 = np.asarray(frozen.pack(), dtype=np.float64)
        _ev, grad = frozen.value_and_gradient(phi0)
        assert np.asarray(grad).shape == (frozen.size,)
        lo, hi = frozen.bounds_phi()
        assert lo.shape == hi.shape == (frozen.size,)

    def test_frozen_nontrainable_free_raises(self, l0_factory):
        problem = self._build_with_const(l0_factory)
        with pytest.raises(ValueError, match="оптимизируем"):
            FrozenProblem(problem, free_names=["manual/const"])

    def test_frozen_nontrainable_fixed_raises(self, l0_factory):
        problem = self._build_with_const(l0_factory)
        with pytest.raises(ValueError, match="оптимизируем"):
            FrozenProblem(problem, fixed={"manual/const": 0.1})

    def test_frozen_unknown_names_still_raise(self, l0_factory):
        problem = self._build_with_const(l0_factory)
        with pytest.raises(ValueError, match="unknown free"):
            FrozenProblem(problem, free_names=["nope/param"])
        with pytest.raises(ValueError, match="unknown fixed"):
            FrozenProblem(problem, fixed={"nope/param": 1.0})

    # -- _materialize_initial_state ------------------------------------
    def test_nontrainable_x0_entry_skipped_uses_base_state(self, l0_factory):
        neuraltide.config.set_dtype(tf.float64)
        network, space, t_seq, inputs, loss = l0_factory()
        space.add_initial_state_entries(network)
        entry = space.entries["x0/exc/0"]
        entry.trainable = False
        # Сломанный locator: trainable-only materialize не валидирует
        # non-trainable записи.
        entry.locator = StateLocator(population="nope", slot=99)

        pop0, syn0 = network.get_initial_state()
        base = (
            [tf.constant([[0.7]], dtype=tf.float64)] + list(pop0[1:]),
            list(syn0),
        )
        problem = CalibrationProblem(
            network,
            space,
            t_seq,
            inputs=inputs,
            objective=loss,
            initial_state=base,
            grad_mode="chain",
        )
        # x0-запись вне φ: только model_var-записи
        assert problem.size == space.size == 3
        # прогон использует base initial state (не значение x0-записи)
        out = problem.simulate()
        ref = network(t_seq, inputs=inputs, initial_state=base)
        np.testing.assert_allclose(
            out.firing_rates["exc"], ref.firing_rates["exc"], rtol=1e-10
        )
        # sanity: trainable-запись со значением 0.3 дала бы иную траекторию
        values = {n: 0.3 for n in space.trainable_names}
        out_x0 = problem.simulate(np.asarray(space.pack(values), dtype=np.float64))
        assert not np.allclose(out_x0.firing_rates["exc"], ref.firing_rates["exc"])

    def test_trainable_x0_bad_locator_still_validated(self, l0_factory):
        neuraltide.config.set_dtype(tf.float64)
        network, space, t_seq, inputs, loss = l0_factory()
        space.add_initial_state_entries(network)
        space.entries["x0/exc/0"].locator = StateLocator(population="nope", slot=0)
        problem = CalibrationProblem(
            network,
            space,
            t_seq,
            inputs=inputs,
            objective=loss,
            grad_mode="chain",
        )
        values = {n: 0.3 for n in space.trainable_names}
        phi = np.asarray(space.pack(values), dtype=np.float64)
        with pytest.raises(ValueError, match="locator"):
            problem.evaluate(phi)
