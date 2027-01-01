import numpy as np
import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.base import PopulationModel
from neuraltide.core.types import StateList, TensorType


class FokkerPlanckPopulation(PopulationModel):
    """
    Базовый класс для популяций с дискретизованным распределением P(V, t).

    Ядро — консервативная конечно-объёмная дискретизация уравнения
    Фоккера–Планка с линейным (OU-подобным) дрейфом:

        ∂P/∂t = D · ∂²P/∂V² + ∂/∂V [ (β·V − α) · P ],

    где α — дрейф-константа (скорость в точке V=0), β — наклон скорости,
    D — коэффициент диффузии. Коэффициенты задаёт подкласс через
    _fp_coefficients(). BrunelFokkerPlanck — частный случай с
    α = μ/τ_m, β = 1/τ_m, D = σ²/(2τ_m).

    Стандартная тройка состояний ядра: [P, p_r, nu_buf]:
        P:      [B, grid_size] — плотность вероятности на сетке V;
        p_r:    [B, 1]         — рефрактерная масса;
        nu_buf: [B, n_delay]   — кольцевой буфер задержки ν (1/мс).

    Поток через порог ν(t) — диффузионный поток на последней грани
    (адвекция у порога отключена, P(θ) = 0); задержка рефрактерности
    ν(t − τ_rp) хранится в буфере из n_delay шагов, поэтому derivatives()
    корректен для метода Эйлера (рекомендуется EulerIntegrator или
    HeunIntegrator). state_size, n_delay и маска реинжекции (_inject_mask)
    задаются подклассом.

    Контракт подкласса: реализовать _fp_coefficients() и
    get_initial_state() (валидный старт: self._gaussian_initial_state(center,
    sigma)). По умолчанию дрейф на гранях affine (βV−α); подкласс может
    переопределить _drift_at_faces() для полного нелинейного дрейфа — тот же
    hook используется upwind-схемой и динамическим CFL.

    get_firing_rate() по умолчанию возвращает поток через правую границу
    сетки (пороговый потенциал).
    """

    def __init__(
        self,
        n_units: int,
        dt: float,
        grid_size: int = 100,
        v_min: float = -100.0,
        v_max: float = 50.0,
        **kwargs,
    ):
        super().__init__(n_units=n_units, dt=dt, **kwargs)
        self.grid_size = grid_size
        self.v_min = v_min
        self.v_max = v_max
        self.dV = (v_max - v_min) / (grid_size - 1)
        self.state_size = [tf.TensorShape([1, grid_size])]
        self._v_grid = self._v_grid_or_linspace(neuraltide.config.get_dtype())
        # Маска реинжекции ν(t − τ_rp) (например, в узел v_reset);
        # None — реинжекции нет.
        self._inject_mask = None
        # Без внутреннего субшагивания; подкласс может пересчитать
        # через _cfl_substepping().
        self._n_sub = 1
        self._dt_sub = dt

    def get_boundary_flux(self, P: TensorType, dV: float) -> TensorType:
        """
        Вычисляет поток через правую границу (пороговый потенциал).

        J_out = -D * dP/dV|_{V=V_threshold}

        Args:
            P: вектор вероятностей shape [1, grid_size].
            dV: шаг сетки.

        Returns:
            scalar firing rate.
        """
        dP_dV = (P[:, -1] - P[:, -2]) / dV
        D = tf.constant(1.0, dtype=neuraltide.config.get_dtype())
        J_out = -D * dP_dV
        return J_out[:, tf.newaxis]

    def _fp_coefficients(
        self,
        total_synaptic_input: dict[str, TensorType],
        dtype: tf.DType,
    ) -> tuple[TensorType, TensorType, TensorType]:
        """
        Хук подкласса: коэффициенты (α, β, D) ядра на текущем шаге.

        Returns:
            alpha: [B] — дрейф-константа (скорость в V=0);
            beta:  скаляр — наклон скорости дрейфа;
            D:     скаляр — коэффициент диффузии.
        """
        raise NotImplementedError(
            "FokkerPlanckPopulation: подкласс должен реализовать "
            "_fp_coefficients(total_synaptic_input, dtype) -> (alpha, beta, D)."
        )

    @staticmethod
    def _cfl_substepping(
        dt: float,
        dV: float,
        D: float,
        beta: float,
        drift_span: float,
    ) -> tuple[int, float]:
        """
        Число и размер внутренних субшагов явной схемы по Куранту:
        ограничения по диффузии (dV² ≥ 2·D·h) и по дрейфу
        (|β·V − α| ≤ β·drift_span в худшем случае).
        """
        dt_diff = dV * dV / (2.0 * D) if D > 0 else dt
        dt_adv = dV / (beta * drift_span)
        dt_sub = 0.9 * min(dt, dt_diff, dt_adv)
        n_sub = max(1, int(np.ceil(dt / dt_sub)))
        return n_sub, dt / n_sub

    def _drift_at_faces(
        self,
        alpha: TensorType,
        beta: TensorType,
        total_synaptic_input: dict[str, TensorType],
        v_face: TensorType,
        dtype: tf.DType,
    ) -> TensorType:
        """Скорость в конвенции ядра `βV−α = −a(V)` на гранях ячеек."""
        return beta * v_face - alpha[:, tf.newaxis]

    def _dynamic_cfl_substeps(
        self,
        alpha: TensorType,
        beta: TensorType,
        D: TensorType,
        dtype: tf.DType,
        total_synaptic_input: dict[str, TensorType] | None = None,
    ) -> TensorType | None:
        """Динамическое число субшагов (скаляр или [B]); None — static path.

        Векторный результат задаёт собственные n_sub/h каждого batch-слота;
        общий while_loop заканчивает слоты маской без изменения P и nu_acc.
        """
        return None

    def derivatives(
        self,
        state: StateList,
        total_synaptic_input: dict[str, TensorType],
    ) -> StateList:
        P, _p_r, nu_buf = state
        dtype = neuraltide.config.get_dtype()
        alpha, beta, D = self._fp_coefficients(total_synaptic_input, dtype)

        dV = tf.constant(self.dV, dtype=dtype)
        dt = tf.constant(self.dt, dtype=dtype)
        n_sub_dynamic = self._dynamic_cfl_substeps(
            alpha, beta, D, dtype, total_synaptic_input=total_synaptic_input
        )

        nu_delayed = nu_buf[:, 0:1]  # ν(t − τ_rp), 1/мс

        # Внутренние субшаги явной схемы (устойчивость по Куранту).
        # Клип P ≥ 0 после каждого субшага: без этого центральная
        # диффузия даёт маленькие отрицательные просадки у порога,
        # а unclipped поток при max(flux, 0) создаёт массу.
        # Удаление за шаг считается точно — суммой потоков через
        # порог по субшагам — для точной бухгалтерии массы в p_r.
        P_work = P
        nu_acc = tf.zeros_like(nu_delayed)
        if n_sub_dynamic is None:
            h = tf.constant(self._dt_sub, dtype=dtype)
            for _ in range(self._n_sub):
                P_work, nu_sub = self._euler_substep(
                    P_work, alpha, beta, D, nu_delayed, dV, h, total_synaptic_input
                )
                P_work = tf.maximum(P_work, 0.0)
                nu_acc += nu_sub * h
        else:
            n_sub = tf.reshape(tf.maximum(tf.cast(n_sub_dynamic, tf.int32), 1), [-1])
            h = (dt / tf.cast(n_sub, dtype))[:, tf.newaxis]
            max_n_sub = tf.reduce_max(n_sub)

            def body(i, P_body, nu_body):
                active = (i < n_sub)[:, tf.newaxis]
                P_next, nu_sub = self._euler_substep(
                    P_body, alpha, beta, D, nu_delayed, dV, h, total_synaptic_input
                )
                P_next = tf.maximum(P_next, 0.0)
                P_body = tf.where(active, P_next, P_body)
                nu_body += tf.where(active, nu_sub * h, tf.zeros_like(nu_body))
                return i + 1, P_body, nu_body

            _, P_work, nu_acc = tf.while_loop(
                lambda i, _P, _nu: i < max_n_sub,
                body,
                (tf.constant(0, dtype=tf.int32), P_work, nu_acc),
            )
        nu_now = nu_acc / dt

        dP = (P_work - P) / dt
        dp_r, dbuf = self._refractory_rhs(nu_now, nu_delayed, nu_buf, dt)

        return [dP, dp_r, dbuf]

    def _euler_substep(
        self,
        P: TensorType,
        alpha: TensorType,
        beta: TensorType,
        D: TensorType,
        nu_delayed: TensorType,
        dV: TensorType,
        h: TensorType,
        total_synaptic_input: dict[str, TensorType] | None = None,
    ):
        """Один явный субшаг консервативной конечно-объёмной схемы.

        Дрейфовая скорость u(V) = β·V − α (поток в сторону V = α/β);
        диффузия — центральные разности, дрейф — против потока (upwind).

        Returns:
            (P_new, nu_sub): новая плотность и поток через порог
                за этот субшаг (1/мс).
        """
        # Поглощающая граница на пороге
        P_b = tf.concat([P[:, :-1], tf.zeros_like(P[:, -1:])], axis=1)

        # Потоки на гранях: диффузия (центральные) + дрейф (upwind).
        # Знак дрейфового потока отрицателен (поток к α/β).
        # α per-batch: [B] -> [B, 1].
        dP_face = (P_b[:, 1:] - P_b[:, :-1]) / dV  # [B, M-1]
        v_face = 0.5 * (self._v_grid[:, 1:] + self._v_grid[:, :-1])  # [1, M-1]
        diff_flux = -D * dP_face
        drift = self._drift_at_faces(alpha, beta, total_synaptic_input, v_face, P.dtype)
        upwind_P = tf.where(drift >= 0.0, P_b[:, 1:], P_b[:, :-1])
        adv_flux = -drift * upwind_P
        # На грани у порога адвекция отключена (P(θ) = 0)
        adv_flux = tf.concat(
            [adv_flux[:, :-1], tf.zeros_like(adv_flux[:, -1:])], axis=1
        )
        J = diff_flux + adv_flux  # [B, M-1]
        nu_sub = J[:, -1:]  # 1/мс

        dP = tf.concat(
            [
                -J[:, 0:1] / dV,
                -(J[:, 1:] - J[:, :-1]) / dV,
                -P[:, -1:] / h,  # поглощающий узел
            ],
            axis=1,
        )
        if self._inject_mask is not None:
            dP = dP + nu_delayed / dV * self._inject_mask

        return P + h * dP, nu_sub

    def _threshold_flux(
        self,
        P: TensorType,
        D: TensorType,
        dV: float,
    ) -> TensorType:
        """Поток через порог ν в 1/мс: D·P(θ−dV)/dV, P(θ)=0."""
        P_b = tf.concat([P[..., :-1], tf.zeros_like(P[..., -1:])], axis=-1)
        return D * P_b[..., -2:-1] / dV

    def _refractory_rhs(
        self,
        nu_now: TensorType,
        nu_delayed: TensorType,
        nu_buf: TensorType,
        dt: TensorType,
    ) -> tuple[TensorType, TensorType]:
        """Бухгалтерия рефрактерной массы и сдвиг кольцевого буфера ν
        (сдвиг точен для метода Эйлера)."""
        dp_r = nu_now - nu_delayed
        buf_target = tf.concat([nu_buf[:, 1:], nu_now], axis=1)
        dbuf = (buf_target - nu_buf) / dt
        return dp_r, dbuf

    def _gaussian_initial_state(
        self,
        center: TensorType,
        sigma: TensorType,
    ) -> TensorType:
        """
        Нормированное гауссово распределение на сетке V — валидное
        начальное состояние P (норма ∫P dV = 1, узел порога обнулён).

        Args:
            center: центр распределения (мВ), скалярный тензор.
            sigma: стандартное отклонение (мВ), скалярный тензор.

        Returns:
            tf.Tensor [1, grid_size].
        """
        dtype = neuraltide.config.get_dtype()
        v = tf.cast(self._v_grid_or_linspace(dtype), dtype)
        center = tf.cast(center, dtype)
        sigma = tf.cast(sigma, dtype)
        var = tf.maximum(sigma * sigma, 1e-6)
        P = tf.exp(-0.5 * (v - center) ** 2 / var)
        P = tf.concat([P[:, :-1], tf.zeros_like(P[:, -1:])], axis=1)
        return P / (tf.reduce_sum(P) * self.dV)

    def _v_grid_or_linspace(self, dtype) -> TensorType:
        """Сетка потенциалов [1, grid_size] (линейная от v_min до v_max)."""
        v_grid = tf.linspace(
            tf.constant(self.v_min, dtype=dtype),
            tf.constant(self.v_max, dtype=dtype),
            self.grid_size,
        )
        return tf.reshape(v_grid, [1, self.grid_size])

    def get_initial_state(self, batch_size: int = 1) -> StateList:
        raise NotImplementedError(
            "FokkerPlanckPopulation: базовый класс не задаёт начальное "
            "распределение. Используйте self._gaussian_initial_state(center, "
            "sigma) в подклассе или переопределите get_initial_state()."
        )

    def get_firing_rate(self, state: StateList) -> TensorType:
        P = state[0]
        return self.get_boundary_flux(P, self.dV)

    @property
    def parameter_spec(self) -> dict[str, dict[str, any]]:
        return {
            "grid_size": {
                "shape": (),
                "trainable": False,
                "constraint": None,
                "units": "dimensionless",
            },
        }
