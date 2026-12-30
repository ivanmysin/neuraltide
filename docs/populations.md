# Популяции

NeuralTide предоставляет несколько типов популяционных моделей:

- **IzhikevichMeanField** — модель Ижикевича (mean-field)
- **WilsonCowan** — модель Вильсона-Коуэна
- **FokkerPlanckPopulation** — базовый класс для модели Фоккера-Планка
- **BrunelFokkerPlanck** — ЛИФ в приближении Фоккера–Планка (Brunel 2000, безразмерный)
- **PhysioLIFPopulation** — тот же FP-фрейм в физиологических (размерных) единицах
- **InputPopulation** — псевдо-популяция для входных генераторов (deprecated)

---

## IzhikevichMeanField

**Файл**: `neuraltide/populations/izhikevich_mf.py`

Модель Izhikevich в приближении mean-field (Montbrio-Pazo-Roxin).

### Уравнения

```
τ_pop * dr/dt = Δ_I/π + 2*r*v - (α + g_syn)*r
τ_pop * dv/dt = v² - α*v - w + I_ext + I_syn - (π*r)²
τ_pop * dw/dt = a*(b*v - w) + w_jump*r
```

### Переменные состояния

Модель использует безразмерные переменные:
- `r` — безразмерная частота разрядов
- `v` — безразмерный средний мембранный потенциал (относительно V_rest)
- `w` — безразмерный ток адаптации

### Конструктор

```python
IzhikevichMeanField(
    dt: float,
    params: Optional[Dict[str, Any]] = None,
    name: str = "izhikevich_mf",
    **kwargs
)
```

### Параметры (params)

Модель поддерживает два режима:

#### Режим 1: Безразмерные параметры (рекомендуемый)

| Параметр | Тип | Описание | Типичные значения |
|----------|-----|-----------|------------------|
| `tau_pop` | list[float] | Постоянная времени популяции [мс] | [1.0, ...] |
| `alpha` | list[float] | Параметр порога (безразмерный) | [0.5, ...] |
| `a` | list[float] | Скорость адаптации (безразмерный) | [0.02, ...] |
| `b` | list[float] | Связь адаптации (безразмерный) | [0.2, ...] |
| `w_jump` | list[float] | Скачок адаптации (безразмерный) | [0.1, ...] |
| `Delta_I` | list[float] | Спред тока Лоренца (безразмерный) | [0.5, ...] |
| `I_ext` | list[float] | Внешний ток (безразмерный) | [1.0, ...] |

**Пример**:
```python
pop = IzhikevichMeanField(
    dt=0.5,
    params={
        "tau_pop": {"value": [1.0, 1.0, 1.0, 1.0], "trainable": False},
        "alpha": {"value": [0.5, 0.5, 0.5, 0.5], "trainable": False},
        "a": {"value": [0.02, 0.02, 0.02, 0.02], "trainable": False},
        "b": {"value": [0.2, 0.2, 0.2, 0.2], "trainable": False},
        "w_jump": {"value": [0.1, 0.1, 0.1, 0.1], "trainable": False},
        "Delta_I": {
            "value": [0.5, 0.6, 0.5, 0.6],
            "trainable": True,
            "min": 0.01,
            "max": 2.0,
        },
        "I_ext": {"value": [1.0, 1.2, 1.0, 1.2], "trainable": True},
    },
)
```

#### Режим 2: Размерные параметры (для обратной совместимости)

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `V_rest` | float | Потенциал покоя [мВ] |
| `V_T` | float | Пороговый потенциал [мВ] |
| `V_peak` | float | Пиковый потенциал [мВ] (игнорируется) |
| `V_reset` | float | Потенциал сброса [мВ] (игнорируется) |
| `Cm` | float | Мембранная ёмкость [пФ] |
| `K` | float | Параметр масштабирования [нС/мВ] |
| `A` | float | Параметр адаптации A |
| `B` | float | Параметр адаптации B |
| `W_jump` | float | Скачок адаптации |
| `Delta_I` | float | Спред тока [пА] |
| `I_ext` | float | Внешний ток [пА] |

**Связь с синапсами.** Состояние `v` остаётся безразмерным — это отсчёт
от `V_rest` (в обоих режимах параметров). Поэтому `e_r`/`gsyn_max`
синапсов, подключённых к этой популяции, нужно конвертировать из
литературных мВ/нС — формулы и пример см. в
[synapses.md](synapses.md) «Единицы gsyn_max и e_r».

**Пример**:
```python
pop = IzhikevichMeanField(
    dt=0.5,
    params={
        "V_rest": -57.6,
        "V_T": -35.5,
        "V_peak": 21.7,
        "V_reset": -48.7,
        "Cm": 114.0,
        "K": 1.194,
        "A": 0.0046,
        "B": 0.2157,
        "W_jump": 2.0,
        "Delta_I": 20.0,
        "I_ext": 120.0,
    },
)
```

### Состояние

```python
state_size = [
    tf.TensorShape([1, n_units]),  # r
    tf.TensorShape([1, n_units]),  # v
    tf.TensorShape([1, n_units]),  # w
]
```

### Начальное состояние

`get_initial_state()` возвращает `[r=0, v=0, w=0]`, что соответствует состоянию покоя.

### Observables

```python
{
    "firing_rate": r,  # безразмерная частота (для Hz: r / (tau_pop * 1e-3))
    "v_mean": v,  # безразмерный потенциал
    "w_mean": w,  # безразмерный ток адаптации
}
```

### Преобразование размеров

Статический метод `dimensionless_to_dimensional()` преобразует безразмерные параметры обратно в размерные:

```python
IzhikevichMeanField.dimensionless_to_dimensional(
    tau_pop=1.0,
    alpha=0.5,
    a=0.02,
    b=0.2,
    w_jump=0.1,
    Delta_I=0.5,
    I_ext=1.0,
    V_rest=-57.6,
    K=1.194,
)
# Returns: {'V_T': ..., 'Cm': ..., 'A': ..., 'B': ..., 'W_jump': ..., 'Delta_I': ..., 'I_ext': ...}
```

---

## WilsonCowan

**Файл**: `neuraltide/populations/wilson_cowan.py`

Модель Вильсона–Коуэна в форме одной популяции (rate model). Одна
популяция описывается одной переменной E — нормированной активностью
(0..1). Торможение учитывается через входящие синаптические токи
(в том числе от отдельных тормозных популяций с отрицательным весом).

### Уравнения

```
τ * dE/dt = -E + F(w*E + I_ext + I_syn)

F(x) = 1 / (1 + exp(-a*(x - theta)))
```

### Конструктор

```python
WilsonCowan(
    dt: float,
    params: dict,
    **kwargs
)
```

`n_units` выводится из максимальной длины параметров (как у
`IzhikevichMeanField`), явно не передаётся.

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `tau` | list[float] | Постоянная времени | мс |
| `a` | list[float] | Крутизна сигмоиды | безразмерная |
| `theta` | list[float] | Порог сигмоиды | мВ |
| `w` | list[float] | Рекуррентный вес | безразмерный |
| `I_ext` | list[float] | Внешний ток | мВ |
| `max_rate` | list[float] | Масштаб частоты разрядов | Гц |

**Пример**:
```python
pop = WilsonCowan(
    dt=0.5,
    params={
        "tau": [10.0, 10.0],
        "a": [1.0, 1.0],
        "theta": [0.0, 0.0],
        "w": [1.0, 1.0],
        "I_ext": [0.5, 0.5],
        "max_rate": [100.0, 100.0],
    },
)
# n_units=2
```

### Состояние

```python
state_size = [
    tf.TensorShape([1, n_units]),  # E
]
```

### Observables

```python
{"firing_rate": relu(E) * max_rate}  # нет 'v_mean'
```

---

## FokkerPlanckPopulation

**Файл**: `neuraltide/populations/fokker_planck.py`

Базовый класс для популяций с дискретизованным распределением P(V, t).

### Концепция

Модель описывает эволюцию распределения вероятностей потенциалов на дискретной сетке. Пользователь наследует класс и реализует `derivatives()` с дискретизованным оператором Фоккера-Планка.

### Конструктор

```python
FokkerPlanckPopulation(
    n_units: int,
    dt: float,
    grid_size: int = 100,
    v_min: float = -100.0,
    v_max: float = 50.0,
    **kwargs
)
```

### Параметры

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `grid_size` | int | Число точек на сетке (по умолчанию 100) |
| `v_min` | float | Минимальное значение потенциала [мВ] |
| `v_max` | float | Максимальное значение потенциала [мВ] |

### Состояние

```python
state_size = [tf.TensorShape([1, grid_size])]  # P(V)
```

### Методы

#### `get_boundary_flux(P, dV)`

Вычисляет поток через правую границу (пороговый потенциал):

```
J_out = -D * dP/dV|_{V=V_threshold}
```

### Пример: создание собственной Fokker-Planck модели

```python
class LeakyIF(FokkerPlanckPopulation):
    def __init__(self, n_units: int, dt: float, params: dict, **kwargs):
        super().__init__(n_units=n_units, dt=dt, **kwargs)

        self.v_reset = self._make_param(params, "v_reset")
        self.v_thresh = self._make_param(params, "v_thresh")
        self.tau_m = self._make_param(params, "tau_m")

    def derivatives(self, state, total_synaptic_input):
        P = state[0]
        I_syn = total_synaptic_input["I_syn"]

        # Дискретизованный оператор Фоккера-Планка
        # ... (реализация пользователя)

        return [dPdt]

    def get_firing_rate(self, state):
        P = state[0]
        return self.get_boundary_flux(P, self.dV)
```

---

## BrunelFokkerPlanck

**Файл**: `neuraltide/populations/brunel_fp.py`

Готовая популяция ЛИФ-нейронов в приближении Фоккера–Планка по
Brunel (2000), модель A (одинаковые нейроны). Уравнение для плотности
распределения потенциалов `P(V, t)` на сетке `[v_min, v_theta]`:

```
τ_m · ∂P/∂t = (σ²/2) · ∂²P/∂V² + ∂/∂V[(V − μ)·P]

μ(t)  = mu_0 + I_syn(t)     — синаптический ток добавляется к дрейфу
σ²(t) = sigma_ext²          — параметр
```

Граничные условия: поглощающий порог `v_theta` (частота разрядов —
диффузионный поток через порог), реинжекция потока `ν(t − τ_rp)` в
точке `v_reset`, рефрактерная масса `p_r = ∫_{t−τ_rp}^{t} ν(u) du`.
Нормировка `∫P dV + p_r = 1` сохраняется схемой точно.

Дискретизация: консервативная конечно-объёмная схема (диффузия —
центральные разности, дрейф — против потока) с внутренним
субшагиванием по Куранту и защитой от отрицательной плотности.
Задержка `τ_rp` — кольцевой буфер из `τ_rp/dt` значений ν.
Рекомендуются `EulerIntegrator`/`HeunIntegrator`.

### Конструктор

```python
BrunelFokkerPlanck(
    dt: float,
    params: dict,
    grid_size: int = 300,
    v_min: float = -100.0,
    **kwargs
)
```

Один объект — одна FP-популяция (`n_units = 1`).

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `tau_m` | float | Мембранная постоянная времени | мс |
| `v_theta` | float | Пороговый потенциал | мВ |
| `v_reset` | float | Потенциал сброса | мВ |
| `tau_rp` | float | Рефрактерный период | мс |
| `mu_0` | float | Средний дрейф в покое | мВ |
| `sigma_ext` | float | Стандартное отклонение шума | мВ |

### Состояние

```python
state_size = [
    tf.TensorShape([1, grid_size]),  # P(V)
    tf.TensorShape([1, 1]),  # p_r
    tf.TensorShape([1, tau_rp / dt]),  # буфер задержки ν
]
```

### Observables

```python
{"firing_rate", "v_mean", "p_refractory"}
```

### Проверка

Стационарная частота совпадает с самосогласованным уравнением (21)
Brunel (2000) с точностью ~0.2% (сетка 250, режим у порога);
пример запуска — [`examples/example_06_brunel_fp.py`](../examples/example_06_brunel_fp.py).

---

## PhysioLIFPopulation

**Файл**: `neuraltide/populations/physio_lif.py`

Тот же FP-фрейм, что у `BrunelFokkerPlanck`, но в физиологических
(размерных) единицах. Мембранная динамика популяции:

```
C_m · dV/dt = −g_L·(V − E_L) + I_inj + I_syn(t) + шум,
```

коэффициенты общего FP-ядра (τ_m = C_m/g_L):

```
α(t) = (g_L·E_L + I_inj + I_syn(t)) / C_m   [B]
β    = g_L / C_m
D    = sigma_I² / (2·C_m²)
```

Граничные условия, состояние `[P, p_r, nu_buf]` и дискретизация —
общие с `BrunelFokkerPlanck`: поглощающий порог, реинжекция
`ν(t − τ_rp)` в узел `V_reset`, рефрактерная масса `p_r`, нормировка
`∫P dV + p_r = 1`, внутреннее CFL-субшагивание. Различие — только
параметризация и единицы: `BrunelFokkerPlanck` — безразмерный фрейм
статьи (τ_m, mu_0, sigma_ext), `PhysioLIFPopulation` — размерный
(C_m, g_L, E_L, I_inj, sigma_I).

### Конструктор

```python
PhysioLIFPopulation(
    dt: float,
    params: dict,
    grid_size: int = 300,
    v_min: float | None = None,
    **kwargs
)
```

`v_min=None` (по умолчанию) — домен с запасом снизу (см. «Домен»):
`v_min = min(V_reset, E_L) − 3·σ_V`.
Один объект — одна FP-популяция (`n_units = 1`).

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `C_m` | float | Удельная ёмкость мембраны | uF/cm² |
| `g_L` | float | Удельная проводимость утечки | mS/cm² |
| `E_L` | float | Потенциал покоя | мВ |
| `V_th` | float | Пороговый потенциал | мВ |
| `V_reset` | float | Потенциал сброса | мВ |
| `tau_rp` | float | Рефрактерный период | мс |
| `I_inj` | float | Постоянный инжектируемый ток | uA/cm² |
| `sigma_I` | float | Стандартное отклонение шумового тока | uA/cm² |

Параметры задаются как сырые значения или dict
`{'value', 'trainable', 'min', 'max'}`; типичный обучаемый кандидат —
`I_inj` (ток в единицах площади, а не пикоамперы на нейрон).

### Контракт токов (current-only, фаза 1)

Связь с сетью — только по току: в дрейф входит `I_syn` в uA/cm²
(mS/cm² · мВ = uA/cm² при заданных единицах). Суммарная проводимость
`g_syn` в коэффициенты не входит: `β = g_L/C_m` фиксирована
параметрами мембраны, из пар «g_syn/e_r» популяция потребляет только
ток — подключайте синапсы, выдающие ток в этих единицах (например,
`StaticSynapse` с `gsyn_max` в mS/cm² и `e_r` в мВ), или задавайте
ток напрямую в `syn = {"I_syn": ..., "g_syn": ...}`. Проводимостная
связь (g_syn в β) — потенциальная фаза 2, отдельный план.

### Синапсы, включая NMDA

Штатные классы синапсов (`StaticSynapse`, `TsodyksMarkramSynapse`,
`NMDASynapse`, ...) с `PhysioLIFPopulation` работают как есть: сеть
передаёт синапсу средний потенциал популяции `v_mean`, синапс считает
ток по своей штатной формуле. У `NMDASynapse` магниевый блок
линеаризуется по `v_mean`: `I = g·B(v_mean)·(e_r − v_mean)` —
стандартная для пакета замена `B(V)` значением в среднем потенциале.
Режим применим, пока `P(V)` узко относительно шкалы нелинейности
блока `1/av` (для параметров Jahr–Stevens `av = 0.062` 1/мВ ≈ 16 мВ;
стационарная `σ_V = sigma_I/√(2·g_L·C_m)` обычно 1–3 мВ). Внутри-FP
вариант (`B(V)` под знаком интеграла по `P(V)`) — фаза 2; признаки
необходимости: сильный NMDA при одновременно широком `P(V)`, когда
подстановка `v_mean` заметно смещает средний ток.

### Домен

Домен по умолчанию — с запасом снизу:
`v_min = min(V_reset, E_L) − 3·σ_V`, где
`σ_V = sigma_I/√(2·g_L·C_m)` — стационарная дисперсия напряжения
(эвристика ~99.7 %). `V_reset` — точка реинжекции, а не граница: шум
и входы уводят `V` ниже `V_reset`, а при `E_L < V_reset` стационарная
масса концентрируется около `V_ss ≈ E_L`; узкий домен `[V_reset, V_th]`
теряет эту массу. Домен переопределяется явным `v_min`; при явном
`v_min ≥ min(V_reset, E_L)` выдаётся UserWarning («сетка без запаса
снизу»). Для near-threshold сверок с аналитикой широкий домен точнее
(так настроены стационарные тесты пакета).

### Стационарная частота

Установившаяся частота совпадает с уравнением (21) Brunel (2000) —
[`context/Brunel - 2000 - Dynamics of sparsely connected networks of excitat.pdf`](../context/Brunel%20-%202000%20-%20Dynamics%20of%20sparsely%20connected%20networks%20of%20excitat.pdf) —
с подстановкой `μ → V_ss = E_L + I/g_L`, `σ → σ_I/√(g_L·C_m)`
(= √2·σ_V), `τ_m = C_m/g_L`:

```
ν0 = [τ_rp + τ_m·√π · ∫_{y_r}^{y_th} erfcx(−u) du]⁻¹,   y = (V − μ)/σ
```

У Брюнеля `σ²` вдвое больше стационарной дисперсии OU
(`σ_V² = D·τ_m` — ловушка №3 того же раздела); сверка надёжна не у
самой границы порога (ловушка №4). Проверено: 0.107% (near-threshold,
grid 250) и 3.937% (suprathreshold, grid 500). Готовый сценарий —
[`examples/example_physio_lif.py`](../examples/example_physio_lif.py).

### Интегратор

Как у `BrunelFokkerPlanck`: `EulerIntegrator`/`HeunIntegrator` —
буфер задержки `ν(t − τ_rp)` точен для Эйлера; network-wide режим не
поддержан.

### Состояние

```python
state_size = [
    tf.TensorShape([1, grid_size]),  # P(V)
    tf.TensorShape([1, 1]),  # p_r
    tf.TensorShape([1, tau_rp / dt]),  # буфер задержки ν
]
```

### Observables

```python
{"firing_rate", "v_mean", "p_refractory"}  # частота в Гц, потенциал в мВ
```

---

## InputPopulation (deprecated)

**Файл**: `neuraltide/populations/input_population.py`

> **Внимание**: `InputPopulation` deprecated. Используйте `NetworkGraph.declare_input()` и предвычисленные входы вместо оборачивания генераторов в `InputPopulation`.

Псевдо-популяция без динамики, оборачивающая BaseInputGenerator.

### Назначение

Позволяет подключать внешние входные сигналы к сети через полноценные обучаемые синапсы, единообразно с рекуррентными проекциями между динамическими популяциями.

### Семантика

- Не имеет уравнений динамики (`derivatives()` возвращает `[]`)
- Не обновляется интегратором
- Состояние: `[t_current, extra_inputs]` — тензоры формы `[1, 1]` (время в мс) и `[1, n_cols]` (дополнительные данные — координаты, параметры стимула и т.д.)
- `get_firing_rate(state)` вызывает `generator(state[0], extra_inputs=state[1])`
- Не может быть целью синапса (только источником)

### Новый подход

Вместо `InputPopulation` используйте:

```python
# 1. Объявление входа
graph = NetworkGraph(dt=0.5)
graph.declare_input("theta", n_units=gen.n_units)

# 2. Предвычисление входных частот
inputs = graph.pack_inputs({"theta": gen(t_seq)})

# 3. Передача в сеть
output = network(t_seq, inputs=inputs)
```

### Конструктор (deprecated)

```python
InputPopulation(
    generator: BaseInputGenerator,
    **kwargs
)
```

### Пример (deprecated)

```python
from neuraltide.inputs import SinusoidalGenerator
from neuraltide.populations import InputPopulation

gen = SinusoidalGenerator(
    dt=0.5,
    params={
        "amplitude": 10.0,
        "freq": 8.0,
        "phase": 0.0,
        "offset": 5.0,
    },
)

# Не рекомендуется:
input_pop = InputPopulation(generator=gen)

# Рекомендуется:
graph.declare_input("my_input", n_units=gen.n_units)
inputs = graph.pack_inputs({"my_input": gen(t_seq)})
output = network(t_seq, inputs=inputs)
```
