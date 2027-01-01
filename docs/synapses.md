# Синапсы

NeuralTide предоставляет несколько типов синаптических моделей:

- **StaticSynapse** — статический синапс без пластичности
- **NMDASynapse** — NMDA синапс с магниевым блоком
- **TsodyksMarkramSynapse** — синапс с кратковременной пластичностью (STP)
- **SecondOrderSynapse** — непластичный синапс с двойной экспонентой (2-го порядка)
- **CompositeSynapse** — композитный синапс, объединяющий несколько компонент

---

## Общие принципы

### Матрица соединений pconn

Матрица `pconn` имеет форму `[n_pre, n_post]`:
- `pconn[i, j]` — вероятность/маска связи **от** популяции `i` **к** популяции `j`
- Обычно `trainable=False`

**Пример**: 2 входа → 2 нейрона, полносвязная
```python
pconn = [[1.0, 1.0], [1.0, 1.0]]
```

**Пример**: 2 входа → 2 нейрона, диагональная (1→1, 2→2)
```python
pconn = [[1.0, 0.0], [0.0, 1.0]]
```

### Выход синапса

Методы `forward()` и `compute_current()` возвращают словарь с батч-осью:
```python
{
    "I_syn": tf.Tensor[B, n_post],  # синаптический ток
    "g_syn": tf.Tensor[B, n_post],  # синаптическая проводимость
}
```

`NMDASynapse` дополнительно возвращает pre-block `g_nmda` и
`I_nmda_mean == I_syn`; сеть суммирует эти каналы отдельно для
`PhysioLIFPopulation(nmda_mode='grid')`. Поле `constraint` в примерах
`parameter_spec` ниже — legacy-метаданные, а не импортируемые классы; см.
[Ограничения](constraints.md#строки-constraint-в-parameter_spec).

### Единицы gsyn_max и e_r

Синапс вычисляет `I_syn = gsyn_max · g · (e_r − V_post)`, где `V_post` —
мембранный потенциал целевой популяции (её observables-поле `v_mean`).
Единицы `e_r` и `gsyn_max` должны быть согласованы с тем, в каких
единицах эта популяция выражает свой потенциал:

- **`IzhikevichMeanField`** (оба режима параметров): состояние `v`
  **безразмерное** — отсчёт от `V_rest`. Значения из литературы
  конвертируйте:

  ```text
  e_r*  = (E_rev_mV − V_rest_mV) / |V_rest_mV|
  gsyn* = gsyn_nS / (K_nS/мВ · |V_rest_mV|)
  ```

  Пример (CA1: `V_rest = −69.36 мВ`, `K = 1.5626 нС/мВ`): тормозный
  реверс `E_rev = −75 мВ` → `e_r* ≈ −0.081`; проводимость `1 нС` →
  `gsyn* ≈ 1 / 108.38 ≈ 0.0092`.

- **Собственные Fokker–Planck-модели**: `e_r` — в единицах вашей сетки
  по потенциалу, `gsyn_max` — согласованно с ней.

Указанные ниже в таблицах «мВ»/«мС/см²» — это масштаб для популяций,
выражающих потенциал в физических единицах; для безразмерных mean-field
популяций используйте конверсию выше. То же согласование касается
`av_nmda`/`v_ref` NMDA-синапса: они работают с тем же `v_mean` целевой
популяции.

---

## StaticSynapse

**Файл**: `neuraltide/synapses/static.py`

Статический синапс без пластичности.

### Уравнения

```
I_syn = gsyn_max * FRpre_normed * (e_r - post_v)
g_syn = gsyn_max * FRpre_normed
```

где `FRpre_normed = pconn * (pre_firing_rate / 1000)` (частотная семантика, без dt).
`forward()` и `compute_current()` дают одинаковый ток; параметр `dt` в сигнатуре
`forward()` сохранён по контракту `SynapseModel`, но на результат не влияет.

### Конструктор

```python
StaticSynapse(
    n_pre: int,
    n_post: int,
    dt: float,
    params: dict,
    **kwargs
)
```

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `gsyn_max` | float/matrix | Максимальная проводимость | ед. V_post (см. «Единицы gsyn_max и e_r») |
| `pconn` | matrix [n_pre, n_post] | Матрица соединений | безразмерный |
| `e_r` | float/matrix | Потенциал реверса | ед. V_post (см. «Единицы gsyn_max и e_r») |

**Пример**:
```python
syn = StaticSynapse(
    n_pre=1,
    n_post=2,
    dt=0.5,
    params={
        "gsyn_max": {"value": [[0.1, 0.15]], "trainable": True},
        "pconn": {"value": [[1.0, 1.0]], "trainable": False},
        "e_r": {"value": 0.0, "trainable": False},
    },
)
```

### Состояние

```python
state_size = []  # пустой список, нет состояния
```

### ParameterSpec

```python
{
    "gsyn_max": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": ...,  # legacy-строка
        "units": "mS/cm^2",
    },
    "pconn": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": ...,  # legacy-строка
        "units": "dimensionless",
    },
    "e_r": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mV",
    },
}
```

---

## SecondOrderSynapse

**Файл**: `neuraltide/synapses/second_order.py`

Непластичный синапс с фильтром второго порядка (двойная экспонента)
между пресинаптической частотой разрядов и проводимостью.

### Уравнения

```
τ₁·τ₂·d²g_s/dt² + (τ₁ + τ₂)·dg_s/dt + g_s = ν_pre

I_syn = gsyn_max · g_s · (e_r − V_post)   (сумма по пресинаптическим)
g_syn = gsyn_max · g_s
```

где `ν_pre = pconn · pre_firing_rate / 1000` (частота в кГц).
Стационарное состояние: `g_s,eq = ν_pre`.
`forward()` — один шаг полу-неявного Эйлера этой ОДУ с шагом dt
(обновлённый `dg_s` используется для `g_s`), не аналитический пропагатор.

### Конструктор

```python
SecondOrderSynapse(
    n_pre: int,
    n_post: int,
    dt: float,
    params: dict,
    **kwargs
)
```

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `gsyn_max` | float/matrix | Максимальная проводимость | ед. V_post (см. «Единицы gsyn_max и e_r») |
| `tau1` | float/matrix | Первая постоянная времени | мс |
| `tau2` | float/matrix | Вторая постоянная времени | мс |
| `pconn` | matrix [n_pre, n_post] | Матрица соединений | безразмерный |
| `e_r` | float/matrix | Потенциал реверса | ед. V_post (см. «Единицы gsyn_max и e_r») |

**Пример**:
```python
syn = SecondOrderSynapse(
    n_pre=1,
    n_post=2,
    dt=0.5,
    params={
        "gsyn_max": {"value": [[0.1, 0.15]], "trainable": True},
        "tau1": {"value": 3.0, "trainable": True, "min": 0.1, "max": 20.0},
        "tau2": {"value": 10.0, "trainable": True, "min": 0.1, "max": 50.0},
        "pconn": {"value": [[1.0, 1.0]], "trainable": False},
        "e_r": {"value": 0.0, "trainable": False},
    },
)
```

### Состояние

```python
state_size = [
    tf.TensorShape([n_pre, n_post]),  # g_s
    tf.TensorShape([n_pre, n_post]),  # dg_s/dt
]
```

### ParameterSpec

```python
{
    "gsyn_max": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": ...,  # legacy-строка
        "units": "mS/cm^2",
    },
    "tau1": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": "MinMaxConstraint",
        "units": "ms",
    },
    "tau2": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": "MinMaxConstraint",
        "units": "ms",
    },
    "pconn": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": ...,  # legacy-строка
        "units": "dimensionless",
    },
    "e_r": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mV",
    },
}
```

---

## NMDASynapse

**Файл**: `neuraltide/synapses/nmda.py`

NMDA синапс с двойной экспонентой и магниевым блоком.

### Уравнения

```
# ОДУ (derivatives):
d(gnmda)/dt  = dgnmda
d(dgnmda)/dt = (s_input - gnmda - (tau1 + tau2)*dgnmda) / (tau1*tau2)

# Drive-терм: входная частота nu_pre в Гц, приведённая к кГц
# (та же семантика, что у derivatives):
s_input = pconn_nmda * nu_pre / 1000

# forward() — один шаг полу-неявного Эйлера этой ОДУ с шагом dt
# (обновлённый dgnmda используется для gnmda; не аналитический пропагатор):
dgnmda_new = dgnmda + dt*(s_input - gnmda - (tau1 + tau2)*dgnmda) / (tau1*tau2)
gnmda_new  = gnmda + dt * dgnmda_new

# Магниевый блок:
mg_block = 1 / (1 + Mgb * exp(-av*(post_v - v_ref)))

# Синаптический ток:
I_syn = gsyn_max_nmda * gnmda_new * mg_block * (e_r - post_v)
g_syn = gsyn_max_nmda * gnmda_new * mg_block
```

### Конструктор

```python
NMDASynapse(
    n_pre: int,
    n_post: int,
    dt: float,
    params: dict,
    shared_gsyn: bool = False,
    **kwargs
)
```

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `gsyn_max_nmda` | float/matrix | Максимальная проводимость NMDA | ед. V_post (см. «Единицы gsyn_max и e_r») |
| `tau1_nmda` | float/matrix | Время нарастания | мс |
| `tau2_nmda` | float/matrix | Время спада | мс |
| `Mgb` | float/matrix | Концентрация магния | мМ |
| `av_nmda` | float/matrix | Коэффициент блока | ед. v_mean (см. «Единицы gsyn_max и e_r») |
| `pconn_nmda` | matrix [n_pre, n_post] | Матрица соединений | безразмерный |
| `e_r_nmda` | float/matrix | Потенциал реверса NMDA | ед. V_post (см. «Единицы gsyn_max и e_r») |
| `v_ref` | float/matrix | Опорный потенциал для блока | ед. v_mean (см. «Единицы gsyn_max и e_r») |

При `shared_gsyn=True` параметр `gsyn_max_nmda` обязан быть скаляром и
хранится формы `(1, 1)` с broadcast на все пары; это удобно для единого
population-wide NMDA-закона. Итоговый current-словарь содержит `I_syn`,
`g_syn`, pre-block `g_nmda = Σ_pre(gsyn_max_nmda·gnmda)` и
`I_nmda_mean = I_syn`. Использование этих каналов в FP-дрейфе описано в
[PhysioLIFPopulation](populations.md#physiolifpopulation); готовый запуск —
[`example_syn_nmda.py`](../examples/example_syn_nmda.py).

**Пример**:
```python
syn_nmda = NMDASynapse(
    n_pre=1,
    n_post=2,
    dt=0.5,
    params={
        "gsyn_max_nmda": {"value": 0.15, "trainable": True},
        "tau1_nmda": {"value": 5.0, "trainable": False},
        "tau2_nmda": {"value": 150.0, "trainable": False},
        "Mgb": {"value": 1.0, "trainable": False},
        "av_nmda": {"value": 0.08, "trainable": False},
        "pconn_nmda": {"value": [[1.0, 1.0]], "trainable": False},
        "e_r_nmda": {"value": 0.0, "trainable": False},
        "v_ref": {"value": 0.0, "trainable": False},
    },
)
```

### Состояние

```python
state_size = [
    tf.TensorShape([n_pre, n_post]),  # gnmda
    tf.TensorShape([n_pre, n_post]),  # dgnmda
]
```

### ParameterSpec

```python
{
    "gsyn_max_nmda": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": ...,  # legacy-строка
        "units": "mS/cm^2",
    },
    "tau1_nmda": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "ms",
    },
    "tau2_nmda": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "ms",
    },
    "Mgb": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mM",
    },
    "av_nmda": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mV^-1",
    },
    "pconn_nmda": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": ...,  # legacy-строка
        "units": "dimensionless",
    },
    "e_r_nmda": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mV",
    },
    "v_ref": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mV",
    },
}
```

---

## TsodyksMarkramSynapse

**Файл**: `neuraltide/synapses/tsodyks_markram.py`

Синапс Цойдокса-Маркрама с кратковременной пластичностью (Short-Term Plasticity, STP).

### Уравнения (аналитическое решение)

```
a_  = A * exp(-dt/tau_d)
r_  = 1 + (R - 1 + tau_d/(tau_d - tau_r)*A) * exp(-dt/tau_r) - tau_d/(tau_d - tau_r)*A
u_  = U * exp(-dt/tau_f)
U_new = u_ + Uinc*(1 - u_)*FRpre_normed
released = U_new * r_ * FRpre_normed

R_new = r_ - released
A_new = a_ + released

I_syn = gsyn_max * A_new * (e_r - post_v)
g_syn = gsyn_max * A_new
```

где `FRpre_normed = pconn * dt * pre_firing_rate / 1000` — «вероятность
спайка за шаг».

### Две численные схемы

Для TsodyksMarkram существуют две внутренне согласованные, но разные
численные схемы:

1. **`forward()` (standalone-API)** — аналитические экспоненциальные
   пропагаторы между шагами (см. уравнения выше). Релиз считается через
   обновлённое значение `U_new` (тайминг hippocampome):
   `released = U_new * r_ * FRpre_normed`. Множитель
   `dt * pre_firing_rate / 1000` трактуется как вероятность спайка
   пресинаптического нейрона за шаг.
2. **Сетевой прогон** — ОДУ-форма `derivatives()`:
   `dA/dt = -A/tau_d + U*R*s`, `dU/dt = -U/tau_f + Uinc*(1-U)*s`,
   `dR/dt = (1 - R - A)/tau_r - U*R*s`, где
   `s = pconn * pre_firing_rate / 1000`; интегрируется выбранным
   интегратором (`integration_mode='split'` по умолчанию, либо
   `'network'`). Здесь релиз идёт через текущее `U` на каждом
   (под)шаге интегратора.

Обе схемы сходятся при `dt → 0`, но при больших `dt` расходятся на
`O(dt)` — это ожидаемо: это разные дискретизации одной и той же
непрерывной динамики. Сетевые траектории (`NetworkRNN`) используют
только схему 2; `forward()` — отдельный аналитический шаг для
прямого вызова (например, в тестах и standalone-сценариях).

### Переменные состояния

- `R` — доступный ресурс (0-1)
- `U` — вероятность использования (0-1)
- `A` — активность (текущая эффективность)

### Конструктор

```python
TsodyksMarkramSynapse(
    n_pre: int,
    n_post: int,
    dt: float,
    params: dict,
    **kwargs
)
```

### Параметры (params)

| Параметр | Тип | Описание | Единицы |
|----------|-----|-----------|---------|
| `gsyn_max` | float/matrix | Максимальная проводимость | ед. V_post (см. «Единицы gsyn_max и e_r») |
| `tau_f` | float/matrix | Время фасилитации | мс |
| `tau_d` | float/matrix | Время депрессии | мс |
| `tau_r` | float/matrix | Время восстановления | мс |
| `Uinc` | float/matrix | Инкремент использования | безразмерный |
| `pconn` | matrix [n_pre, n_post] | Матрица соединений | безразмерный |
| `e_r` | float/matrix | Потенциал реверса | ед. V_post (см. «Единицы gsyn_max и e_r») |

**Типичные значения**:
- Фасилитация: `tau_f > 0`, `tau_d ≈ tau_r`, `Uinc` мало
- Депрессия: `tau_d > tau_f`, `Uinc` высокое

**Пример** (депрессия):
```python
syn_stp = TsodyksMarkramSynapse(
    n_pre=1,
    n_post=2,
    dt=0.5,
    params={
        "gsyn_max": {"value": [[0.1, 0.1]], "trainable": True},
        "tau_f": {"value": 20.0, "trainable": True, "min": 6.0, "max": 240.0},
        "tau_d": {"value": 5.0, "trainable": True, "min": 2.0, "max": 15.0},
        "tau_r": {"value": 200.0, "trainable": True, "min": 91.0, "max": 1300.0},
        "Uinc": {"value": 0.2, "trainable": True, "min": 0.04, "max": 0.7},
        "pconn": {"value": [[1.0, 1.0]], "trainable": False},
        "e_r": {"value": 0.0, "trainable": False},
    },
)
```

### Состояние

```python
state_size = [
    tf.TensorShape([n_pre, n_post]),  # R (ресурс)
    tf.TensorShape([n_pre, n_post]),  # U (использование)
    tf.TensorShape([n_pre, n_post]),  # A (активность)
]
```

### Начальное состояние

```python
[R=1.0, U=0.0, A=0.0]  # полностью восстановленный синапс
```

### ParameterSpec

```python
{
    "gsyn_max": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": ...,  # legacy-строка
        "units": "mS/cm^2",
    },
    "tau_f": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": "MinMaxConstraint",
        "units": "ms",
    },
    "tau_d": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": "MinMaxConstraint",
        "units": "ms",
    },
    "tau_r": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": "MinMaxConstraint",
        "units": "ms",
    },
    "Uinc": {
        "shape": (n_pre, n_post),
        "trainable": ...,
        "constraint": "MinMaxConstraint",
        "units": "dimensionless",
    },
    "pconn": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": ...,  # legacy-строка
        "units": "dimensionless",
    },
    "e_r": {
        "shape": (n_pre, n_post),
        "trainable": False,
        "constraint": None,
        "units": "mV",
    },
}
```

---

## CompositeSynapse

**Файл**: `neuraltide/synapses/composite.py`

Композитный синапс, объединяющий несколько синаптических компонент.

### Концепция

Токи от компонент суммируются:
```
I_syn_total = sum(I_syn_i for i in components)
g_syn_total = sum(g_syn_i for i in components)
```

### Конструктор

```python
CompositeSynapse(
    n_pre: int,
    n_post: int,
    dt: float,
    components: List[Tuple[str, SynapseModel]],
    **kwargs
)
```

### Параметры

| Параметр | Тип | Описание |
|----------|-----|-----------|
| `components` | List[Tuple[str, SynapseModel]] | Список кортежей (name, SynapseModel) |

### Пример: NMDA + Tsodyks-Markram

```python
syn_static = StaticSynapse(n_pre=1, n_post=2, dt=0.5, params={...})

syn_nmda = NMDASynapse(n_pre=1, n_post=2, dt=0.5, params={...})

syn_stp = TsodyksMarkramSynapse(n_pre=1, n_post=2, dt=0.5, params={...})

composite = CompositeSynapse(
    n_pre=1,
    n_post=2,
    dt=0.5,
    components=[
        ("static", syn_static),
        ("nmda", syn_nmda),
        ("stp", syn_stp),
    ],
)
```

### Состояние

Объединяет состояния всех компонент:
```python
state_size = static.state_size + nmda.state_size + stp.state_size
```

### ParameterSpec

```python
{
    "static_gsyn_max": {...},
    "static_pconn": {...},
    "nmda_gsyn_max_nmda": {...},
    "nmda_tau1_nmda": {...},
    # ... и т.д.
    "stp_gsyn_max": {...},
    "stp_tau_f": {...},
}
```

---

## Синаптическая динамика в сети

В сетевом прогоне (`NetworkRNN`) синапсы обновляются не через `forward()`,
а через ОДУ-форму `derivatives()` выбранного интегратора. В режиме
`integration_mode='split'` (по умолчанию) на каждом временном шаге:

```python
# Для каждого синапса:
pre_rate = src_pop.get_firing_rate(src_state)  # [B, n_pre]
post_v = tgt_pop.observables(tgt_state)["v_mean"]  # [B, n_post]

new_syn_state, local_err = integrator.step_synapse(
    synapse, syn_state, pre_rate, post_v, dt
)

# Токи по уже обновлённым состояниям синапсов:
current_dict = synapse.compute_current(new_syn_state, pre_rate, post_v)

# Накопление токов к целевой популяции:
syn_I[tgt] += current_dict["I_syn"]
syn_g[tgt] += current_dict["g_syn"]
```

В режиме `'network'` интегратор получает согласованную правую часть всей
связанной сети (`_JointNetworkRHS`) через `step_network(...)`; токи и
производные вычисляются по состояниям на начало шага. Схема `forward()`
при этом не используется — она предназначена для standalone-вызовов
(см. «Две численные схемы» в разделе TsodyksMarkramSynapse).
