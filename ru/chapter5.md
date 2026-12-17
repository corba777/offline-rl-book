---
layout: default
title: "Глава 5: Неявное Q-обучение (IQL)"
lang: ru
en_url: /en/chapter5/
prev_chapter:
  url: /ru/chapter4/
  title: "Консервативное Q-обучение (CQL)"
next_chapter:
  url: /ru/chapter6/
  title: "Ограничение политики и Actor-Critic (TD3+BC, AWAC)"
permalink: "/offline-rl-book/ru/chapter5/"
---

# Глава 5: Неявное Q-обучение (IQL)

> *«Лучшее действие в вашем датасете, может, и не лучшее из возможных – но лучшее из тех, которым можно доверять. IQL учится его находить, не выходя за пределы данных.»*

---

## Что CQL сделал правильно – и в чём его слабость

CQL решил проблему ошибки экстраполяции, явно штрафуя Q-значения для OOD-действий. Это работает, но у метода есть тонкая уязвимость: **обновление политики всё равно требует сэмплирования действий из текущей политики** для вычисления Q-значений в функции потерь актора.

Эти действия политики сами могут быть OOD – особенно в начале обучения, когда политика ещё не сошлась. CQL корректно их занижает, но градиентный сигнал всё равно проходит через вычисления Q на OOD-действиях, что может дестабилизировать обучение.

**Implicit Q-Learning (IQL)** – Kostrikov et al., ICLR 2022 – идёт дальше: **никогда не запрашивать Q(s, a) для действий вне датасета**. Каждое обновление – Q, V и извлечение политики – использует только пары $(s, a)$ из данных.

Звучит невозможно. Как различить хорошие и плохие действия, если не сравнивать их? Ответ – экспектильная регрессия (expectile regression): асимметричная L2-регрессия, аналог квантильной.

---

## Ключевая идея

IQL вводит **функцию ценности состояния** $V(s)$ как промежуточный элемент. Главное наблюдение:

$$V(s) \approx \mathbb{E}_{\tau}\left[ Q(s, a) \right]_{\text{верхний экспектиль}}$$

Вместо того чтобы аппроксимировать $V(s) = \max_a Q(s, a)$ (что требует OOD-запросов), IQL подгоняет $V(s)$ к **верхнему $\tau$-экспектилю** значений $Q(s, a)$ по действиям из датасета. При $\tau > 0.5$ это смещает $V$ в сторону лучших действий в данных – не выходя за пределы датасета.

Трёхшаговый цикл обучения:

1. **V-обновление**: подогнать $V(s)$ к $\tau$-экспектилю $\min(Q_1, Q_2)(s, a)$ для датасетных $(s, a)$
2. **Q-обновление**: стандартный TD-бэкап, но с $V(s')$ вместо $\max_{a'} Q(s', a')$
3. **Извлечение политики**: взвешенное поведенческое клонирование – имитировать действия датасета с весами $\exp(\beta \cdot A(s,a))$, где $A = Q - V$

Нигде нет сэмплирования политики. Нигде нет OOD-запросов. Полностью in-sample.

---

## Формализация

### Экспектильная регрессия (expectile regression)

$\tau$-экспектиль распределения – это значение $m$, минимизирующее асимметричную квадратичную функцию потерь:

$$m^* = \arg\min_m \, \mathbb{E}\left[ L_\tau(X - m) \right]$$

где **экспектильная функция потерь** (expectile loss) – асимметричный L2:

$$L_\tau(u) = |\tau - \mathbf{1}[u < 0]| \cdot u^2 = \begin{cases} \tau \cdot u^2 & \text{если } u \geq 0 \\ (1-\tau) \cdot u^2 & \text{если } u < 0 \end{cases}$$

При $\tau = 0.5$: стандартный MSE, оценка стремится к среднему.
При $\tau \to 1.0$: оценка стремится к максимуму (для ограниченного распределения – к его существенному супремуму, наибольшему значению, имеющему положительную вероятность).
При $\tau = 0.7$ (значение IQL по умолчанию): оценка лежит между средним и максимумом – смещена к большим значениям.

Весь трюк: выбирая $\tau > 0.5$, мы делаем $V(s)$ аппроксимацией ценности действия **лучше среднего** в состоянии $s$ – используя только действия из датасета.

### Три функции потерь

**Функция потерь V** (экспектильная регрессия):

$$\mathcal{L}_V(\psi) = \mathbb{E}_{(s,a) \sim \mathcal{D}} \left[ L_\tau\!\left(\min(Q_{\theta_1}, Q_{\theta_2})(s,a) - V_\psi(s)\right) \right]$$

Нет следующих состояний, нет политики – только пары $(s, a)$ из датасета.

**Функция потерь Q** (TD с $V$ как ценностью следующего состояния):

$$\mathcal{L}_Q(\theta) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}} \left[ \left(r + \gamma V_{\psi}(s') - Q_\theta(s,a)\right)^2 \right]$$

$V_\psi$ – текущая V-сеть: отдельная целевая копия $V$ в IQL не нужна, целевые сети держат только для $Q$. Ключевое: $V_{\psi}(s')$ заменяет $\max_{a'} Q(s', a')$ полностью.

**Функция потерь политики** (Advantage-Weighted Regression):

$$\mathcal{L}_\pi(\phi) = \mathbb{E}_{(s,a) \sim \mathcal{D}} \left[ \exp\!\left(\beta \cdot \left(Q(s,a) - V(s)\right)\right) \cdot \| \pi_\phi(s) - a \|^2 \right]$$

где $A(s,a) = Q(s,a) - V(s)$ – **advantage** действия $a$ над baseline $V(s)$. При $\tau = 0.5$ этот baseline – средняя ценность залогированных действий в $s$; при $\tau > 0.5$ – верхний экспектиль их ценностей, так что положительный advantage получают только действия лучше большинства залогированных. Экспоненциальные веса усиливают хорошие действия и гасят плохие – фактически извлекая лучшие действия из данных.

### Почему это работает: связь с пессимизмом

IQL достигает неявного пессимизма через $V$. Поскольку $V(s)$ обучается только на действиях из датасета, она отражает ценность этих действий – не произвольных OOD-действий. Q-обновление использует $V(s')$ как цель, поэтому TD-бэкап никогда не экстраполирует на невиданные действия.

Зачем обучать отдельную $V$, а не брать экспектиль TD-цели $r + \gamma V(s')$ напрямую? Потому что эта цель смешивает два вида случайности: выбор действия и случайность следующего состояния. Экспектиль по целям был бы оптимистичен и в отношении удачных переходов, засчитывая в плюс действия, которые просто случайно привели в хорошее состояние. Если же подгонять $V(s)$ к экспектилю $Q(s, a)$ по действиям датасета, а $Q$ обновлять обычной TD-функцией потерь со среднеквадратичной ошибкой, оптимизм остаётся только по действиям и не добавляется по шуму переходов (Kostrikov et al., 2022).

Advantage $A(s,a) = Q(s,a) - V(s)$ измеряет, насколько действие $a$ лучше того, что поведенческая политика обычно делает в $s$. Высокий advantage – это «скрытые жемчужины» в данных: моменты, когда поведенческая политика случайно сделала что-то необычно хорошее.

---

## Реализация

> 📄 Полный код: [`iql.py`](https://github.com/corba777/offline-rl-book/blob/main/code/iql.py)

### Сети

IQL использует три сети: `ValueNetwork` (только состояние), `QNetwork` (состояние + действие) и `DeterministicPolicy`. Обратите внимание – IQL использует **детерминированную** политику. Стохастический актор из CQL не нужен, потому что извлечение политики делается через взвешенную регрессию, а не максимизацию энтропии:

```python
class ValueNetwork(nn.Module):
    """
    V(s) – state value function.
    IQL learns this via expectile regression, not Bellman backup.
    No action input – this is the key architectural difference from Q(s,a).
    """
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class QNetwork(nn.Module):
    """Q(s,a) – action-value function (double-Q as in CQL)."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),              nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], -1)).squeeze(-1)


class DeterministicPolicy(nn.Module):
    """
    Simple deterministic MLP policy: s -> a in [-1, 1].

    IQL extracts the policy via advantage-weighted regression (AWR):
    minimize E[exp(beta * A(s,a)) * ||pi(s) - a||^2] over dataset actions.
    No need for a stochastic policy – we weight dataset actions by their advantage.
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim), nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)

    def act(self, state: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return self.forward(state).cpu().numpy().squeeze()
```

### Экспектильная функция потерь (expectile loss)

Ключевой примитив – 7-строчная функция, заменяющая `max_a Q(s', a')`:

```python
def expectile_loss(pred: torch.Tensor, target: torch.Tensor,
                   tau: float) -> torch.Tensor:
    """
    Asymmetric L2 loss (expectile regression).

    For a scalar residual u = target - pred:
        L_tau(u) = |tau - 1(u < 0)| * u^2

    When u > 0 (pred < target, i.e., V underestimates Q):
        weight = tau          (e.g. 0.7 – penalize underestimation more)
    When u < 0 (pred > target, i.e., V overestimates Q):
        weight = 1 - tau      (e.g. 0.3 – penalize overestimation less)

    At tau=0.5 this is standard MSE.
    At tau->1.0 this approximates the maximum (V -> max Q).
    IQL uses tau in [0.5, 0.9] – asymmetric toward upper quantile.

    This is the entire magic of IQL: instead of max_a Q(s',a'),
    we fit V(s) to the upper expectile of Q(s, a_data).
    """
    u = target - pred
    weight = torch.where(u > 0,
                         torch.full_like(u, tau),
                         torch.full_like(u, 1.0 - tau))
    return (weight * u.pow(2)).mean()
```

При `tau=0.7`: недооценка штрафуется в 2.3× сильнее переоценки, смещая оценку вверх – к лучшим действиям в датасете.

### V-обновление

```python
def iql_value_loss(V: ValueNetwork,
                   Q1_tgt: QNetwork, Q2_tgt: QNetwork,
                   states: torch.Tensor,
                   actions: torch.Tensor,
                   tau: float = 0.7) -> Tuple[torch.Tensor, dict]:
    """
    V-network update via expectile regression.

    Target: min(Q1_tgt(s,a), Q2_tgt(s,a)) for dataset (s,a) pairs.
    V(s) is pushed toward the tau-expectile of this target.

    No next states, no policy sampling – fully in-sample.
    """
    with torch.no_grad():
        q_target = torch.min(Q1_tgt(states, actions), Q2_tgt(states, actions))

    v_pred = V(states)
    loss   = expectile_loss(v_pred, q_target, tau)

    return loss, {
        'v_loss':    loss.item(),
        'v_mean':    v_pred.mean().item(),
        'q_mean':    q_target.mean().item(),
        'v_q_gap':   (q_target - v_pred).mean().item(),
    }
```

Блок `torch.no_grad()` важен: градиенты текут только через `V`, не через таргетные Q-сети. Q-таргеты служат чисто как регрессионные цели.

### Q-обновление

```python
def iql_q_loss(Q: QNetwork,
               V: ValueNetwork,
               states: torch.Tensor, actions: torch.Tensor,
               rewards: torch.Tensor, next_states: torch.Tensor,
               dones: torch.Tensor,
               gamma: float = 0.99) -> Tuple[torch.Tensor, dict]:
    """
    Q-network update via standard TD backup – using live V(s') instead of max_a Q(s',a').

    TD target: r + gamma * V(s')
    """
    with torch.no_grad():
        v_next    = V(next_states)
        td_target = rewards + gamma * (1.0 - dones) * v_next

    q_pred = Q(states, actions)
    loss   = F.mse_loss(q_pred, td_target)

    return loss, {
        'q_loss':   loss.item(),
        'q_pred':   q_pred.mean().item(),
        'td_target': td_target.mean().item(),
    }
```

Сравните с Q-обновлением CQL: там `v_next` требовал `policy.sample(next_states)` и затем `Q_target(next_states, next_actions)`. Здесь – один прямой проход через живую `V`, без сэмплирования действий.

### Извлечение политики через AWR

```python
def iql_policy_loss(policy: DeterministicPolicy,
                    Q1: QNetwork, Q2: QNetwork,
                    V: ValueNetwork,
                    states: torch.Tensor,
                    actions: torch.Tensor,
                    beta: float = 3.0,
                    clip_exp: float = 100.0) -> Tuple[torch.Tensor, dict]:
    """
    Policy extraction via Advantage-Weighted Regression (AWR).

    Objective: minimize E_{(s,a)~D} [ exp(beta * A(s,a)) * ||pi(s) - a||^2 ]

    where A(s,a) = Q(s,a) - V(s) is the advantage of dataset action a.

    This is a weighted imitation loss:
    - actions with high advantage (better than average) get large weights
    - actions with negative advantage get weights near zero
    - beta controls how selective we are (higher = more selective)

    The exp weights are clipped to avoid numerical instability.
    No environment interaction, no OOD actions – pure in-sample regression.
    """
    with torch.no_grad():
        q_val = torch.min(Q1(states, actions), Q2(states, actions))
        v_val = V(states)
        adv   = q_val - v_val                                 # advantage
        # Reference IQL: min(exp(beta * A), clip_exp), written so it cannot overflow
        weights = torch.exp((beta * adv).clamp(max=np.log(clip_exp)))

    # Weighted MSE: push policy toward high-advantage dataset actions
    pi_pred = policy(states)
    loss    = (weights * F.mse_loss(pi_pred, actions, reduction='none').sum(-1)).mean()

    return loss, {
        'pi_loss':    loss.item(),
        'adv_mean':   adv.mean().item(),
        'adv_max':    adv.max().item(),
        'weight_max': weights.max().item(),
    }
```

Это веса эталонной реализации: $\exp(\beta A)$ с отсечением на 100 и без нормировки по батчу, так что вес перехода не зависит от того, что ещё попало в его батч. Отсечение показателя вместо самой экспоненты даёт то же значение и не может переполниться. Популярный «стабилизированный» вариант вычитает `adv.max()` перед экспонентой и делит на среднее по батчу; `iql.py` сохраняет его как `weighting='batch_normalized'`, но это уже другой алгоритм. После сдвига каждый вес не больше 1, поэтому отсечение не срабатывает; веса становятся относительными, и один и тот же переход в другом батче получает другой вес; а при большом $\beta(\max A - \min A)$ большинство весов обнуляется, и всё обновление несут несколько примеров. Код сообщает эффективный размер выборки $(\sum_i w_i)^2 / (n \sum_i w_i^2)$ как `ess`; если он падает до нескольких процентов, политика подгоняется под несколько переходов.

### Полный шаг обновления

Все три функции потерь по порядку:

```python
        v_loss, v_info = iql_value_loss(self.V, self.Q1_tgt, self.Q2_tgt, s, a, self.tau)
        self.v_opt.zero_grad()
        v_loss.backward()
        self.v_opt.step()
        info.update(v_info)

        # ── 2. Q update (TD with live V as next-state value) ──────────────
        # Q(s,a) ← r + gamma * V(s')
        q_loss1, q_info1 = iql_q_loss(self.Q1, self.V,
                                       s, a, r, s2, d, self.gamma)
        q_loss2, q_info2 = iql_q_loss(self.Q2, self.V,
                                       s, a, r, s2, d, self.gamma)
        self.q_opt.zero_grad()
        (q_loss1 + q_loss2).backward()
        nn.utils.clip_grad_norm_(list(self.Q1.parameters()) +
                                 list(self.Q2.parameters()), 1.0)
        self.q_opt.step()
        info['q_loss'] = (q_info1['q_loss'] + q_info2['q_loss']) / 2

        # ── 3. Policy update (advantage-weighted regression) ──────────────
        # pi ← argmin_pi E_D[ exp(beta * A(s,a)) * ||pi(s) - a||^2 ]
        pi_loss, pi_info = iql_policy_loss(
            self.policy, self.Q1, self.Q2, self.V, s, a, self.beta)
        self.pi_opt.zero_grad()
        pi_loss.backward()
        self.pi_opt.step()
        info.update(pi_info)

        # ── 4. Soft target updates (Q only) ───────────────────────────────
        for p, pt in zip(self.Q1.parameters(), self.Q1_tgt.parameters()):
            pt.data.mul_(1 - self.tau_target).add_(self.tau_target * p.data)
        for p, pt in zip(self.Q2.parameters(), self.Q2_tgt.parameters()):
            pt.data.mul_(1 - self.tau_target).add_(self.tau_target * p.data)

        return info
```

По статье IQL: value loss использует **таргетные** Q-сети (`Q1_tgt`, `Q2_tgt`), а Q-loss – **живую** `V` для bootstrap на $s'$.

---

## Что делает tau

Функция `show_expectile_intuition()` в `iql.py` демонстрирует это конкретно. Для состояния с 5 датасетными действиями, имеющими Q-значения $[-0.8, -0.3, 0.1, 0.4, 0.9]$:

```
tau=0.1   V = -0.47    намного ниже среднего
tau=0.3   V = -0.15    ниже среднего
tau=0.5   V =  0.06    среднее (стандартный MSE)
tau=0.7   V =  0.27    выше среднего  ← значение IQL по умолчанию
tau=0.9   V =  0.58    ближе к максимуму

Истинные Q-значения: [-0.8, -0.3, 0.1, 0.4, 0.9]   (среднее 0.06, медиана 0.10)
```

Экспектили – аналог квантилей для квадратичной функции потерь: при $\tau = 0.5$ получается среднее, а не медиана, а при $\tau \to 1$ оценка приближается к максимуму. При `tau=0.7` $V(s)$ лежит выше трёх из пяти действий датасета, но ниже двух лучших. Это значит, что $A(s,a) = Q(s,a) - V(s)$ положителен только для топ-действий – именно тех, которым политика должна подражать.

На рисунке показана вся кривая $V(\tau)$ для этих пяти значений (`code/chapter1_5_8_figures.py`). Она плавно поднимается от худшего действия датасета к лучшему, проходит через среднее при $\tau = 0.5$ и никогда не выходит за пределы значений, которые реально есть в данных. Поэтому IQL может быть оптимистичным, не запрашивая ни одного невиданного действия.

![Экспектиль пяти Q-значений датасета в зависимости от tau; отмечены среднее и значение IQL по умолчанию](../figures/ch5/expectiles.png)

---

## IQL vs CQL: ключевые различия

| | CQL | IQL |
|---|---|---|
| OOD-запросы | Штрафуются через logsumexp | Никогда не делаются |
| Q-обновление | TD с сэмплированием политики в $s'$ | TD с $V(s')$ – без сэмплирования |
| Обновление политики | Максимизация $Q(s, \pi(s))$ | Взвешенная регрессия на датасет |
| Тип политики | Стохастическая (Гауссова) | Детерминированная |
| Дополнительная сеть | Нет | $V(s)$ функция ценности |
| Ключевые гиперпараметры | $\alpha$ | $\tau$ (экспектиль) + $\beta$ (температура AWR) |
| Стабильность | Чувствителен к $\alpha$ | Обычно стабильнее |

Принципиальное различие: CQL пессимистичен **активно** и явно штрафует OOD-значения, IQL – **пассивно**: он просто никогда не спрашивает об OOD-значениях.

---

## Выбор гиперпараметров

**$\tau$ (экспектиль)**: управляет оптимизмом $V(s)$ относительно действий в датасете.

- `tau=0.5`: $V \approx$ среднее Q под поведенческой политикой. Это одношаговое улучшение политики – оценить $\pi_\beta$, затем перевзвесить её действия по advantage (Brandfonbrener et al., 2021), – и обычно оно всё же лучше BC, если advantage информативны
- `tau=0.7`: значение по умолчанию, хорошо для датасетов среднего качества
- `tau=0.9`: агрессивно; используйте, когда в датасете явно есть хорошие и плохие действия и политика должна заметно предпочитать хорошие
- `tau>0.95`: может вызвать нестабильность – $V$ приближается к $\max Q$, а такую цель трудно устойчиво подогнать

**$\beta$ (температура AWR)**: управляет избирательностью извлечения политики.

- `beta=0.1`: почти равномерные веса – политика ≈ BC
- `beta=3.0`: значение по умолчанию, умеренная избирательность
- `beta=10.0`: очень избирательно – политика имитирует только топ-действия в батче
- Большой $\beta$ может привести к переобучению на нескольких переходах

**Практическое правило**: если датасет высокого качества и плотный – используйте большие $\tau$ и $\beta$. Если шумный или разреженный – меньшие значения.

---

## Запуск сравнения

```bash
python code/iql.py            # полный прогон: 400 эпизодов, 100 эпох
python code/iql.py --quick    # быстрая проверка (smoke test)
```

Скрипт сначала печатает пример с экспектилями из предыдущего раздела, затем обучает BC и две конфигурации IQL на данных зашумлённого ПИД-регулятора и оценивает их на 20 эпизодах. Итоговая таблица одного прогона:

```
============================================================
Method                             Reward     T err     f err
------------------------------------------------------------
Clean PID (oracle)              -2.39±0.40         –         –
Noisy PID (behavior data)       -6.61±0.51         –         –
BC                              -2.38±0.40    0.0530    0.0255
IQL (τ=0.7, β=3.0)              -1.90±0.28    0.0361    0.0250
IQL (τ=0.9, β=5.0)              -1.89±0.27    0.0351    0.0248
============================================================

IQL vs BC: +0.48 reward
```

Инициализация сетей не зафиксирована seed'ом, поэтому последние знаки от запуска к запуску меняются; порядок методов – нет.

Таблица читается так. BC почти точно совпадает с чистым ПИД: шум в данных имеет нулевое среднее, и MSE-регрессия его усредняет – клонирование восстанавливает регулятор, который стоял за данными, со всеми его достоинствами и недостатками. IQL идёт дальше и обходит сам ПИД, не запросив ни одного действия вне данных. Шум поведенческой политики случайно давал и удачные действия; advantage-взвешивание выделяет именно их, и ошибка по температуре падает примерно на треть. Подпись «oracle» у чистого ПИД означает лишь «тот же регулятор без шума», а не оптимальную политику. Разница между $\tau = 0.7$ и $\tau = 0.9$ здесь меньше разброса между эпизодами: на плотном датасете с одним источником шума выбор $\tau$ почти не важен.

---

## Практические советы

**IQL чувствителен к нормализации наград.** Нормализуйте награды к нулевому среднему или диапазону $[0, 1]$. Advantage $A = Q - V$ вычисляется в том же масштабе, и `exp(beta * A)` в функции потерь политики взрывается при больших значениях.

**Мониторьте V-Q разрыв.** Логируйте `v_q_gap = E[Q(s,a) - V(s)]` по датасетным парам. При $\tau > 0.5$ значение $V(s)$ обычно **выше** среднего Q по действиям датасета в этом состоянии и ниже лучших действий, поэтому `v_q_gap` часто **слегка отрицателен**. Если становится сильно **положительным** – $V$ слишком низкая / слишком консервативна. Если очень отрицательный – $\tau$ может быть слишком высоким или $Q$ переоценена.

**Используйте таргетные Q-сети в value-обновлении.** Цель экспектильной регрессии строится из `Q1_tgt` и `Q2_tgt`, а не из живых Q-сетей того же шага – как в референсной реализации IQL.

**IQL быстрее сходится, чем CQL** на плотных датасетах – V-обновление очень стабильно (нет OOD-сэмплирования, нет logsumexp-аппроксимации). На разреженных датасетах они сравнимы.

**Для промышленных датасетов с длинными пропусками.** Если между залогированными переходами бывают большие временные разрывы, $\gamma$-дисконтированная TD-цель оценивается плохо. Сократите эффективный горизонт или возьмите $\gamma < 0.99$.

---

## Ограничения

**Не умеет целенаправленно превзойти лучшее действие, виденное в состоянии.** В каждом отдельном состоянии политика IQL подражает взвешенному набору действий датасета, и механизма найти там действие лучше у неё нет. Это не то же самое, что оставаться внутри данных: при обучении ценностей IQL не оценивает невиданные действия, но извлечённая политика не обязана оставаться в support датасета. Но между состояниями она умеет сшивать: Q обучается через TD, поэтому удачные фрагменты разных траекторий соединяются. Остаются две оговорки. Взвешенная MSE усредняет взвешенные действия, и если хороших действий несколько и они различаются, их среднее может оказаться действием, которого никто не выбирал, – то есть OOD-действием. CQL и модельные методы (глава 8) в принципе могут экстраполировать дальше – с соответствующим риском.

**Два гиперпараметра для настройки.** $\tau$ и $\beta$ взаимодействуют. Большее $\tau$ поднимает $V$ и, значит, уменьшает $A = Q - V$, так что положительный advantage сохраняют меньше действий; $\beta$ затем задаёт, насколько резко эти немногие предпочитаются. Настраивать эту пару труднее, чем единственный $\alpha$ в CQL.

**Детерминированная политика** может плохо работать, когда хорошие действия в состоянии мультимодальны. Одномодальная гауссиана этого не исправляет: её среднее – то же усреднение мод, а сэмплы расползаются по промежутку между ними (глава 13). Для мультимодального поведения нужен выразительный класс политик – смесь распределений или диффузионная политика.

---

## Итоги

| Свойство | IQL |
|---|---|
| Необходимые данные | $(s, a, r, s')$ с наградами |
| Ключевая идея | Экспектильная регрессия для $V(s)$; TD с $V(s')$; AWR-политика |
| OOD-запросы | Никогда при обучении ценностей; извлечённая политика всё же может выдать невиданное действие |
| Теоретическая основа | Неявный пессимизм через $V$, обученную на действиях датасета |
| Ключевые гиперпараметры | $\tau$ (экспектиль, 0.5–0.9) и $\beta$ (температура AWR) |
| По сравнению с CQL | Стабильнее; нет OOD-сэмплирования; детерминированная политика |
| Ограничение | Нет механизма найти действия лучше залогированных |

IQL – наиболее чистое решение задачи offline RL среди безмодельных методов: пессимизм в нём структурный, встроенный в архитектуру, а не добавленный алгоритмически. Это метод выбора, когда стабильность обучения важнее агрессивного улучшения над поведенческой политикой.

Глава 6 дополняет безмодельную картину со стороны политики – методами ограничения политики (TD3+BC, AWAC), а глава 7 вовсе отказывается от Bellman-бэкапа в Decision Transformers. Следующий шаг за пределами безмодельных методов: научиться моделировать мир и генерировать синтетические данные. Это позволяет рассуждать о переходах, которых нет в датасете – ценой ошибки модели. Об этом – в главе 8.

---

## Литература

- Kostrikov, I., Nair, A., & Levine, S. (2022). *Offline Reinforcement Learning with Implicit Q-Learning.* ICLR. [arXiv:2110.06169](https://arxiv.org/abs/2110.06169).
- Peng, X., Kumar, A., Zhang, G., & Levine, S. (2019). *Advantage-Weighted Regression: Simple and Scalable Off-Policy RL.* [arXiv:1910.00177](https://arxiv.org/abs/1910.00177). *(извлечение политики AWR)*
- Newey, W., & Powell, J. (1987). *Asymmetric Least Squares Estimation and Testing.* Econometrica. *(откуда пришла экспектильная регрессия)*
- Kumar, A. et al. (2020). *Conservative Q-Learning for Offline RL.* NeurIPS. [arXiv:2006.04779](https://arxiv.org/abs/2006.04779).
- Brandfonbrener, D., Whitney, W., Ranganath, R., & Bruna, J. (2021). *Offline RL Without Off-Policy Evaluation.* NeurIPS. [arXiv:2106.08909](https://arxiv.org/abs/2106.08909). *(одношаговое улучшение политики)*
- Levine, S. et al. (2020). *Offline Reinforcement Learning: Tutorial, Review, and Perspectives.* [arXiv:2005.01643](https://arxiv.org/abs/2005.01643).
