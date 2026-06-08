# DQN（Deep Q-Network）解説書
## CartPole問題を題材に

---

## 1. 概要

このノートブック（`5_3and5_4_DQN.ipynb`）は、**CartPole問題**をDQNで解く実装です。

**CartPole問題とは**: 台車の上に立てた棒を倒さず、できるだけ長く立て続けるタスク。
エージェントは毎ステップ「左に押す / 右に押す」の2択を選び続ける。

**使用環境・ライブラリ**:
- OpenAI Gym（`CartPole-v0`）
- PyTorch（ニューラルネット構築・学習）

**主な定数**:

| 定数 | 値 | 意味 |
|---|---|---|
| `GAMMA` | 0.99 | 時間割引率 |
| `MAX_STEPS` | 200 | 1エピソードの最大ステップ数 |
| `NUM_EPISODES` | 500 | 最大エピソード数 |
| `BATCH_SIZE` | 32 | ミニバッチサイズ |
| `CAPACITY` | 10,000 | 経験バッファの最大容量 |

---

## 2. 全体構成

クラス構成は以下の階層になっています。

```
Environment（環境）
    └── Agent（エージェント = 台車）
            └── Brain（頭脳 = DQN本体）
                    └── ReplayMemory（経験バッファ）
```

各クラスの責務:

| クラス | 役割 |
|---|---|
| `Environment` | Gymとのやり取り、学習ループの管理、報酬の設計 |
| `Agent` | Brainへの薄いラッパー。行動・記憶・Q値更新を橋渡し |
| `Brain` | DQNの中核。NNの構築・Experience Replay・ε-greedy探索 |
| `ReplayMemory` | 経験 `(s, a, s', r)` の循環バッファ |

---

## 3. Transition（経験の単位）

1ステップの経験を `namedtuple` でまとめて扱います。

```python
from collections import namedtuple

Transition = namedtuple(
    'Transition', ('state', 'action', 'next_state', 'reward'))
```

フィールド名でアクセスできるため可読性が高い。

```python
# 使用例
t = Transition(state, action, next_state, reward)
t.state   # 状態
t.action  # 行動
```

---

## 4. 学習ループ（Environment.run）

```python
for episode in range(NUM_EPISODES):
    observation = self.env.reset()           # 環境をリセット
    state = torch.from_numpy(observation).type(torch.FloatTensor)
    state = torch.unsqueeze(state, 0)        # shape: (4,) → (1, 4)

    for step in range(MAX_STEPS):
        action = self.agent.get_action(state, episode)   # 行動を選択
        observation_next, _, done, _ = self.env.step(action.item())

        # 報酬の設計
        if done:
            state_next = None
            if step < 195:
                reward = torch.FloatTensor([-1.0])   # 途中で倒れた → 罰則
                complete_episodes = 0
            else:
                reward = torch.FloatTensor([1.0])    # 200step立ち続けた → 成功
                complete_episodes += 1
        else:
            reward = torch.FloatTensor([0.0])        # 普通のstep → 報酬なし
            state_next = torch.unsqueeze(
                torch.from_numpy(observation_next).type(torch.FloatTensor), 0)

        self.agent.memorize(state, action, state_next, reward)  # 経験を記憶
        self.agent.update_q_function()                          # Q関数を更新
        state = state_next
        if done:
            break

    if complete_episodes >= 10:   # 10連続成功で終了
        print('10回連続成功')
        episode_final = True
```

**報酬設計のポイント**:

| 状況 | 報酬 |
|---|---|
| 途中で棒が倒れた（step < 195） | **-1.0**（悪い行動への罰則） |
| 200step立ち続けた | **+1.0**（目標達成） |
| 通常のステップ | **0.0** |

---

## 5. コア技術 1 — ニューラルネットによるQ関数近似

### 背景

古典的Q学習では Q値をテーブル（状態×行動の表）で管理する。
CartPoleの状態は4つの連続値（位置・速度・角度・角速度）であり、取りうる組み合わせは無限大のため、テーブルでは管理できない。
DQNでは **ニューラルネットでQ関数を近似** することでこの問題を解決する。

### ネットワーク構造

```python
self.model = nn.Sequential()
self.model.add_module('fc1', nn.Linear(num_states, 32))  # 4 → 32
self.model.add_module('relu1', nn.ReLU())
self.model.add_module('fc2', nn.Linear(32, 32))          # 32 → 32
self.model.add_module('relu2', nn.ReLU())
self.model.add_module('fc3', nn.Linear(32, num_actions)) # 32 → 2
```

```
入力層          中間層1         中間層2         出力層
[位置]          [×32]           [×32]           Q(s, 左)
[速度]    →     ReLU      →     ReLU      →
[角度]                                          Q(s, 右)
[角速度]
 4次元           32次元          32次元          2次元
```

- **入力**: CartPoleの状態4次元
- **出力**: 各行動（左/右）に対するQ値2次元
- ネットワークに状態を入力すると、両行動のQ値が同時に得られる

### 最適化設定

```python
self.optimizer = optim.Adam(self.model.parameters(), lr=0.0001)
```

---

## 6. コア技術 2 — Experience Replay（経験再生）

### 背景

連続したステップのデータは時系列相関が強く、そのまま順番に学習するとNNが偏った方向に更新されて学習が不安定になる。
**過去の経験をバッファに蓄積し、ランダムにサンプリングして学習する**ことで相関を壊し、安定した学習を実現する。

### ReplayMemory — 経験バッファ

```python
class ReplayMemory:
    def __init__(self, CAPACITY):
        self.capacity = CAPACITY  # 最大10,000件
        self.memory = []
        self.index = 0

    def push(self, state, action, state_next, reward):
        if len(self.memory) < self.capacity:
            self.memory.append(None)
        # 満杯になったら古いものをインデックス0から上書き（循環バッファ）
        self.memory[self.index] = Transition(state, action, state_next, reward)
        self.index = (self.index + 1) % self.capacity

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)  # ランダムにbatch_size件取り出す
```

### Brain.replay() — 学習の全ステップ

#### ステップ1: メモリが十分溜まるまで何もしない

```python
if len(self.memory) < BATCH_SIZE:
    return  # 32件未満なら学習しない
```

#### ステップ2: ミニバッチの作成

```python
transitions = self.memory.sample(BATCH_SIZE)  # 32件をランダムサンプル

# zip(*transitions) で転置: [(s1,a1,r1), (s2,a2,r2), ...] → [(s1,s2,...), (a1,a2,...), ...]
batch = Transition(*zip(*transitions))

state_batch  = torch.cat(batch.state)       # shape: [32, 4]
action_batch = torch.cat(batch.action)      # shape: [32, 1]
reward_batch = torch.cat(batch.reward)      # shape: [32]
non_final_next_states = torch.cat(
    [s for s in batch.next_state if s is not None])  # 終了状態(None)を除外
```

#### ステップ3: 現在のネットワークが出力するQ値 Q(s, a) を計算

```python
self.model.eval()  # 推論モード

# model(state_batch) → shape [32, 2]（左右それぞれのQ値）
# gather(1, action_batch) → 実際に選んだ行動のQ値だけ抽出 → shape [32, 1]
state_action_values = self.model(state_batch).gather(1, action_batch)
```

`gather` の動作イメージ:
```
model出力:    [[0.3, 0.7],   action_batch:  [[1],    → 抽出結果: [[0.7],
              [0.6, 0.2],                    [0],                  [0.6],
              [0.1, 0.9]]                    [1]]                  [0.9]]
               左   右         選んだ行動
```

#### ステップ4: 目標Q値（教師信号）を計算

```python
# 終了状態（done）の次状態はNoneなのでマスクで識別
non_final_mask = torch.ByteTensor(
    tuple(map(lambda s: s is not None, batch.next_state)))

next_state_values = torch.zeros(BATCH_SIZE)  # まず全部0で初期化

# 終了していない状態についてのみ max Q(s', a') を計算
next_state_values[non_final_mask] = \
    self.model(non_final_next_states).max(1)[0].detach()
# .max(1)[0] → 行動方向(dim=1)で最大のQ値を取得
# .detach()  → この値は教師信号なので勾配計算から切り離す

# ベルマン方程式: Q(s, a) ← r + γ * max_a' Q(s', a')
expected_state_action_values = reward_batch + GAMMA * next_state_values
```

#### ステップ5: 損失計算とパラメータ更新

```python
self.model.train()  # 訓練モード

# Huber損失（smooth_l1_loss）
# 誤差が小さい → L2損失（滑らか）、誤差が大きい → L1損失（外れ値に頑健）
loss = F.smooth_l1_loss(state_action_values,
                        expected_state_action_values.unsqueeze(1))
# unsqueeze(1): shape [32] → [32, 1] に変換して次元を合わせる

self.optimizer.zero_grad()  # 勾配をリセット
loss.backward()             # バックプロパゲーション
self.optimizer.step()       # パラメータ更新
```

### ベルマン方程式のイメージ

```
現在の状態 s で行動 a を選んだとき...

目標Q値 = r + γ * max Q(s', a')
          │       │    └── 次の状態s'で取れる最大Q値
          │       └── 割引率（0.99）: 将来の報酬を少し割り引く
          └── 即時報酬
```

---

## 7. コア技術 3 — ε-greedy法（探索と活用のトレードオフ）

### 背景

学習初期にNNの出力だけに従うと、たまたま得た偏った経験しか学習できない（**局所最適**）。
ランダム行動（探索）を混ぜることで多様な経験を積み、徐々にNNに従う（活用）割合を増やしていく。

### コード

```python
def decide_action(self, state, episode):
    epsilon = 0.5 * (1 / (episode + 1))
    # episode=0   → ε=0.500（50%ランダム）
    # episode=9   → ε=0.050（5%ランダム）
    # episode=49  → ε=0.010（1%ランダム）
    # episode=499 → ε=0.001（0.1%ランダム）

    if epsilon <= np.random.uniform(0, 1):
        # 【活用】ネットワークのQ値が最大の行動を選ぶ
        self.model.eval()
        with torch.no_grad():
            action = self.model(state).max(1)[1].view(1, 1)
            # .max(1)[1] → Q値が最大の行動のインデックス
            # .view(1, 1) → shape (1,) → (1, 1) に変換
    else:
        # 【探索】ランダムに行動
        action = torch.LongTensor([[random.randrange(self.num_actions)]])

    return action
```

### εの減衰イメージ

```
episode:     0      9     49     99    499
epsilon:   0.500  0.050  0.010  0.005  0.001

[探索多い] ──────────────────────────── [活用多い]
  初期は知らない状態を広く探索
                      徐々に学習済みNNの判断を信頼
```

---

## 8. 3つのコアの相互関係

```
【毎ステップの流れ】

  状態 s を観測
       │
       ▼
 decide_action()          ← ε-greedy: εの確率でランダム、残りはNNで選択
       │
       ▼ 行動 a
  Gymに行動を渡す
       │
       ▼ (s, a, s', r) を取得
   push()                 ← ReplayMemoryに経験を蓄積（最大10,000件）
       │
       ▼
   replay()
    ├─ sample()           ← 32件をランダムサンプル（時系列相関を壊す）
    ├─ model(s).gather(a) ← 現在のQ値 Q(s, a) を計算
    ├─ r + γ*max Q(s', a')← ベルマン方程式で教師信号を計算
    └─ Huber損失 → backprop → NNのパラメータを更新
```

---

## 9. 実行結果と学習の進捗

実際の出力より、学習の推移を確認できます。

| エピソード | 平均ステップ数 | 状況 |
|---|---|---|
| 0〜10 | 約10 step | ほぼランダム行動 |
| 12 | 16.7 | 少しずつ改善 |
| 63 | 69.7 | 初の200step達成 |
| 70 | 119.2 | 長く立てるように |
| 83〜92 | 131〜200 | 200step連続達成が続く |
| **92** | **200.0** | **10連続成功 → 学習完了** |

約93エピソードで収束。DQNが効率よく機能していることがわかります。

---

## 10. まとめ

DQNは以下の3技術を組み合わせることで、単純なQ学習では扱えなかった**連続状態空間の問題を安定して学習**します。

| コア技術 | 解決する問題 | 実装箇所 |
|---|---|---|
| **NNによるQ関数近似** | 連続状態空間のQ値を扱えない | `Brain.__init__()` |
| **Experience Replay** | 時系列相関による学習の不安定化 | `ReplayMemory`, `Brain.replay()` |
| **ε-greedy法** | 局所最適への収束（探索不足） | `Brain.decide_action()` |
