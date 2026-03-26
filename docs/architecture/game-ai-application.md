# RuVector 自己学習エンジンのゲームAI応用

SONA（LoRA + EWC++）と GNN の設計はゲームAIと非常に相性が良い。本ドキュメントではその応用方法を整理する。

## ベクトルDB → ゲームAI への対応表

| ベクトルDB での用途 | ゲームAI での用途 |
|-------------------|-----------------|
| 検索クエリ | NPCの状況認識（周囲の状態ベクトル） |
| 検索結果 | 選択した行動 |
| 品質スコア (0.0〜1.0) | 報酬 / 行動の成功度 |
| Trajectory記録 | 行動ログ（移動→攻撃→回避→結果） |
| MicroLoRA (< 1ms) | フレーム内でリアルタイム適応 |
| EWC++ (忘却防止) | 複数スキルの同時保持 |
| GNN (グラフ学習) | NavMesh / 社会関係グラフの最適化 |
| Replay Buffer | 経験再生で戦略改善 |

---

## ユースケース

### 1. 適応型NPC — MicroLoRA

プレイヤーの行動パターンを検知し、NPCがリアルタイムで対応を変える。

```
プレイヤーが「常に右から攻撃する」パターンを持つ
        │
        ▼
  Trajectory記録: [右回避成功, 右回避成功, 右回避失敗, ...]
        │
        ▼
  MicroLoRA (< 1ms): NPCの行動選択ベクトルを即座に補正
        → 左ガードの重みを上げる
```

60fps = 16.6ms/frame なので、1ms以下の適応はフレームバジェット内に余裕で収まる。

```rust
// ゲームループ内での使用イメージ
let state = npc.observe_surroundings(); // 状態ベクトル
let mut action_weights = vec![0.0f32; ACTION_DIM];
engine.apply_micro_lora(&state, &mut action_weights);
let action = select_action(&action_weights);

// 行動実行後に品質を記録
let reward = evaluate_outcome(&action);
engine.end_trajectory(builder, reward);
```

### 2. マルチタスクNPC — EWC++

1つのニューラルネットで複数の行動パターンを破壊なく蓄積する。

```
タスクA: パトロール行動を学習 → 最適な巡回ルートを覚えた
タスクB: 戦闘行動を学習       → 攻撃パターンを覚えた
タスクC: 社交行動を学習       → 会話の選択を覚えた

EWC++なし → 戦闘を学ぶとパトロールを忘れる（catastrophic forgetting）
EWC++あり → 全スキルを同時に保持できる
```

従来のゲームAIでは行動ごとに別のBehavior Treeノードをハードコーディングするが、EWC++なら1つのネットワークで複数行動パターンを管理できる。

```rust
// タスク切り替え時
ewc.set_optimal_weights(&current_weights);
ewc.start_new_task(); // 現在の重みを保護対象に登録

// 新タスクの学習時、過去タスクの知識を保護
let penalty = ewc.regularization_loss(&new_weights);
// penalty が大きい → 過去の重要な重みを壊そうとしている → 学習を抑制
```

### 3. NPC記憶ストリーム — ベクトル検索 + GNN

Generative Agents（Park et al., 2023）のアプローチをRuVectorで実装する。

```
NPC「田中」の記憶: ベクトルDBに格納
  │
  ├─ 「プレイヤーが花をくれた」  (importance: 8)
  ├─ 「雨が降っている」          (importance: 2)
  └─ 「昨日店で盗みを見た」      (importance: 9)

状況: プレイヤーが話しかけてきた
  → ベクトル検索で関連記憶を想起
  → GNNが記憶間の関係グラフから重要な文脈を強化
  → SONAが過去の会話品質から応答パターンを適応
```

```rust
// 記憶の保存
let memory = VectorEntry {
    id: Some("mem_001".into()),
    vector: embed("プレイヤーが花をくれた"),
    metadata: Some(hashmap! {
        "type" => "observation",
        "importance" => 8,
        "timestamp" => game_time,
    }),
};
db.insert(memory)?;

// 状況に応じた記憶の想起
let context = embed("プレイヤーと会話する場面");
let memories = db.search(SearchQuery {
    vector: context,
    k: 5,
    filter: None,
    ef_search: Some(100),
})?;
```

### 4. NavMesh最適化 — GNN

HNSWのグラフ構造をNavMeshに置き換え、GNNでノードembeddingを改善する。

```
NavMeshのノード = HNSWのノード
ノード間のエッジ = 移動経路

GNNが学習:
  - よく使われる経路のembeddingを強化
  - プレイヤーが待ち伏せするエリアを認識
  - 時間帯ごとの最適ルートを学習
```

### 5. 動的難易度調整

プレイヤーのスキル軌跡を追跡し、難易度をリアルタイムで調整する。

```
Trajectory: [クリア(0.9), クリア(0.95), 失敗(0.2), 失敗(0.3)]
                                          ↑
                              難易度が急に上がりすぎた

SONA Background Loop:
  → パターン抽出: 「急激な難易度上昇で離脱リスク」
  → BaseLoRA更新: 難易度曲線を滑らかに補正
```

---

## 実装の現実性

| 項目 | 難易度 | 理由 |
|------|--------|------|
| MicroLoRA適応 | **低** | そのまま使える。状態ベクトル→行動ベクトルの変換に差し替えるだけ |
| Trajectory記録 | **低** | `begin_trajectory` → `add_step` → `end_trajectory` のAPIがそのまま使える |
| EWC++マルチタスク | **低** | タスク切り替え時に `start_new_task()` を呼ぶだけ |
| GNN on NavMesh | **中** | HNSWグラフ→NavMeshグラフへの入力アダプターが必要 |
| リアルタイム推論 | **低** | < 1ms は既に達成済み。ゲームのフレームバジェット内 |
| WASM対応（WebGL） | **中** | `memory-only` フィーチャーで動くが、GNNのWASM対応は追加作業が必要 |

## フレームバジェット

```
60fps = 16.6ms/frame の内訳例:

  描画:           8.0ms
  物理:           3.0ms
  AI（従来BT）:   2.0ms
  ─────────────────────
  残り:           3.6ms ← MicroLoRA (< 1ms) は余裕で収まる
```

## 従来手法との比較

| 手法 | リアルタイム適応 | 複数行動の学習 | 忘却防止 | 実装コスト |
|------|:---:|:---:|:---:|:---:|
| Behavior Tree | 不可（静的） | 手動分岐 | 不要（ルールベース） | 低 |
| 強化学習（DQN等） | 遅い（学習に時間） | 困難 | なし | 高 |
| SONA + EWC++ | **< 1ms** | **自動** | **EWC++で保護** | 中 |

## まとめ

SONAの2ループ構造（即時適応 + バックグラウンド学習）とEWC++の忘却防止は、ゲームAIの「リアルタイム性」と「複数行動の同時学習」という2大課題に対応する。既存のAPIをほぼそのまま使ってプロトタイプが構築可能。
