# CLAUDE.md

このファイルは Claude Code (claude.ai/code) がこのリポジトリで作業する際のガイダンスを提供します。

## プロジェクト概要

RuVector は高性能な自己学習型 Rust ネイティブベクトルデータベースです。`crates/` 配下に100以上のクレートを持つ Cargo ワークスペースで、HNSWインデックス、SIMD加速距離計算、グラフDB（Cypher）、ローカルLLM推論、SONA自己最適化学習、NAPI-RS / WASMバインディングを提供します。

**ワークスペースバージョン**: 2.0.6 · **Rust edition**: 2021 · **MSRV**: 1.77

## ビルド・テストコマンド

```bash
# === Rust（メイン） ===
cargo build --release          # ワークスペース全体ビルド
cargo test --workspace         # ワークスペース全テスト
cargo clippy --workspace -- -D warnings   # Lint
cargo fmt --all                # フォーマット

# 単一クレートのテスト
cargo test -p ruvector-core
cargo test -p ruvector-graph --all-features
cargo test --test graph_full_integration   # 統合テスト

# ベンチマーク
cargo bench -p ruvector-bench
cargo bench -p ruvector-graph

# === NAPI-RS Node バインディング ===
npm run build:node             # crates/ruvector-node
npm run build:graph-node       # crates/ruvector-graph-node

# === WASM ===
npm run build:wasm             # crates/ruvector-wasm
npm run build:graph-wasm       # crates/ruvector-graph-wasm（build.sh使用）

# === CLI ===
cargo run -p ruvector-cli -- <サブコマンド>   # create, insert, search, info, benchmark, export
cargo run -p ruvector-cli --bin ruvector-mcp # MCPサーバーモード
```

## クレートアーキテクチャ

全ソースコードは `crates/` 配下にあります。トップレベルの `src/` ディレクトリは存在しません。

### コア層
| クレート | 役割 |
|---------|------|
| `ruvector-core` | ベクトル格納、HNSWインデックス、SIMD距離計算、量子化、AgenticDB。他の全てが依存する基盤。 |
| `ruvector-graph` | Cypherパーサー/エグゼキューター付きプロパティグラフDB、ACIDトランザクション、ハイパーエッジ、ベクトル-グラフ混合検索。 |
| `ruvector-cli` | CLIバイナリ（`create`, `insert`, `search`, `info`, `benchmark`, `export`）+ MCPサーバーバイナリ。 |
| `ruvector-server` | HTTP/REST APIサーバー。 |

### 自己学習・AI
| クレート | 役割 |
|---------|------|
| `sona` | SONAエンジン — LoRA微調整、EWC++記憶保護、ReasoningBank、軌跡追跡。 |
| `ruvector-gnn` | 検索品質を時間と共に改善するグラフニューラルネットワーク層。 |
| `ruvector-attention` | 46種のAttention機構（Flash、線形、グラフ、双曲、mincut-gated）。 |
| `ruvllm` / `ruvllm-cli` / `ruvllm-wasm` | ローカルLLM推論 — Metal/CUDA/WebGPU上のGGUFモデル。 |
| `ruvector-router-core` | FastGRNNニューラル推論によるセマンティックリクエストルーティング。 |
| `ruvector-domain-expansion` | ドメイン間転移学習。 |

### 分散システム
| クレート | 役割 |
|---------|------|
| `ruvector-raft` | Raft合意（リーダー選出、ログ複製）。 |
| `ruvector-replication` | ベクトルクロックによるマルチマスタレプリケーション。 |
| `ruvector-cluster` | コンシステントハッシュによる水平スケーリング。 |
| `ruvector-delta-consensus` | CRDTによる振る舞い変更追跡。 |

### 特殊機能
| クレート | 役割 |
|---------|------|
| `ruvector-postgres` | PostgreSQL拡張（230以上のSQL関数）。 |
| `ruvector-solver` | 劣線形 O(log n) ソルバー — PageRank、スペクトル法。 |
| `ruvector-sparsifier` | スペクトルグラフスパース化。 |
| `ruQu` / `ruqu-*` | 量子コヒーレンスとエラー訂正。 |
| `ruvix/` | RuVix認知カーネル（ベアメタルAArch64、ケイパビリティシステム）。 |
| `rvAgent/` | AIエージェントフレームワーク（バックエンド、ミドルウェア、ツール、MCP/ACP）。 |
| `cognitum-gate-*` | Cognitumチップゲートカーネル / TileZero。 |

### バインディングパターン（core → node + wasm）

多くのクレートはトリプルパターンに従います:
- `ruvector-X` — 純粋Rustコア
- `ruvector-X-node` — Node.js向けNAPI-RSバインディング
- `ruvector-X-wasm` — ブラウザ向けwasm-bindgenバインディング

NAPI-RSプリビルトバイナリはプラットフォームごとに `npm/packages/` に配置。npmワークスペースルートは `package.json` で、ワークスペース: `crates/ruvector-node`, `crates/ruvector-wasm`, `crates/ruvector-graph-node`, `crates/ruvector-graph-wasm`。

## フィーチャーフラグ（ruvector-core）

```
default = ["simd", "storage", "hnsw", "api-embeddings", "parallel"]
simd           — SimSIMD加速（WASM不可）
parallel       — rayon/crossbeam並列処理（WASM不可）
storage        — redb/memmap2ファイルベース永続化（WASM不可）
hnsw           — hnsw_rsによるHNSWインデックス（mmap依存のためWASM不可）
memory-only    — WASMターゲット用の純粋インメモリ
api-embeddings — reqwestベースのAPIエンベディング（WASM不可）
onnx-embeddings — ort + tokenizersによるローカルONNX推論
```

WASMクレートは `simd`, `parallel`, `storage`, `hnsw` を無効化し、`memory-only` を有効化します。

## 重要な依存関係パッチ

`hnsw_rs` はWASMの getrandom 互換性のために、rand 0.9 の代わりに rand 0.8 を使うようローカルパッチ（`patches/hnsw_rs`）されています。このパッチを確認せずに rand をアップグレードしないでください。

## ファイル構成

- `crates/` — 全Rustソースコード（100以上のクレート）
- `tests/` — ワークスペースレベル統合テスト
- `examples/` — サンプルアプリケーション（DNA、refrag-pipeline、scipix、robotics等）
- `benches/` / `benchmarks/` — ベンチマークスイート
- `scripts/` — ビルド、デプロイ、パブリッシュ、学習スクリプト
- `npm/` — NAPI-RSプリビルトバイナリとnpmパブリッシュ基盤
- `ui/` — UIコンポーネント（ruvocal）
- `docs/` — ドキュメント
- `patches/` — 依存関係パッチ（hnsw_rs）

## 行動ルール

- 要求されたことだけを行う。それ以上でもそれ以下でもない
- 絶対に必要な場合を除き、ファイルを作成しない
- 新規作成よりも既存ファイルの編集を常に優先する
- 明示的に要求されない限り、ドキュメントファイルを自発的に作成しない
- 作業ファイル、テキスト/md、テストをルートフォルダに保存しない
- ファイルを編集する前に必ず読む
- シークレット、認証情報、.envファイルをコミットしない
- コード変更後は必ずテストを実行する
- コミット前に必ずビルド成功を確認する
- ファイルは500行以内に保つ

## 並行処理: 1メッセージ = 全関連操作

- 全てのファイル読み書き/編集を1つのメッセージにまとめる
- 全てのBashコマンドを1つのメッセージにまとめる
- 全てのエージェント起動を1つのメッセージにまとめて並列実行する
- エージェント起動後は停止する — ステータスをポーリングせず、結果を待つ
