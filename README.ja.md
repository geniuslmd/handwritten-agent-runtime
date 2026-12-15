# handwritten-agent-runtime

[English README](README.md)

Python で書いた最小限のエージェントランタイムです。**エージェント
フレームワークもサードパーティ依存も使っていません**。「手書き」とは
文字どおりの意味で、ループ、ツールレジストリ、MCP クライアント、
チェックポイント、評価ハーネス、モデルアダプタを、このパッケージの中で
モデル API（HTTP + JSON）と MCP のワイヤプロトコルに対して直接、
標準ライブラリだけで実装しています。

学習とポートフォリオのためのプロジェクトであり、本番用フレームワークでは
ありません。主張は検証できることを目指しています。裏づけとなるテストと
制約を添えた詳細は [`docs/`](docs/)（英語）にあります。

## なぜ手で書くのか

既製のエージェント API は変化が速いものです。たとえば LangGraph の
`create_react_agent(messages_modifier=...)` は現行リリースでは動きません。
便利な抽象化は、追従のコストを利用者に負わせます。そこで核となるループを
ここに全部書き出し、すべての振る舞いを読んでテストできるようにしました。

## クイックスタート

<!-- quickstart -->
```python
from handwritten_agent_runtime import Agent, ScriptedModel, ToolRegistry

registry = ToolRegistry()

@registry.tool(read_only=True)
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

# A scripted stand-in for a model; use OllamaModel() for a live one.
model = ScriptedModel([
    {"tool_calls": [{"name": "add", "arguments": {"a": 19, "b": 23}}]},
    "19 + 23 = 42.",
])
result = Agent(model=model, registry=registry).run("What is 19 + 23?")
print(result.answer)  # 19 + 23 = 42.
print(result.stop_reason)  # final_answer
```

モデルは `add(19, 23)` を要求するだけで、ランタイムが引数を検証し、
関数を実行し、結果をモデルに返します。
`tests/test_readme_quickstart.py` が両方の README からこのブロックを
実行します（コードは英語版と同一です）。

## インストールと実行

```bash
python -m venv .venv && .venv/bin/pip install ".[dev]"

.venv/bin/handwritten-agent                    # スクリプトデモ。トレースを表示
.venv/bin/handwritten-agent --ollama "What is 12 * (3 + 4)?"   # ローカルの Ollama モデル
.venv/bin/python -m pytest -q                  # テスト（ネットワーク・LLM 不要）
.venv/bin/ruff check . && .venv/bin/mypy       # リントと型検査（CI と同じ）
.venv/bin/handwritten-agent-eval --baseline    # ライブ評価、タスクごとに 10 回（Ollama が必要）
.venv/bin/python examples/file_research.py     # ジェイル付きファイル調査の例（スクリプト）
TRAVEL_MCP_PROJECT_DIR=/path/to/langgraph-mcp-travel-agent \
  .venv/bin/python examples/travel_agent.py    # 別プロジェクトの MCP サーバー（Ollama が必要）
```

`TRAVEL_MCP_PROJECT_DIR` は、自身の `.venv` を持つ別プロジェクト
langgraph-mcp-travel-agent のチェックアウトです。Python 3.11 以上。
CI は 3.11〜3.13 で ruff、mypy、テストを実行し、続けてスクリプト化
された再生カセットに対して評価ゲートを実行します。

## できること

| 部品 | 要点 | 詳細 |
|---|---|---|
| ループ | ReAct ループ。型ヒントからツールを作り引数を検証。ツールの失敗はすべてエラーメッセージになる。どの実行も `stop_reason` を持つ。`RunOptions` | [runtime](docs/runtime.md) |
| ツール呼び出し | 既定で並列になるのは `read_only` のツールだけ。正直なタイムアウト（スレッドは止められないのでモデルにそう伝え、見捨てた書き込みが動いている間は新しい書き込みを拒否する） | [runtime](docs/runtime.md) |
| 承認 | `approval_required` のツールは既定で拒否。コールバックが承認するか、実行がチェックポイントに一時停止する | [runtime](docs/runtime.md) |
| チェックポイント | 検証付き、アトミック、再開は一度だけ。ツールのターンごとと、モデルエラー時に書くので、承認済みの呼び出しが 2 回動くことはない | [runtime](docs/runtime.md) |
| モデルエラー | 再試行するのは一時的なエラーだけ。バックオフと `model_retry` イベント付き | [runtime](docs/runtime.md) |
| 予算 | トークンの見積もりと経過時間。サブエージェントの検証済み使用量は親に数える | [runtime](docs/runtime.md) |
| パターン | plan-and-execute、evaluator-optimizer、サブエージェント委譲 | [runtime](docs/runtime.md) |
| 接地 | 回答の数値と名前をツール結果と照合。網羅チェックで欠落を捕まえる。語彙はプラグイン | [grounding](docs/grounding.md) |
| MCP | SDK なしの stdio 上の JSON-RPC。サーバーは信頼しない（名前空間、承認必須、スキーマ検査） | [mcp](docs/mcp.md) |
| ツール | `eval()` を使わず整数を正確に扱う計算機。1 つのディレクトリに閉じ込めたワークスペースツール | [tools](docs/tools.md) |
| 評価 | データとしてのタスク、グレーダー、Fisher 検定のゲート。編集したタスク、別のモデル、別の採点コードとの比較は拒否する | [eval](docs/eval.md) |

## 構成

```
src/handwritten_agent_runtime/
  runtime.py         ループ: Agent、RunOptions、RunResult、再試行、予算
  execution.py       ツール実行: スレッド、タイムアウト、承認、並行度
  registry.py        Tool、ToolRegistry: 型ヒントからのスキーマ、検証
  checkpoint.py      チェックポイントの検証、アトミック書き込み、一度きりの再開
  messages.py, context.py, trace.py    メッセージ、コンテキストポリシー、トレース
  models.py          ScriptedModel、OllamaModel（urllib）、記録と再生
  tools.py, workspace_tools.py         同梱ツールとジェイル付きワークスペースツール
  mcp_client.py      MCP クライアント（stdio 上の JSON-RPC 2.0）
  patterns.py        plan-and-execute、evaluator-optimizer、委譲
  validation.py      構造化出力用のスキーマ部分集合、動的 enum
  grounding.py, grounding_rail.py      接地と網羅、語彙
  harness/           評価: グレーダー、スイート、ゲート、レポート、CLI
docs/                詳細
eval/                タスク、スクリプト化された再生カセットとベースライン、結果
```

## 現状

- **テスト: 393 件（392 件合格、1 件スキップ**。
  `TRAVEL_MCP_PROJECT_DIR` を設定した場合を除く）。ネットワークも
  LLM も使わず、シード固定のファジングテストを含みます。ruff と mypy
  は指摘なしです。
- **スクリプト再生ゲート（CI）: 10/10。** モデルの結果ではありません。
  応答は手書きです。
- **ライブ評価（Ollama 上の qwen2.5:3b-instruct、10 タスク × 10 回、
  2026-12-14）: 97/100。** コミット ddf7ab2 で、現行のグレーダーにより
  実測しました。
  タスク別の結果と失敗理由は `eval/report.md`、履歴は
  `eval/results.md` を参照。3B モデルの結果は実行ごとにばらつきます。

## 入れていないもの

- エージェント間のハンドオフプロトコル（委譲はツールとして実装）。
- コードを行動とするエージェント: 本物のサンドボックスが必要です。
- トークン単位のストリーミング、長期記憶、本物のトークン数や課金、
  OS レベルのサンドボックス、実行中のツール呼び出しの取り消し、
  署名付きチェックポイント。

## ライセンス

MIT
