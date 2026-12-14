# handwritten-agent-runtime

**English summary:** A minimal agent runtime written entirely by hand in
Python — standard library only, no agent framework. On top of the
classic ReAct loop it implements the harness pieces modern frameworks
treat as standard: parallel tool calls, a streaming event API,
human-in-the-loop tool approval, checkpointing with pause/resume,
a context-trimming policy, tool-result guardrails with bounded model
retry, structured-output validation, structured JSON trace export, a
hand-written MCP client bridge (JSON-RPC over stdio), three execution
patterns (plan-and-execute, evaluator-optimizer, sub-agent delegation),
a formal eval harness with a baseline regression gate, a set of
workspace file tools jailed to a directory tree, and a set of
anti-hallucination measures (dynamic enum constraints bound to tool
results, a grounding check that verifies the final answer's claims
against the tool results — precision — paired with a coverage check
that verifies the answer did not omit required points — recall — and
graders for both in the harness). It also has trajectory record &
replay (a live run becomes an offline deterministic test), an MCP
client hardened against servers that die or hang mid-session,
per-run usage accounting with an estimated-token budget stop, and
seeded fuzz tests for the calculator, the schema validator and the
claim extractors. 157 deterministic
pytest tests; live evaluations against a local 3B model are recorded
in `eval/results.md` and `eval/report.md`.

---

## これは何か

フレームワークのプリビルトなエージェント API は移り変わりが速い。
実際、LangGraph の `create_react_agent(messages_modifier=...)` という
書き方は現行版で削除されていて動かないことを別途実測で確認した。
便利な部品ほどバージョン追随のコストは自分持ちになる——ならば核に
なるエージェントループくらいは自前で書き切ってしまおう、というのが
このリポジトリの趣旨である。学習・展示用の最小ランタイムであり、
実務フレームワークの代替ではない。

## 設計

### 核（土台のループ）

- **標準ライブラリのみ**。`langchain` / `langgraph` / `openai` 等は
  一切 import しない。開発依存は pytest だけ。
- **ツール登録はデコレータ**。型ヒントと docstring から
  JSON Schema 風の仕様を自動生成し、実行前に引数を検証する
  （必須欠落・型不一致は実行前に弾く）。`read_only` フラグで
  読み書き分離も宣言できる。
- **エラーはメッセージとして返す**。検証エラー・例外・タイムアウトは
  ループを落とさず、`is_error=True` のツールメッセージとしてモデルに
  渡す。モデルはそれを読んで立て直せる。
- **停止条件は状態として返す**。最終回答（`final_answer`）、
  `max_steps` 到達、モデルエラー継続（`model_error`）、承認待ち
  （`awaiting_approval`、後述）、出力検証の枯渇
  （`output_validation_failed`、後述）のいずれかで必ず終わり、
  例外では終わらない。

### ハーネス層（2025–2026 年のフレームワーク調査を踏まえて足した部分）

GitHub で現行の主要プロジェクト（OpenAI Agents SDK、smolagents、
Pydantic AI、MCP Python SDK、LangGraph）の README と機能一覧を読み、
「手書き・標準ライブラリのみ・決定的テストで検証できる」という前提に
合うものだけを取り込んだ。

| 取り込んだもの | 出どころの考え方 | 実装 |
|---|---|---|
| 並列ツール実行 | smolagents / Agents SDK（1 ターン複数コールが標準） | ThreadPoolExecutor で同時実行、各ツールにタイムアウト、結果は要求順に返す |
| イベントストリーム | Agents SDK の `run_streamed`、LangGraph の stream modes | `run_events()` が `run_started` / `model_responded` / `tool_started` / `tool_finished` / `tool_failed` / `run_stopped` 等を逐次 yield。`run()` はその上に構築 |
| ツール承認（HITL） | Agents SDK・LangGraph の interrupt / approval | `approval_required` なツールは承認コールバック必須。**デフォルトは拒否**。拒否はエラーメッセージとしてモデルに見える |
| チェックポイントと再開 | LangGraph checkpointer、Agents SDK Sessions | 後述 |
| コンテキスト管理 | Pydantic AI Harness の ClearToolResults / context management | モデル呼び出し前に走るポリシーフック。予算（文字数 / 4 の粗い推定）超過時に system 以外の古いメッセージから落とし、件数をトレースに記録 |
| ツール結果ガードレール | Pydantic AI Harness の ToolOutputLimits | 長すぎる結果はマーカー付きで切り詰める。モデルの一時エラーは上限付きリトライ（指数バックオフ） |
| 構造化トレース | Agents SDK の tracing spans、Logfire/OTel の考え方 | 全ステップを `step / kind / name / duration_ms / status` の span として JSON 出力（`RunResult.trace_json()`） |
| MCP クライアントブリッジ | MCP Python SDK（initialize → tools/list → tools/call） | SDK を使わず JSON-RPC を手書きして stdio 接続。発見したツールを同じレジストリに登録し、ローカルツールと区別なく使える |
| 構造化出力の検証 | Pydantic AI の型付き構造化出力 | 後述（pydantic には依存せず自前の schema-lite で代替） |

### 実行パターン（`src/handwritten_agent_runtime/patterns.py`）

核のループは ReAct の 1 形態しか持たない。その上に、フレームワークが
別形態として扱う 3 つの実行パターンを構築した。

- **Plan-and-Execute**（`PlanExecutor`）: 計画呼び出しが JSON の計画を
  出し、各ステップは**新鮮なコンテキスト**（タスク＋蓄積結果＋その
  ステップだけ）でサブランとして実行される。ステップ失敗時は
  **1 回だけ**再計画し、最後に統合呼び出しが回答を書く。計画・各
  ステップ・再計画・統合はすべてトレース span になる。再計画後も
  失敗したら、部分結果で統合した上で `step_failed` として報告する。
- **Evaluator-Optimizer**（`EvaluatorOptimizer`）: 生成 → 評価呼び出し
  （JSON `{score, feedback}` を返す）→ 閾値未満ならフィードバックを
  付けて再生成。評価出力が壊れていても落ちず、スコア 0 として扱う。
  反復を使い切ったら**最良候補とそのスコア**を返して止まる。
- **サブエージェント委任**（`make_delegate_tool`）: 親のランが呼べる
  `delegate_task` ツール。子は分離したコンテキスト（親のメッセージは
  見えない）と**制限されたツール部分集合**を持ち、最終回答だけが
  親に返る。親のトレースには子のステップ数を含む委任 span が 1 つ
  残る。子の失敗はツールエラーとして親に見える。——これはツール
  レベルの委任機構であり、エージェント間プロトコル（ハンドオフ）
  ではない。

### チェックポイント / 一時停止 / 再開

`checkpoint_path` を設定した Agent は、承認判断が同期的に得られない
場面で**一時停止**する: `stop_reason = "awaiting_approval"` で止まり、
メッセージ・トレース・未実行のツール呼び出しを含む全状態を JSON に
書く。`Agent.resume(checkpoint_path, approval_decisions={...})` は
**別のインスタンス（別プロセスでも可）**から続きを実行する。承認
されればツールが実行され、拒否されれば通常の拒否エラーがモデルに
見える。判断が足りなければ再度一時停止する。`max_steps` で止まった
ランもチェックポイントを残し、`extra_steps` を付けて再開できる。

承認の意味論は 3 通り: コールバックがあれば同期判断（デフォルト
拒否）、コールバックが無くチェックポイントがあれば一時停止、
どちらも無ければ拒否（v1 の挙動）。

### 構造化出力の検証（`src/handwritten_agent_runtime/validation.py`）

`run(..., output_schema=...)` を渡すと、最終回答を JSON として
パースし、自前の schema-lite（type / required / properties / items /
enum / minimum・maximum / 文字列長）で検証する。不合格なら検証エラー
をフィードバックしてモデルに直させ（最大 2 回）、枯渇したら
`output_validation_failed` で止まり、最後のエラーを結果に残す。
検証済みの値は `RunResult.output` に入る。

### 捏造対策（抗ハルシネーション）

小さいモデルは、ツールを正しく呼んでも**要約の段階で**ツールが
返していない路線名や運賃を混ぜることがある（実測:
`eval/results.md` の旅行エージェント初回記録）。それに対する
仕組みを入れた（精度と再現率の両面から）。

1. **動的 enum 制約**（`src/handwritten_agent_runtime/validation.py` の `enum_from`）:
   文字列フィールドの enum を schema に書き切らず、**今回のランの
   ツール結果に実際に現れた値の集合**に束縛する。例えば行程 JSON
   の路線名フィールドは、ツールが返した路線名しか取れない。捏造
   した路線名は検証エラーになり、既存の「エラー反馈→再試行」
   ループで直させる。束縛は `run(..., enum_bindings={"lines":
   抽出関数})` で渡し、抽出関数はツール結果テキスト群を受け取る。
2. **接地検証**（`src/handwritten_agent_runtime/grounding.py`）: 最終回答から検証可能な
   主張（「線」で終わる路線名、円・分・km 等の**単位付き数字**）
   を抽出し、そのランのツール結果テキストと 1 件ずつ照合する。
   `run(..., grounding="warn")` はレポートをトレース
   （`grounding_check` span）と `RunResult.grounding_report` に
   残すだけ、`"retry"` は未接地の主張を明示して 1 回だけ書き直
   させ、再検証する。数字の照合には丸めを吸収する許容差
   （`max(0.05, 対象値の 1%)`）がある——返値 3.10686 に対する
   「3.11」は捏造ではない。英語の路線名（"Meguro Line" 形式）と
   JPY・minutes 表記も抽出対象で、英語名は設定の**エイリアス
   対応表**（`"Meguro Line" → "目黒線"`）経由で照合する。
   エイリアスの無い英語名は「接地」でも「未接地」でもなく
   **未検証（unverified）** という別区分で報告され、接地率の
   計算には入らない（分からないものを、正しいことにも間違い
   にも数えない）。
3. **網羅率チェック**（接地の裏側、`check_coverage`）: 接地は
   精度（言ったことが正しいか）しか見ないため、モデルは
   「間違えそうな項目を黙って落とす」ことで接地を回避できる
   （実測で都営線 2 本を削除して「合格」した例がある）。そこで
   `run(..., required_points=...)` で「完全な回答が必ず含むべき
   項目」（リスト、またはツール結果から導出する関数。例えば
   駅ツールが返した路線名の全集合）を渡すと、最終回答に欠けて
   いる項目を `missing` として報告する。`"retry"` モードでは
   未接地の主張と一緒に「You omitted: …」としてフィードバック
   され、書き直しは 1 回で両方を直す機会になる。接地率（精度）
   と網羅率（再現率）は `RunResult.answer_quality` に 1 つの
   レポートとしてまとまる。
4. **接地率・網羅率グレーダー**（ハーネスの `grounding_rate` /
   `coverage_rate`）: 評価でも同じ検証を使い、最終回答の主張の
   うち何割がツール結果に現れたか（接地率）、必須項目のうち
   何割が回答に含まれたか（網羅率）を測る。`min_rate` 未満は
   不合格で、失敗理由に未接地の主張・欠けた項目が列挙される。
   レポートにはタスクごとの接地率が出る。

**境界（できないこと）**: 接地検証が検出できるのは「ツール結果の
どこにも無い主張」だけである。**ツール自体が誤ったデータを
返した場合**は検出できないし、実在する路線名を**別の区間の
ものとして書く**ような関係の取り違えも、名前自体は帳簿に
あるため素通りする。英語名のエイリアス照合も名前レベルの
確認であり、**運行会社の帰属**（"Tokyo Metro Meguro Line" の
"Tokyo Metro" 部分）までは検証しない。接地は「帳簿との照合」
であって「真実の検証」ではない。網羅率も同様で、必須項目の
集合自体が正しいことは呼び出し側の責任である。

## 運用まわり

### 記録と再生（`src/handwritten_agent_runtime/models.py` の `RecordingModel` / `ReplayModel`）

`RecordingModel` は他のモデルを包み、全リクエスト（メッセージ＋
ツール仕様）とレスポンスを JSON カセットに記録する。
`ReplayModel` はそのカセットを再生するモデルで、**strict モード**
（デフォルト）では届いたリクエストが記録と 1 件でも食い違えば
`ReplayMismatchError` を投げる。ツール実行自体は再生時にも本当に
走る（決定的なツールなら結果も一致する）ため、ライブで 1 回
記録したランの振る舞いが、モデル無しの決定的な回帰テストになる。
実例として Ollama 実ランのカセット
（`eval/cassettes/ollama-calc-1.json`、記録手順は
`eval/record_cassette.py`）をテストで再生している。lenient
モードはリクエストを照合せずレスポンスを順に返すだけ。

### 使用量と予算（`RunResult.usage` / `max_tokens_est`）

全ランは使用量を積算する: モデル呼び出し回数、プロンプト／
補完の**推定**トークン数（文字数 / 4 の粗い推定であり、実
トークナイザでも課金データでもない）、壁時計時間。チェック
ポイントにも載るので、再開をまたいでも合算される。
`run(..., max_tokens_est=N)` を渡すと、推定合計が N に達した
時点で**次のモデル呼び出しの前に** `budget_exceeded` で止まる
（最初の 1 回は必ず走る——0 回では止まりようがない）。この
停止もチェックポイントを残すので、予算を上げて再開できる。
ハーネスのレポートにはタスクごとの平均推定トークン数が出る。

### MCP サーバーの障害時（`src/handwritten_agent_runtime/mcp_client.py`）

MCP サーバーは他人のプロセスであり、途中で死ぬ・応答しなく
なる・起動しない、があり得る。クライアントはそれらをすべて
`McpError` に統一する:

- 読み取りはデーモンスレッド＋キューのため、全リクエストに
  実タイムアウト（`request_timeout_s`、デフォルト 30 秒）が
  ある。**ハングはしない**。
- サーバーが途中で死ねば EOF を検出して即座にエラーになる。
  書き込み側の broken pipe も `McpError` に正規化される。
- 一度 transport が壊れたらクライアントは *broken* 状態に
  なり、以降のリクエストは死んだパイプで待たずに即座に
  同じ理由で失敗する。

ランタイム側では、これは通常のツール失敗と全く同じ扱い
（エラーのツールメッセージとしてモデルに見える）になる。
途中で死ぬ／ハングする／起動しない fixture サーバーで
テスト済み。

## ツール

### 同梱の 3 ツール（`src/handwritten_agent_runtime/tools.py`、オフライン・決定的）

1. **calculator** — 四則・累乗・括弧・単項マイナス、`sqrt/log/sin/cos/
   floor/ceil`、`pi/e`。**`eval()` は使わない**。AST を走査して
   ホワイトリストの演算子・関数・定数だけを評価するので、
   `__import__('os')` のような入力は構造的に拒否される。指数の絶対値が
   1000 を超える累乗も拒否。チュートリアルでよく見る素の `eval()`
   実装への意図的な対案。
2. **unit_convert** — 長さ（m/km/mi/ft/inch/cm/mm）、重さ（kg/g/lb/oz）、
   温度（C/F/K）。換算係数は正確な定義値。
3. **kb_search** — 同梱した 8 件の短い自作ドキュメント（エージェント
   ループ、ツール呼び出し、東京旅行、RAG 等）へのキーワード検索。
   トークン重なりでスコアリング。

### ワークスペース・サンドボックスツール（`src/handwritten_agent_runtime/workspace_tools.py`）

`list_dir` / `read_file` / `write_file` / `search_files` の 4 ツールを、
設定したワークスペースルートに**投獄（jail）**して登録する。

- 全パスはルートに対して解決され、`..`・絶対パス・シンボリック
  リンクを実体化した上で、ルート外に出るものはファイルシステムに
  触れる前に拒否する。
- 読み取りはサイズ上限（超過時は切り詰めマーカー）、バイナリ
  （NUL バイト検出）は拒否、書き込みはサイズ上限付きで通常
  ファイルのみ。
- 読み取り系は `read_only`、書き込みはデフォルトで
  `approval_required`（承認フックに直結）。
- `search_files` はまず部分文字列の完全一致検索を行い、**0 件の
  ときはトークン重なりの近似検索に落ちる**（kb_search と同じ
  トークン化）。モデルが文章まるごとをクエリにする癖で全滅する
  事故への対案で、近似結果は「近似」である旨と、短いキーワードの
  方が当たりやすいというヒント付きで返る。
- **これはパス jail であって OS サンドボックスではない。** 制約
  されるのはこのツール群が触るパスだけで、プロセス分離や
  ネットワーク遮断はしない。モデルの暴走やプロンプトインジェ
  クションでファイルシステムを彷徨わせないための柵である。

## 評価ハーネス（`src/handwritten_agent_runtime/harness.py`）

タスクはコードではなくデータ（`eval/tasks.json`）:
`{id, prompt, tools, graders}`。グレーダーは合成可能で、
`answer_contains` / `answer_exact` / `answer_regex`（回答の検査）、
`answer_numeric`（回答中の数値が期待値 ± 許容差に入るか——
「3.11」という丸めた文字列の完全一致で正解の「3.10686」を
落とす事故への対案）、
`grounding_rate`（最終回答の主張の接地率、前節参照）、
`coverage_rate`（必須項目の網羅率。必須項目は仕様の `required`
リスト、または `required_from_tools: true` でツール結果から
導出）、
`tool_called`（引数マッチャー付き: リテラル、`$expr_equals` =
式を安全な計算機で評価して照合、`$contains`、`$regex`）、
軌跡検査（`max_steps` / `no_tool_errors` / `no_tool_calls` /
`stop_reason`）がある。各グレーダーは合否と理由文字列を返す。
レポートにはタスクごとの合格率に加えて接地率と平均推定
トークン数の列が出る。

```bash
.venv/bin/python -m handwritten_agent_runtime.harness --runs 3              # 実行し eval/report.md と結果 JSON を書く
.venv/bin/python -m handwritten_agent_runtime.harness --runs 3 --baseline   # この実行を eval/baseline.json にスナップショット
```

- 通常実行はベースラインと比較し、**リグレッション（合格率が
  下がったタスク）があれば終了コード 1**（CI ゲート可能）。
  ベースラインが無ければその旨をレポートに書いて通常終了する。
- `model_error` で終わったランはインフラ失敗として合格率から
  除外し、レポートに別掲する（モデルの成績に混ぜない）。
- レポートは「最良の 1 回」ではなくタスクごとの合格率の分布。

## 使い方

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"

.venv/bin/python -m handwritten_agent_runtime.cli                    # スクリプトモデルの決定的デモ（トレース表示）
.venv/bin/python -m handwritten_agent_runtime.cli --approval-demo    # 承認フックのデモ（標準入力で y/n）
.venv/bin/python -m handwritten_agent_runtime.cli --ollama "12 * (3 + 4) は?"   # ローカル Ollama で実行
.venv/bin/python -m pytest -q                  # テスト
.venv/bin/python -m handwritten_agent_runtime.harness --runs 3       # Ollama ライブ評価（要 ollama serve）
.venv/bin/python examples/travel_agent.py      # 応用例: G2 の MCP サーバーを駆動
.venv/bin/python examples/file_research.py     # 応用例: jail 内ファイル調査（スクリプト版）
```

MCP サーバー側のツールも同じレジストリに混ぜられる
（`src/handwritten_agent_runtime/mcp_client.py` の `register_mcp_tools`）。テストでは fixture の
MCP サーバーで検証し、加えて別プロジェクト（G2 の旅行エージェント）の
FastMCP サーバー実物への接続テストも任意で走る。`examples/travel_agent.py`
はその実物 2 サーバー（天気・路線・経路・運賃・予算）を本ランタイムから
駆動する応用例である。

## テストと実測

- **pytest: 157 件、全て通過**（ScriptedModel による決定的テスト。
  並列実行、イベント順序、承認拒否、チェックポイント往復と別
  プロセス再開、構造化出力、動的 enum、接地検証の warn/retry、
  網羅率チェック、英語 claim とエイリアス照合、3 つの実行
  パターン、委任の分離、ハーネスのグレーダー全種と
  リグレッション検出、ワークスペース jail の脱出拒否と検索
  フォールバック、MCP 経由のツール呼び出しとサーバー障害時の
  振る舞い、記録／再生、使用量と予算停止を含む）。
  加えてシード付きファズテスト（標準ライブラリの `random` のみ）
  が、計算機・スキーマ検証器・claim 抽出器について「文書化
  されたエラー経路の外では絶対に落ちない」という不変条件を
  数千ケースで確認している。
- **Ollama ライブ評価（qwen2.5:3b-instruct）**: 10 問 × 3 回の
  分布は `eval/report.md`（ハーネス生成）と `eval/results.md` に
  ある。単一回の最良値ではなく分布で報告する。3B クラスのモデルは
  実行ごとにばらつくため、分布自体を安定した性能としては主張
  しない。

## あえて入れなかったもの（理由付き）

- **ハンドオフ / エージェント間プロトコル**（Agents SDK の
  Handoffs）: 委任はツールレベルの機構として実装した。プロトコル
  レベルの相互運用は最小ランタイムの範囲外。
- **コードをアクションにする CodeAgent**（smolagents）: 任意コード
  実行が前提でサンドボックスが必須になり、「安全な計算機」と真っ向
  から衝突する。
- **Pydantic 式の型付き構造化出力そのもの**: pydantic 依存が前提に
  なり「標準ライブラリのみ」と衝突する。検証自体は自前の
  schema-lite で実装した（上記）。

## やらないこと（意図的な範囲外）

- ストリーミング生成（トークン単位）— イベント単位まで
- セッションをまたいだ会話メモリ（チェックポイントは「実行の
  再開」用であり、長期記憶は持たない）
- 並列ツール実行はあるが、同一 MCP サーバーへの呼び出しは
  stdio パイプが 1 本しかないため直列化される
- ワークスペース jail はパス制約であり、OS レベルのサンド
  ボックスではない（上記）
- トークン予算は文字数ベースの**推定**であり、実トークン数
  でも課金でもない。予算で守れるのは「推定の消費量」だけ
- 本番運用向けの耐久性（再試行はモデル呼び出しの一時エラーのみ）

## ライセンス

MIT
