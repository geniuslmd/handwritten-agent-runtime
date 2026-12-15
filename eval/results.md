# Eval results

This file has an English part (below) and the original Japanese
lab notes (after it). The English part is the summary; the Japanese
part keeps the full history, corrections included.

## Status of the numbers (read this first)

| what | number | status |
|------|--------|--------|
| Live Ollama run, qwen2.5:3b-instruct, 10 tasks x 10 runs, 2026-12-14 | **97/100** | **Current.** Measured at commit ddf7ab2 with the current graders and `eval/tasks.json` (`eval/report.md`, `eval/harness_results.json`, `eval/baseline.json`). Infrastructure failures: 0. |
| Live Ollama run, qwen2.5:3b-instruct, 10 tasks x 3 runs, 2026-12-09 | **29/30** | **Superseded** by the 2026-12-14 run above. Produced by the earlier harness with the earlier graders (convert-2 and chain-2 were graded by substring then) and the earlier grounding logic, so it is not comparable with the current tasks. Kept unchanged as history in `eval/archive/2026-12-09-ollama/`; no number was edited by hand. |
| Scripted replay gate (CI), 10 tasks x 1 run | 10/10 | Current, but **not a model result**: the responses are hand-written (`eval/scripted/scripts.json`). It checks that the runtime, tools and graders still behave as recorded. |

## Current run (2026-12-14)

10 tasks x 10 runs against a local qwen2.5:3b-instruct through Ollama,
measured at commit ddf7ab2 (`measured_at_commit` in `eval/baseline.json`,
backfilled: the run predates the field) with the current graders:
**97/100**, infrastructure failures 0. Runtime changes after ddf7ab2
are not covered by this number; grading-code changes would make the
baseline stale (`tests/test_baseline_freshness.py`).
Per-task table from `eval/report.md`:

| task | pass rate | passed/graded | infra failures | grounding rate | avg tokens (est) |
|------|-----------|---------------|----------------|---------------|---------------|
| calc-1 | 100% | 10/10 | 0 | — | 217 |
| calc-2 | 100% | 10/10 | 0 | — | 226 |
| calc-3 | 100% | 10/10 | 0 | — | 217 |
| convert-1 | 100% | 10/10 | 0 | — | 239 |
| convert-2 | 100% | 10/10 | 0 | — | 248 |
| kb-1 | 80% | 8/10 | 0 | 100% | 402 |
| kb-2 | 100% | 10/10 | 0 | 100% | 449 |
| chain-1 | 90% | 9/10 | 0 | 90% | 313 |
| chain-2 | 100% | 10/10 | 0 | 100% | 501 |
| no-tool | 100% | 10/10 | 0 | — | 111 |
| **overall** | **97%** | **97/100** | | | |

Failure reasons: kb-1 twice missed both required points
(coverage_rate 0.00); chain-1 once never called unit_convert
(grounding rate 0.00 on that run).

What this run did not record: it predates the `tool_calls`,
`environment` and `measured_at_commit` fields. No sampling options were
sent (the code at ddf7ab2 sends none), so the model's own parameters
and Ollama's built-in defaults applied, but the Ollama version and the
model digest were not recorded. The next live run records all of them
(see `docs/eval.md`).

## What the 29/30 was

Ten tasks (`eval/tasks.json`: three calculator questions, two unit
conversions, two knowledge-base questions, two multi-tool chains, one
no-tool question), three runs each, against a local
qwen2.5:3b-instruct through Ollama, on 2026-12-09. Nine tasks passed
3/3; chain-2 passed 2/3 (the failing answer did not contain the
expected "9.32"; the run did not store answer texts, so whether it was
wrong or a different rendering of the right value is unknown). The
generated report and results are kept unchanged in
`eval/archive/2026-12-09-ollama/`. Earlier runs (26/30 before a grader
fix, and an ad-hoc first measurement) are documented in the Japanese
notes below.

Since then, the graders of convert-2 and chain-2 moved from substring
matching to numeric tolerance, the grounding check became stricter
(unit-exact kinds, echo and provenance rules), and the harness stores
each answer. The 29/30 is therefore not comparable with a run of the
current tasks.

## Re-running the live eval

The step-by-step procedure, including which files to commit and which
lines to update, is in `eval/RERUN.md`. In short: one command, from the repository root, with `ollama serve` running and
the model pulled (`ollama pull qwen2.5:3b-instruct`):

```sh
handwritten-agent-eval --baseline
```

It warms the model up with one call (a cold load would otherwise count
as an infrastructure failure; an unreachable server exits 2 at once),
runs every task 10 times (the default for live runs), and writes
`eval/harness_results.json` (per run: answer, grades, estimated
tokens and, from the next run on, tool calls; see `docs/eval.md`),
`eval/report.md`, and `eval/baseline.json`: the fingerprinted baseline
(model label, grader version, per-task definition hash and pass
counts). Later runs compare against it with plain
`handwritten-agent-eval`; a baseline from another model or other
grading code is refused (exit 2).

Keep at least 10 runs per task. The gate's statistics have little power
at small run counts (one-sided Fisher exact test, alpha 0.05, numbers
computed with `harness.min_detectable_drop` / `fisher_drop_p_value`):

| runs per task | a 100% task is flagged only at |
|---------------|-------------------------------|
| 3 | 0/3 |
| 5 | 1/5 |
| 10 | 6/10 |
| 20 | 15/20 |

Pooled over the suite, a 29/30 baseline with 30 new runs is flagged
only at 23/30 or below (29/30 -> 25/30 gives p = 0.097: not flagged);
a 97/100 baseline with 100 new runs at 90/100 or below. With n = 3 the
gate only catches collapses; it is a smoke alarm, not a measurement of
small regressions.

## Files

- `eval/tasks.json` — the tasks and graders (the gate fingerprints
  each task definition).
- `eval/scripted/` — `scripts.json` (hand-written responses),
  `cassettes/` (recorded through the real runtime by
  `eval/record_scripted.py`, each labelled `"source": "scripted"`),
  `baseline.json` (created by the real CLI in replay mode). CI runs
  `handwritten-agent-eval --replay eval/scripted/cassettes --runs 1
  --baseline-file eval/scripted/baseline.json`.
- `eval/cassettes/ollama-calc-1.json` — one real Ollama exchange,
  replayed offline by `tests/test_replay.py`.
- `eval/archive/2026-12-09-ollama/` — the 29/30 run's report and
  results, unchanged. Its `baseline.json` was deleted: it was
  byte-identical to the results file because the old `--baseline`
  saved the same data twice, and it has no task fingerprints, so the
  current gate refuses it. A baseline is now a compact record
  (fingerprints and pass counts) and differs from the results file by
  design.

---

# ライブ評価結果（Ollama / qwen2.5:3b-instruct）— 日本語の記録

> 注: 以下の 29/30 は旧ハーネス・旧グレーダーでの数字で、
> 2026-12-14 の再測定（97/100、コミット ddf7ab2 で測定）に置き換え
> られた。以下は履歴として残す（上の英語版「Status of the numbers」
> を参照）。

## 主結果: ハーネス実行（最終版、10 問 × 3 回 = 30 回、2026-12-09 実施）

再現方法: `ollama serve` 起動 → ウォームアップ（`/api/generate` で
1 回呼び出し）→ `.venv/bin/python -m src.harness --runs 3 --baseline`（当時のモジュール名）。
タスク定義は `eval/tasks.json`（下記の訂正を反映した最終版）、
生成レポートと結果 JSON は `eval/archive/2026-12-09-ollama/`
（`report.md` / `results.json`）に保存してある。当時の
`eval/baseline.json` は結果 JSON と同一内容だったため削除した
（英語版の「Files」参照）。

| # | 質問 | 通過 | 接地率 |
|---|------|------|--------|
| calc-1 | 123 * 45 + 6 | 3/3 | — |
| calc-2 | (17 + 25) * 3 - 8 | 3/3 | — |
| calc-3 | sqrt(144) + 27 | 3/3 | — |
| convert-1 | 10 km → mi | 3/3 | — |
| convert-2 | 100 °F → °C | 3/3 | — |
| kb-1 | 停止条件がなぜ必要か | 3/3 | 100% |
| kb-2 | calculator に eval を使うべきでない理由 | 3/3 | 100% |
| chain-1 | 12 * (3 + 4) と 5 km → mi の 2 件同時 | 3/3 | 100% |
| chain-2 | 5 km → mi してから 3 倍（依存チェーン） | 2/3 | 100% |
| no-tool | フランスの首都（ツール禁止） | 3/3 | — |

合計: **29/30**。インフラ失敗（model_error）は 0 件。接地率は
`grounding_rate` グレーダーを付けた 4 タスクについて全ランの平均。

- chain-1 は初回正式実行の 0/3 から 3/3 になった。モデルの回答
  自体は前回と同じ「3.10686 マイル」であり、変わったのは判定側
  （下記の訂正ノート参照）。
- chain-2 の失敗 1 件は、期待語句「9.32」を含まない回答だった。
  当時の結果 JSON は回答本文を保存していなかったため、それが
  誤答（先行測定の 24.14 のような取り違え）だったのか、正しい値の
  別表記（中間値を 3.11 に丸めた 9.33 など）だったのかは、記録
  からは判別できない。

### 採点基準の変更（2026-12-14、Ollama 未再測定）

上の 29/30 は**旧グレーダー**での数字であり、このリポジトリの
現行 `eval/tasks.json` ではまだ再測定していない（作業環境に
Ollama が無かったため。数字は推測で書き換えていない）。

- **convert-2**: `answer_contains "37.7"` は正しい丸め「37.8」を
  落とすため、`answer_numeric`（値 37.7778、許容差 0.1）に変更。
  小数 1 桁の丸め（37.8）・切り捨て（37.7）とそれより細かい表記は
  通り、整数の 38 や 212 は落ちる。
- **chain-2**: 期待値「9.32」自体は正しい（5 km = 3.10686 mi、
  ×3 = 9.32057）。問題は完全一致の文字列照合で、9.3・9.320・中間値
  を丸めた 9.33 といった正しい値の別表記を落とす。計算量は値で
  採点する方針に揃え、`answer_numeric`（値 9.3206、許容差 0.05）に
  変更した。取り違えの典型（15 = 5×3、24.14 = 逆方向換算×3、
  3.11 = 掛け忘れ）はすべて許容差の遥か外にある。
- 「37.7…」「9.32…」で始まる数値を含む回答（旧基準の部分文字列
  照合を通る自然な形）は新基準でも通過する。ただし当時の結果
  JSON には回答本文が無いため、各ランを実際に再採点することは
  できない（旧基準で落ちた chain-2 の 1 件も含む）。
- 同時に、接地検証（`grounding_rate`）の数値照合を厳しくした
  （単位・文脈の一致と、モデル自身の引数のエコーの除外）。上表の
  接地率も旧ロジックでの値である。
- ハーネスは今後、各ランの回答本文を結果 JSON に保存する。

再測定の手順は英語版の「Re-running the live eval」を参照（各タスク
10 回以上）。

追記: その後 2026-12-14 に現行のタスクとグレーダーで再測定した
（10 問 × 10 回、97/100、コミット ddf7ab2 で測定）。英語版の
「Current run」を参照。

### 訂正ノート（数字の履歴）

> **訂正**: 初回の正式ハーネス実行は **26/30** で、chain-1 が
> 0/3 だった。これはモデルの失敗ではなく判定側の失敗である——
> 期待語句を丸めた「3.11」の完全一致にしていたため、正解の
> 「3.10686 マイル」を文字列照合で落としていた。対応として
> (1) 数値専用グレーダー `answer_numeric`（期待値 ± 許容差）を
> 追加し、chain-1 のマイル判定をそれに切り替え、(2) 接地率
> グレーダー `grounding_rate` を新設して kb 系と chain 系に
> 付けた。その上で最終版 tasks.json で全スイートを再実行した
> 結果が上の **29/30** であり、これを現在の主結果とする。
> 26/30 の内訳は履歴として下に残す（数字は書き換えていない）。

## 履歴: 初回ハーネス実行（26/30、訂正前・2026-12-09 実施）

再現方法: `ollama serve` 起動 → ウォームアップ（`/api/generate` で
1 回呼び出し）→ `.venv/bin/python -m src.harness --runs 3 --baseline`（当時のモジュール名）。
タスク定義は `eval/tasks.json`、判定はハーネスのグレーダー
（tool_called / answer_contains / stop_reason）が担い、生成レポートは
（このレポートと結果 JSON は後の実行で上書きされ、現存しない。）
この実行で `eval/baseline.json` も作成した（今後の実行はこれと
比較され、合格率が下がったタスクがあれば終了コード 1 になる）。
なおベースラインは最終版の再実行（冒頭の主結果）で再生成済み。

| # | 質問 | 通過 |
|---|------|------|
| calc-1 | 123 * 45 + 6 | 3/3 |
| calc-2 | (17 + 25) * 3 - 8 | 3/3 |
| calc-3 | sqrt(144) + 27 | 3/3 |
| convert-1 | 10 km → mi | 3/3 |
| convert-2 | 100 °F → °C | 3/3 |
| kb-1 | 停止条件がなぜ必要か | 3/3 |
| kb-2 | calculator に eval を使うべきでない理由 | 3/3 |
| chain-1 | 12 * (3 + 4) と 5 km → mi の 2 件同時 | 0/3 |
| chain-2 | 5 km → mi してから 3 倍（依存チェーン） | 2/3 |
| no-tool | フランスの首都（ツール禁止） | 3/3 |

合計: **26/30**。インフラ失敗（model_error）は 0 件。

- chain-1 の 0/3 は先行測定と同じ原因: 失敗理由は 3 回とも
  `answer_contains: missing '3.11'` で、モデルは両ツールを正しく
  呼び「3.10686 マイル」と答えている（下記の先行測定の注記参照）。
- chain-2 の失敗 1 件は期待語句「9.32」を含まない回答だった。
- convert-2 は先行測定の 2/3 から今回は 3/3 に動いた。同じ
  スイートでもセッションが変われば分布が動く実例であり、どちらの
  数字も「そのセッションの実測」として残す。

## 先行測定: アドホック判定版（10 問 × 3 回 = 30 回、2026-12-09 実施）

> この測定の後、判定ロジックは正式ハーネス（`src/harness.py` +
> `eval/tasks.json`）に移行した。現在の主結果は上のハーネス実行。
> こちらは移行前の実測として残す。

再現方法（当時）: ウォームアップ → `.venv/bin/python eval/run_eval.py`
（現在はハーネスへのシム）。

構成: calculator 3 問、unit_convert 2 問、kb_search 2 問、複合
チェーン 2 問、ツール不要の質問 1 問。各ラン最大 6 ステップ。
判定は「期待ツールが呼ばれたか」「引数が正しいか（calculator は
式を実際に評価して数値で照合、unit_convert は引数完全照合）」
「最終回答に期待語句が含まれるか」の 3 点。**単一の最良ランでは
なく、30 ラン全体の分布**を報告する。

| # | 質問 | 通過 |
|---|------|------|
| calc-1 | 123 * 45 + 6 | 3/3 |
| calc-2 | (17 + 25) * 3 - 8 | 3/3 |
| calc-3 | sqrt(144) + 27 | 3/3 |
| convert-1 | 10 km → mi | 3/3 |
| convert-2 | 100 °F → °C | 2/3 |
| kb-1 | 停止条件がなぜ必要か | 3/3 |
| kb-2 | calculator に eval を使うべきでない理由 | 3/3 |
| chain-1 | 12 * (3 + 4) と 5 km → mi の 2 件同時 | 0/3 |
| chain-2 | 5 km → mi してから 3 倍（依存チェーン） | 2/3 |
| no-tool | フランスの首都（ツール禁止） | 3/3 |

合計: **25/30**。`model_error` で終わったランは 0 件（インフラ
起因の失敗は混ざっていない）。

### 失敗 5 件の内訳（実測のまま）

- **convert-2 ラン 2（本物の失敗）**: unit_convert の引数が期待と
  一致せず、その後 calculator で計算し直して最終値 37.78 自体は
  正解だった。ツール使用が不正なため FAIL とした。
- **chain-1 全 3 ラン（判定側の問題を含む）**: 3 ランとも両ツールを
  正しい引数で 1 ターンに呼び、84 と「3.10686 マイル」を含む回答を
  返した。期待語句を「3.11」（丸めた値）にしていたため文字列照合で
  FAIL になった。実質的には正解であり、この 0/3 はモデルの失敗
  というより**評価側の語句設定の失敗**である。数値を後から
  ごまかさないため、測ったままの 0/3 を残し、この注記を付けた。
- **chain-2 ラン 2（本物の失敗）**: 依存チェーンの途中で値を
  取り違え、最終回答が 24.14（正解は約 9.32）になった。

### 注意（この数字の読み方）

- 30 ランは 2026-12-09 の 1 セッションで連続実行したもの。
  3B クラスの小型モデルは実行ごとにばらつくので、25/30 を安定
  した性能としては主張しない。別の日に回せば分布は動く。
- 評価前にサーバー再起動とウォームアップを済ませてある。
  コールド状態のタイムアウトや接続エラーはインフラ側の失敗で
  あってモデルの成績ではないため、本結果には含めていない
  （今回は model_error 自体が 0 件だった）。
- 決定的な正しさの担保は ScriptedModel による pytest 側が担う。
  こちらはモデル依存のばらつきを含む実地の分布である。
- ラン単位の明細は `eval/last_run_summary.json` にある。

## 応用例: 旅行エージェント（examples/travel_agent.py、2026-12-09 に 1 回実行）

別プロジェクト（langgraph-mcp-travel-agent）の MCP サーバー 2 つ（travel-live /
travel-local、FastMCP）を本ランタイムの手書き MCP クライアントで
接続し、天気・駅の路線・経路・予算の 4 件を 1 回の質問で処理した。

**起きたこと（実測のまま）**:

- 両サーバーの 6 ツールがブリッジ経由で登録され、モデルは
  1 ターン目に要求された 4 ツールを**正しい引数で並列に**呼んだ。
- 4 ツールとも成功した。天気も今回はレート制限に当たらず、
  東京の予報（最高 12.3°C / 最低 8.3°C / 降水確率 100%）が返った。
- ステップ 2 でモデルの一時エラーが 1 回起き、ランタイムの
  リトライで回復して最終回答に到達した（所要はサーバー起動と
  モデル時間を含めて約 5 分）。
- 予算（1 人 2,500 円、2 人合計 5,000 円）と天気の数値は
  ツールの返値と一致していた。
- **ただし最終回答の要約には 3B モデルの捏造が混ざった**:
  station_lines が返した 7 路線に、返値にない東京メトロ副都心線を
  1 本足して 8 本と答えた。また経路の第 1 レッグはツール返値では
  都営大江戸線（新宿→新御徒町、15.9 分、7.78 km）だったのに、
  回答では丸ノ内線の区間として記述され、第 2 レッグや運賃の
  記述も返値と食い違う。「ツールが正しく動くこと」と「小さい
  モデルが結果を忠実に要約すること」は別の問題だという実例に
  なった。

## 応用例: 旅行エージェント再実行（接地検証コンポーネント適用後、2026-12-09）

`examples/travel_agent.py` を改修した: 主ランはランタイムの接地
検証（`src/grounding.py`、旅行側に二重実装は無い）を retry
モードで実行し、第 2 フェーズとして動的 enum（`enum_from` で
ツール返値の路線名に束縛）付きの構造化出力ランを追加した。

**起きたこと（実測のまま）**:

- 4 ツールとも並列に正しく呼ばれ全て成功した。天気も今回は
  レート制限に当たらず（最高 12.3°C / 最低 8.3°C / 降水確率
  100%）。ステップ 2 でモデルの一時エラーが 1 回起き、リトライ
  で回復した。
- 初回の要約への接地検証は **12/14**。未接地は「東京都営新宿線」
  「東京都営大江戸線」の 2 件——ツール返値は「都営新宿線」
  「都営大江戸線」で、モデルが頭に「東京」を付けた名称変形は
  帳簿に無い文字列として検出された（捏造というより名称の
  取り違えだが、「返値に無い文字列」を区別なく落とすのがこの
  検証の仕様）。
- フィードバックを受けて書き直した最終回答は **12/12 で全接地**。
  ただし書き直しは 2 本の都営線を直すのではなく**落とした**
  ため、最終回答の路線リストは 5 本になっている。
- それでも残った問題: 英語の経路説明には誤りが残った
  （"Tokyo Metro Meguro Line"、"Tsukuba Express Sengoku Line"
  という、返値に無い英語路線名と区間の取り違え）。接地検証の
  抽出対象は「線」で終わる日本語名と円・分・km 単位の数字で
  あり、英語の言い換えと "JPY" / "minutes" 表記は対象外で
  素通りした。README に明記した境界（検出できるのは「帳簿に
  無い主張」だけ）の実例そのものである。
- 構造化フェーズは station_lines を呼び、返値の 7 路線ちょうど
  の JSON を返して動的 enum を初回で通過した（output は返値と
  一致）。

## 応用例: ファイル調査エージェント（examples/file_research.py、2026-12-09 に 1 回実行）

ワークスペース jail 内の fixture 文書群から「総予算とその出典」と
「公開ベータのマイルストーン」を調べる課題。スクリプトモデル版は
テストで決定的に通過している。Ollama 実モデル版は**失敗した**:

- モデルは 1 ターン目に search_files を 2 回並列で呼んだが、
  クエリが「Project Ares total budget」「public beta milestone」
  という長文で、search_files は**部分文字列検索**のためどちらの
  行にも一致せず、両方とも「no matches」になった。
- モデルは短いクエリで再試行せず、そのまま「ワークスペース内に
  情報は無い」という誤った結論で終了した（stop_reason 自体は
  final_answer）。
- 教訓は 2 つ: 部分文字列検索はモデルの自然なクエリ習慣と
  相性が悪い（kb_search のトークン重なり方式との対比）、そして
  3B モデルは「見つからない」を受けて探索を立て直す力が弱い。
  どちらも実測として残す。

## 応用例: ファイル調査エージェント再実行（検索フォールバック導入後、2026-12-09）

`search_files` にトークン重なりフォールバック（完全一致 0 件時）
を入れた後の再実行。前回の失敗クエリそのもの
（"Project Ares total budget"）は単体テストで `docs/budget.txt`
を近似一致の最上位として返すことを確認済み。

- 今回の実モデルは短いクエリ（"Project Ares" / "public beta"）
  を使い、どちらも完全一致で当たったため、**フォールバックは
  発動しなかった**。
- 結果は**部分成功**: 公開ベータ = M2 (2027-01) は正しく
  答えたが、総予算 4200 USD は `docs/budget.txt` を読んで
  いたのに最終回答に含めなかった。2 問中 1 問の取りこぼし
  として実測のまま残す。

## 履歴: 初回スイート（3 問 × 1 回、2026-12-09 先行実施分）

> 以下は拡張前の初回結果。そのまま残す。実施方法は拡張版と同じ
> （ウォームアップ後に実行）。

| # | 質問 | 期待ツール | 実際の呼び出し | 引数 | 最終回答 | 判定 |
|---|------|-----------|----------------|------|----------|------|
| calc | 123 * 45 + 6 を計算せよ | calculator | calculator | `expression="123 * 45 + 6"`（正確） | 「5541」を含む（正解） | PASS |
| convert | 10 km は何マイルか | unit_convert | unit_convert | `value=10, from_unit="km", to_unit="mi"`（正確） | 「約 6.21 マイル」（正解） | PASS |
| kb | なぜエージェントに停止条件が必要か KB を検索せよ | kb_search | kb_search | `query="why do agents need stop conditions?", top_k=1`（妥当） | stop-conditions 文書の内容を要約（妥当） | PASS |

合計: **3/3**（ツール選択・引数・最終回答の 3 点とも一致）。

注意: これは 1 回だけ走らせた結果である。3B クラスの小型モデルは
実行ごとにツール呼び出しの成否がばらつくことが知られており
（同種の評価を別プロジェクトで繰り返した際も回ごとに変動した）、
**3/3 を安定した性能としては主張しない**。現在の主結果は冒頭の
最終版ハーネス実行（29/30）を参照のこと。

## 堅牢化ラウンド（2026-12-09、同日後半）

全項目を決定的テスト付きで実装。テスト総数は **157 件・全通過**
（従来 122 件）。追加したもの: 網羅率（coverage）チェックと
retry フィードバック、ハーネスの `coverage_rate` グレーダー、
軌跡の記録と再生（`RecordingModel` / `ReplayModel`）、MCP の
障害耐性（読み取りタイムアウト、EOF / broken pipe の正規化、
壊れた transport の fail-fast 化。途中で死ぬ／ハングする／
起動しない fixture サーバーで検証）、シード付きファズテスト
（計算機・スキーマ検証器・claim 抽出器。不変条件は「文書化
されたエラー経路の外では落ちない」こと）、使用量の積算と
推定トークン予算による停止（`budget_exceeded`、チェック
ポイント可能）、英語 claim の抽出（"<Name> Line" 形式と
JPY・minutes）とエイリアス経由の照合、および **未検証
（unverified）** という独立区分（接地率には数えない）。

新規テストが即座に捕まえた実バグが 1 件: "16 minutes" が距離
パターンにもマッチし、幻の "16 mi" claim が生まれていた。
単位パターンの末尾に ASCII 文字の否定先読みを入れて修正
（単純な `\b` では "7.78kmです" のような日本語に密着した
単位が壊れるため）。

### 実測: 旅行例の再実行（網羅率チェック有効）

`examples/travel_agent.py`。前回までの条件に加え、
`station_lines` の結果（新宿の 7 路線）から導出した
`required_points` と英語エイリアス表を設定して実行。

- 本実行の**最初の回答が全項目を通過**した: 接地 15/15、
  **網羅率 7/7**（都営新宿線・都営大江戸線の両方を含む）。
  過去ラウンドで記録した「接地回避のための削除」は今回
  再現せず、書き直しは発生しなかった。正直な言い方は
  「網羅率チェックが直した」ではなく「チェックは有効で、
  欠落があればフィードバックされる状態だったが、今回は
  捕まえる欠落が無かった」。削除シナリオ自体はスクリプト
  テストで再現・検証済み（接地率 1.0 のまま網羅率 0.75、
  欠けた路線が missing として報告される）。
- 英語 claim の実測: 回答の散文は英語だったが路線名は
  日本語で書かれたため、**英語路線名の claim は発生せず**、
  エイリアス照合はライブでは未発動（単体テストでは検証済み:
  エイリアス経由で接地／対応先が帳簿に無ければ未接地／
  エイリアス自体が無ければ未検証）。英語の**数字** claim
  （運賃 452 JPY、合計 5000 JPY、23.2 minutes）は抽出され、
  ツール結果と照合して接地した。
- 既知の抽出範囲の残りが今回も見えた: 第 2 レッグの路線名が
  簡体字中国語で書かれ（つくばエクスプレス常磐新线）、
  「線」で終わる日本語パターンでは抽出されず、検証も警告も
  されなかった。英語の帰属取り違えと同じ境界クラスとして
  記録する。
- 実行まわり: Ollama が 2 回ひっかかったが上限付きモデル
  リトライが吸収（step 1 で 1 回、step 2 で 2 回）。天気の
  取得は今回は成功。本実行の使用量: モデル呼び出し 2 回、
  推定 1,123 トークン、壁時計約 504 秒（大半はこの VM 上の
  3B モデルのリトライと待ちであり、チェック処理の時間では
  ない）。構造化フェーズも 7 路線全てを正しい JSON で返した。

### 実測: Ollama 実カセットの記録

`eval/record_cassette.py`（先にウォームアップ probe を行い、
失敗時はインフラ扱いで何も記録しない）で「電卓ツールで
123 * 45 + 6 を計算せよ」を実モデルで実行。モデルは
calculator を 1 回呼び、「…is 5541.」と回答した。カセット
（`eval/cassettes/ollama-calc-1.json`、2 往復）は pytest が
**完全オフライン**で strict 再生する（リクエストが記録と
完全一致すること、ツールが実際に再実行されることを確認）
テストとして組み込み済みで、通過している。

### ハーネスについての注記

`eval/tasks.json` の kb-1 / kb-2 に `coverage_rate` グレーダーを
追加した（必須項目が明確に定義できるタスクのみ）。保存済みの
当時の `eval/baseline.json` / `eval/report.md` はこのグレーダー追加
より前のものなので、次回のライブスイート実行はベースライン
再生成までは 29/30 と直接比較できない。本ラウンドではライブ
スイートの再実行は行っていない（ライブ枠は旅行例の再実行と
カセット記録に使った）。
