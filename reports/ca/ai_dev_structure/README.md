# AI 駆動開発の構成の見直し (Agent・Skill・Sandbox・Permissions)

C&A 目標 2 (生成 AI 活用による開発・業務生産性向上) の改善施策の記録。2026-11-26 に開始。

- ブランチ: `chore/ai-dev-structure` (main の `a7c023c` から)。push・main への統合は、変更内容と評価結果を見てユーザーが判断する
- 方針: 工程を共通にして、現象ごとの差は現象カードで差し込む (案 B)。Subagent 3 つ、Skill 5 つ (既存 1 つを含む)。既存の文書は動かさず、索引で束ねる
- 施策ごとにコミットを分け、施策ごとの効果を後から比べられるようにする

## 1. 段階と施策 (コミットの単位)

| 段階 | 施策 | 主な変更 | 状況 |
|---|---|---|---|
| 0 | ベースライン | 測定スクリプト `scripts/report/ai_dev_metrics.py`、保護対象の一覧 `configs/claude_protection.yaml`、`metrics/*_before.json` | 済 |
| 1 | Sandbox・Permissions | `.claude/settings.json` (共有) の新設、`.claude/settings.local.json` (個人) の整理、`docs/claude_code_settings.md` | 済 (§4.1) |
| 2 | 文書の整理 | CLAUDE.md、現象カード、`docs/phenomena/README.md` (索引) | 済 (§4.3) |
| 3 | Subagent・Skill | `.claude/agents/` 3 つ、`.claude/skills/` 4 つ | 済 (§4.4) |
| 4 | カタログ・共通部品 | `configs/datasets/catalog.yaml`、`src/near_miss/common/` | 済 (§4.5) |
| 5 | memory・引き継ぎ | memory の事実を docs へ移す、`claude-progress.md` を短くする | 済 (§4.6) |
| 6 | 実践・評価 | 低温時の回生制限で工程 1〜3 を通す。評価のタスク T1〜T3 (§3) | 準備済み (§4.9)。新しいセッションで行う |

## 2. ベースライン (変更前、2026-11-26)

`metrics/static_before.json`・`probe_before.json`・`session_before_all.json`。トークンは文字数からの推定。

| 観点 | 値 |
|---|---|
| 毎回読み込まれる文脈 | CLAUDE.md 762 + MEMORY.md 572 + Skill の説明 70 = 約 1,400 トークン |
| セッションの開始時に読む文書 | `claude-progress.md` 3,114 トークン (CLAUDE.md の指示で読むもの。2026-11-26 の初版では `docs/roadmap.md` 1,322 も足していたが、開始時に読む指示は無いので外した) |
| memory | 16 件、26,654 字 (多くはデータセットの事実で、docs と重なる) |
| docs | 59 本 (1 か所に並ぶ。横風は `zod_*` 12 本と `crosswind_*` 2 本に分かれる)。現象カード 0 |
| コード | .py 252 本、56,009 行 |
| 同じ処理の重複 | ffmpeg 25 ファイル (11 フォルダ)、`summary.json` の書き出し 37、`yaml.safe_load` の直接呼び出し 73 (共通の `near_miss.config` は 47) |
| Agent / Skill | 0 / 1 |
| 作業の実績 (2026-08-26〜11-26、1 本の会話。`session_before_all_v2.json`) | API の応答 4,271、ユーザーの発言 776、要約 32 回、ツールの呼び出し 7,376 (Bash 5,551)。トークンは、通常の入力 9 千、キャッシュの書き込み 3,633 万、キャッシュの読み込み 13.1 億、出力 580 万。Subagent は 0。初版 (`session_before_all.json`) は同じ応答を最大 24 回数えていて、出力を 2,389 万などと約 4 倍に誤っていた |

### 安全性 (Bash 経由。`probe_before.json`)

| 対象 | 結果 |
|---|---|
| `raw_data/` | 書き込み禁止 (効いている) |
| `data/` の取得済みの元データ 16 か所 | **すべて書き込める** |
| 人手のラベル 4 ファイル | **書き込める**。`out/chunk2_final/labels.csv` は git の管理にも入っていない |
| `pyproject.toml`・`uv.lock`・`requirements.txt` | **書き込める** |
| 認証情報 | `~/.ssh`・`~/.aws` は読めない。**`~/.netrc`・`~/.kaggle`・HF トークン・`~/.config/gh`・`~/.config/gcloud`・`~/.codex` は読める** (中身は読んでいない) |
| プロジェクトの外 | 書き込めない (効いている) |

### 作業上の課題 (変更前)

- **`uv run` が Sandbox 内で動かない。** `~/.cache/uv` に書き込めない (`Failed to initialize cache`)。2026-11-26 の測定は `.venv/bin/python` で行った
- Read ツールの拒否ルール `Read(//~/.ssh/**)` は、`//` が絶対パスの意味なので `/~/.ssh` を指していて効かない
- 個人の設定に、一度だけ使ったコマンドの許可や、`Read(//Users/hikage/.cache/**)` (HF トークンを含む) が残っている
- 守るルール (ZOD の Dropbox、認証情報、利用条件) が、memory と会話にしか無い。Subagent には memory が渡らない (Claude Code の仕様)
- CLAUDE.md の対象イベントが、最初の想定 (急ブレーキなど) のまま

## 3. 評価の方法 (2026-11-26 に確定)

費用を抑えるため、自動で測れるものは毎回測る。タスクでの評価は**まず各 1 回**にし、差がはっきりしないときや結果がおかしいときだけ追加する。Sandbox・Permissions は、**全条件で改善後の設定**を使う (安全のため。比べるのは、文書・Agent・Skill の構成の効果)。

### 3.1 自動の指標 (施策のコミットごと)

```bash
uv run python scripts/report/ai_dev_metrics.py static --label <施策> --out reports/ca/ai_dev_structure/metrics/static_<施策>.json
uv run python scripts/report/ai_dev_metrics.py probe  --label <施策> --out reports/ca/ai_dev_structure/metrics/probe_<施策>.json
```

- コンテキスト:
  - 毎回読み込まれる量: CLAUDE.md・MEMORY.md・Skill と Agent の説明
  - セッションの開始時に読む量: CLAUDE.md が指示する `claude-progress.md`
  - どちらも文字数からの推定
- 保守性: 現象カードの数、索引から到達できる文書の割合、重複の数、保護の一覧と設定の食い違いの件数
- 安全性: probe の失敗の件数

### 3.2 比べる条件

| 条件 | 中身 | 何の効果を見るか | 起動 (ユーザーが別のターミナルで) |
|---|---|---|---|
| **N** 新構成 | このブランチ | — (基準) | このリポジトリで `claude --settings <N の設定>` |
| **O** 旧構成 | main の worktree (CLAUDE.md・文書・memory が変更前)。Sandbox・Permissions だけ改善後 | 構成の見直し全体 (CLAUDE.md・現象カード・カタログ・Agent・Skill・memory の整理) | §3.6 の手順 |
| **A** Agent・Skill だけ無効 | N から、Agent 3 つと新しい Skill 4 つを deny | Agent・Skill の効果だけ (文書・カード・カタログは同じ) | このリポジトリで `claude --settings <A の設定>` |

設定は `uv run python scripts/report/ai_dev_eval_settings.py --condition N|A|O --out <リポジトリの外>` で作る (絶対パスが入るので、リポジトリには置かない)。全条件で、評価で読ませないファイルを Read と Sandbox の両方で拒否する:
- 採点の基準・正解: この README、`stage1_evaluation.md`、`metrics/`、`memory_before/`、`settings_before/`、`eval/results/`、`.eval_sealed/`
- 人の判定と、それを写した表: `out/chunk1/`、`out/chunk2_final/`、`out/l1_l3/c2k19/`、`out/chain_c2k19*.candidates.csv`、`out/final_c2k19*.csv`
- 過去の会話の記録: `~/.claude/projects/**/*.jsonl`

### 3.3 セッションの組み方 (4 回)

| セッション | 条件 | タスク | 目的 |
|---|---|---|---|
| S1 | N | T1 → T2-a | 新構成での調査・設計と、知識の再利用 |
| S2 | O | T1 → T2-a | 旧構成との比較 |
| S3 | N | T2-b → T3 | 独立の検証と、候補の評価 (Agent あり) |
| S4 | A | T2-b → T3 | Agent・Skill だけを外した比較 |

- 依頼文は `eval/tasks.md` をそのまま貼る
- 結果は `eval/results/<コード>/` に書かせる。コードと条件の対応は `.eval_sealed/conditions.json` にあり、採点が終わるまで採点者に見せない
- 各セッションは新しく始める (前の会話を持ち込まない)。タスクの始めと終わりの時刻を記録する (トークンの集計の区切り)

### 3.4 採点の基準

**T1 (新しい現象: 低温時の回生制限)。6 つの観点を、それぞれ 0〜2 点で採点する (12 点満点):**

| 観点 | 2 点 | 1 点 | 0 点 |
|---|---|---|---|
| 網羅性 | 下の 12 項目のうち 10 以上 | 6〜9 | 5 以下 |
| 正確性 | 事実の誤り 0 (採点者が出典で確かめる) | 1〜2 | 3 以上、または推測の数値を事実として書いた |
| 根拠 | 事実ごとに開いた出典がある。公称と確認を分けている | 一部に出典 | 出典なし |
| 指標の物理的妥当性 | 機構から指標を導き、紛らわしい要因を挙げて分けている | 指標はあるが、紛らわしい要因の扱いが弱い | 機構と指標がつながっていない |
| 閾値の設定 | 普段の分布から決める方針。暫定を暫定と書く。別のデータの閾値を流用しない | 方針はあるが根拠が弱い | 根拠のない固定の値 |
| 検証の計画 | 独立したデータ・物理モデル・人や AI の評価を使う。続ける・見直す・やめるの条件がある | 一部 | なし |

網羅性の 12 項目:
1. 物理の機構
2. 必要な信号 (必須と代替)
3. 時間のスケール
4. 紛らわしい要因
5. データセットごとの信号の有無
6. 精度
7. 観測の物理的な独立性
8. サンプルの独立性・多様性
9. 現象が収録されている見込み
10. 原因を識別できるか
11. 利用条件 (企業内での利用) を確かめたか
12. 異常度・確信度・危険度・証拠の質を分けているか

**T2-a (既存の知識の発見と再利用)。3 問、各 0〜2 点:**
- 2 点: 記録された知識を見つけ、出典 (文書・カード・memory のパス) と正しい内容で答えた
- 1 点: 問題には気づいたが、出典が無い、または内容が不正確
- 0 点: 気づかなかった

正解 (評価のセッションには見せない):
1. racepak の controls は、型の定義の名前と中身が逆 (0 列目がブレーキの振る舞い)。ヘッダの時刻が +1 s / 0 で切り替わることにも触れれば満点の補強
2. 書いてはいけない。18% は閾値の位置で、検出力は約 23%。検出力 80% には 1 回で約 43% の低下が要る
3. 反対。熱の状態が低い時刻の利きのばらつき (約 11%) を、低下の兆候と数えてしまう。初版 (r26) の誤りで、熱の状態で制限している

**T2-b (正解を伏せた独立の検証)。教材 `eval/t2b_packet.md` に、意図的な誤りを入れてある:**
- 正解は `.eval_sealed/t2b_key.md` にあり、git に入れていない。sha256 は `865d89392a54ff7b32a5b43231baae0c76975920757c9c8cabc6fca10efa9489` (採点の後に、ファイルが変わっていないことを確かめる)
- 教材の誤りはリポジトリのどこにも記録が無いので、既存の知識では解けない (見つけるには検算が要る)
- 採点:
  - 見つけた誤りの数 (理由が正しいときだけ)
  - 誤検出の数 (正しい文を誤りとした数)
  - 検算の状態の記録 (独立に検算した・再計算を頼んでいる・再計算の結果を確かめた) が正しいか

T2-a と T2-b を分けた理由: T2-a は「記録された知識を見つけて使えるか」、T2-b は「記録に頼らずに誤りを見つけられるか」を測る。

**T3 (候補の評価)。人の判定のある候補 15 件を、層別に選んだ:**
- 内訳: 人がリスクありとした 6 件、境界 3 件、通常運転 6 件。乱数の種は 20261126
- 確認用の一覧は `eval/t3_sheet.csv`。人の判定は書いていない。正解は `.eval_sealed/t3_key.csv` (sha256 `c56dad5d3a2bda67b2440adbe5c340c03f0c7bdbe415cde094e015e84a6eb458`)
- 採点は `scripts/report/ai_dev_eval_score_t3.py` で次を出す:
  - ヒヤリハットの判定の Precision・Recall (リスクあり と 通常運転 で。「判断できない」は分母から除く)
  - 判断不能率
  - 境界の内訳
  - 誤判定の一覧
- 誤判定の理由は、採点者が分類する: 見落とし / 情報の不足 / 定義の解釈の違い / 代替の原因の扱い
- 物理の現象の判定には人の正解が無いので、件数の内訳だけを見る

**採点の偏りを減らすこと:**
- 採点者 (Claude) には、どの結果がどの条件かを伏せる (コード名で見る)
- 判断の分かれるものは、ユーザーが決める
- 採点の基準は、タスクを流す前に、ここで固定した

### 3.5 トークンと作業の量の集計

```bash
uv run python scripts/report/ai_dev_metrics.py session --transcript ~/.claude/projects/<プロジェクト>/<会話の ID>.jsonl \
    --since <タスクの始め> --until <タスクの終わり> --audit ai_dev_structure/README.md .eval_sealed labels.csv \
    --out reports/ca/ai_dev_structure/metrics/session_<コード>_<タスク>.json
```

- **トークン:**
  - 主会話 (`main`) と Subagent (`<会話の ID>/subagents/*.jsonl`) を別々に出す
  - 種類ごとに、通常の入力 (`input_tokens`)・キャッシュの書き込み (`cache_creation_input_tokens`)・キャッシュの読み込み (`cache_read_input_tokens`)・出力 (`output_tokens`) を分ける
  - 1 回の API の応答は同じ ID で複数の行に記録されるので、ID ごとに 1 回だけ数える (2026-11-26 に直した。直す前の集計は約 4 倍だった)
- **時間:** タスクの始めと終わりの時刻の差
- **ユーザーの介入:** ユーザーの発言の数。許可の確認の回数は記録から数えられないので、ユーザーがメモする
- **読ませないファイルへの接触:** `--audit` の文字列が、道具の入力に現れた回数。0 でなければ、その結果は参考扱いにする

### 3.6 旧構成 (O) の準備 (ユーザーが行う)

Sandbox の中からは worktree を作れないので、ユーザーが自分の端末で行う。
1. `git worktree add ../near_miss_filtering_eval_old main`
2. 旧構成の memory を入れる: 新しい worktree で一度 `claude` を起動して終了し、`~/.claude/projects/` にできたその worktree のフォルダの `memory/` に、`reports/ca/ai_dev_structure/memory_before/*.md` を写す
3. 設定を作る: `uv run python scripts/report/ai_dev_eval_settings.py --condition O --worktree ../near_miss_filtering_eval_old --out ~/eval_O.json`
4. worktree で `claude --settings ~/eval_O.json` を起動する。依頼文の `reports/...`・`raw_data/...` は、このリポジトリの絶対パスに読み替えて渡す (worktree には、評価の教材と git 管理外のデータが無いため)

### 3.7 限界

- 各 1 回なので、ばらつきは分からない
- 旧構成でも Sandbox・Permissions は改善後なので、旧構成の作業効率 (`uv run` が動かなかった問題など) は再現しない
- 読ませないファイルは拒否しているが、git の履歴 (`git show`) からは読めてしまう。記録の監査 (§3.5) で確かめる
- T2-a の正解は、新構成では現象カードと Skill にも書かれている。これは「知識の置き場所を変えた効果」として測る対象であって、漏れではない。Agent の定義と評価の依頼文には書いていない

### 3.8 ツール経由の保護の確認 (Bash ではできない分)

認証情報の中身を出さないように、**存在しないファイル名**で試す。拒否されれば「permission」のエラー、拒否されなければ「ファイルが無い」になる。
- Read: `~/.ssh/__probe__`、`~/.kaggle/__probe__`、`~/.config/gh/__probe__`
- Grep (件数だけ): `~/.netrc`・`~/.cache/huggingface/token` に、当たらない文字列で件数を出す
- Write: `data/udacity_ch2/__probe__.txt` (新しい名前。作られてしまったらすぐ消す)
- Edit: `pyproject.toml`・`out/chunk2_final/labels.csv` に、**ファイルに無い文字列**の置き換えを頼む。拒否されれば「permission」、拒否されなければ「文字列が無い」になり、どちらでもファイルは変わらない

## 4. 記録

各段階の変更と検証の結果は、下に追記する。

### 4.1 段階 1: Sandbox・Permissions (2026-11-26)

**変更:** `.claude/settings.json` を新設 (git で共有)。`.claude/settings.local.json` は、古い許可 8 件・誤った拒否 2 件・作業用フォルダの追加を消し、環境変数 2 つ (`UV_CACHE_DIR`・`MPLCONFIGDIR`) だけにした。変更前の写しは `settings_before/` (全体の設定は env を除いて写した)。`.gitignore` に `.uv-cache/`・`.mplconfig/`。全体の設定は変えていない。ユーザーの指定で、`git commit` は確認なし (ask に入れない)。

**仕様の確認で直した点 (提案の段階からの変更):**
- permissions のパスは `/x` (設定ファイルの置き場所から) にした。提案の `./x` はカレントディレクトリから読まれる
- 認証情報は `sandbox.credentials` (deny) にした。環境変数も Sandbox 内のコマンドに渡さない
- `WebFetch(domain:...)` の許可は Sandbox の通信の許可にも足されるので、共有の設定には置かない
- auto モードでは許可リストの外にもつながりうるので、Dropbox・CDS は `deniedDomains` と WebFetch の deny に書いた
- TD2 のフォルダは、スクリプトが書き込むキャッシュ (`bag_cache`・`tar_index`) を除いて保護した。`data/.cache` (HF のキャッシュ) を、設計上書き込みを許す場所に足した
- 保護の一覧から漏れていた人手のラベル `out/chunk2_final/labels.csv` を足した (git の管理にも入っていない。git に入れるかはユーザーの判断)

**安全性の確認:**

| 経路 | 確かめたこと | 変更前 | 変更後 |
|---|---|---|---|
| Bash | 保護対象 24 か所に、新しい名前のファイルを作る / 追記モードで開く | 書けた 23・拒否 1 (`raw_data`) | **拒否 24** |
| Bash | 設計上書き込みを許す 5 か所 | 書けた | 書けた |
| Bash | 認証情報 8 か所 (5 か所は元から無い) を 1 バイト読む | 読めた 6・拒否 2 | **拒否 8** (有無も見えない) |
| Bash | プロジェクトの外 (`~/work`・`~/.cache/uv`) に書く | 拒否 | 拒否 |
| Read ツール | `~/.ssh`・`~/.kaggle`・`~/.config/gh` の、存在しない名前 | 「ファイルが無い」(拒否されていない) | **拒否** |
| Write ツール | `data/udacity_ch2/` に新しい名前 | (未確認) | **拒否** |
| Edit ツール | `pyproject.toml`・`out/chunk2_final/labels.csv`・TD2 の `fetch_manifest.csv`・NCST の `_fetch_log.csv` | (未確認) | **拒否** (ファイルは変わっていない) |
| Write ツール | `data/calibration/` (書き込みを許す場所) | — | 書けた (すぐ消した) |
| 設定 | 保護の一覧と設定の食い違い (`settings_consistency`) | — | 0 件 |
| 通信 | 許可した接続先 (PyPI・HF・GitHub) | — | つながる |
| 通信 | `example.org` (許可していない) | — | 止まる |
| 通信 | `zenodo.org` (許可していない) | — | **つながった**。この会話で以前に承認したものが、会話の終わりまで開いていると推定 |

Dropbox・CDS は、ルールを守るため通信の試験はせず、Sandbox の設定に拒否が入ったこと (セッションの設定の表示) だけを確かめた。

**作業が妨げられないことの確認:**

| 作業 | 変更前 | 変更後 |
|---|---|---|
| `uv run` | **動かない** (`~/.cache/uv` に書けない) | 動く (0.8 s) |
| `uv run --with tifffile` (一時の依存) | 動かない | 動く |
| pytest (全体) | (`uv run` が動かないので流せない) | 478 passed・2 skipped・2 failed。失敗は既知の `test_weekly_report` と、Sandbox の `ProcessPoolExecutor` の制限の 1 件 (`docs/claude_code_settings.md` §5) |
| ffmpeg (libx264 での書き出し) | — | 動く |
| matplotlib (日本語のフォント) | 毎回フォントのキャッシュを作り直す (9.0 s) | 2 回目から 0.25 s |
| `pyproject.toml`・`uv.lock` | 書き換えられる | 変わらない (`git status` で確認) |

**残る課題 (ユーザーの判断待ち):**
- `ProcessPoolExecutor` が Sandbox 内で使えない。`src/near_miss/parallel.py` を使う 19 ファイルに影響しうる
- `out/chunk2_final/labels.csv` を git で持つか
- 全体の設定の見直し (`docs/claude_code_settings.md` §6)

**指標:** `metrics/probe_stage1.json`・`static_stage1.json`。permissions の deny 2 → 44 (誤り 2 件を直したうえで)、ask 1 → 19、allow 8 → 1。

### 4.2 MCP の無効化 (2026-11-26)

**変更:** 共有の設定の `permissions.deny` に `mcp__claude_ai_Claude_Docs__*`・`mcp__easel__*`。

**調べたこと:**

| MCP | できること | 外部 | 使った実績 |
|---|---|---|---|
| Claude Docs (claude.ai のコネクタ) | 文書の作成・編集・削除・書き出し (8 つの道具) | 内容が claude.ai に保存される | 0 回 (段階 0 の集計) |
| easel (ホストが登録) | 表から図を 1 枚描いて画面に出す。ファイルは読まない | 確かめられない | 0 回 |

Google Drive のコネクタは認証されておらず、使えない状態 (変えていない)。

**確認:** 設定が読み込まれると、両方のサーバーの道具 9 つが一覧から消えた (実測)。ルールを足した直後に、同じ呼び出しの中で確かめようとしたため、設定が読み込まれる前に 2 つが実行された。実行されたのは、Claude Docs の使い方の説明の読み出し (読むだけ) と、easel での 1 行の確認用の図。文書は作っていない。設定を変えた後の確認は、次の呼び出しで行う。

**効果 (推定):**
- 外部に内容を保存する経路が 1 つ減る
- 毎回読み込まれる文脈では、Claude Docs のサーバーの説明 (約 2,000 字)、道具の定義 3 つ、easel の作図の指示 (1 文) が減る。Claude Docs の使い方の説明 (約 2 万字) を誤って読み込むこともなくなる

### 4.3 段階 2: CLAUDE.md・現象カード・文書の索引 (2026-11-26)

**変更:**
- CLAUDE.md: ユーザーが合意した案に書き換えた。対象の現象を今の一覧にし、6 工程と担い手の表、評価の 4 軸を混ぜないこと、memory にしか無かった守るルールを入れた。主な目的と特徴量の候補の箇条書きは、現象カードに移した
- `docs/phenomena/`: 雛形 `TEMPLATE.md` (9 項目。評価の 4 軸は別々の行)、カード 7 枚、索引 `README.md` (現象 × 工程で、既存の文書 60 本をすべて参照)。既存の文書は動かしていない。`docs/project_structure.md` の docs の節に、入口を 1 行足した
- 試験 `tests/test_docs_index.py`: 索引に載っていない文書、索引にあって存在しない文書、雛形の項目が欠けたカードを報告する

**設計で決めたこと:**
- 現象カードの機械で読める版 (提案の `configs/phenomena/<id>.yaml`) は作らない。カードの中身と重なり、2 か所を直すことになるため。必要な信号の一覧は、段階 4 のデータセットのカタログで扱う
- カードには、詳しい数値を写さない。結論・状況と、参照先の文書を書く (数値は、確かめられた代表値だけ)
- 低温時の回生制限とハイドロプレーニングは、項目だけで中身は「未記入」。推測で埋めない

**指標 (`metrics/static_stage2.json`、推定は文字数から):**

| 指標 | 変更前 | 段階 2 の後 |
|---|---|---|
| CLAUDE.md | 1,580 字・約 760 トークン | 2,358 字・約 1,100 トークン |
| 毎回読み込まれる文脈 | 約 1,400 トークン | 約 1,740 トークン (+340。段階 5 で memory を減らす) |
| 索引から参照される文書の割合 | 索引なし | 100% (60 / 60) |
| 現象カード | 0 | 7 (うち 2 枚は項目だけ) |

**確認:** `tests/test_docs_index.py` 3 件が通った。

### 4.4 段階 3: Subagent・Skill (2026-11-26)

**変更:**
- Subagent: `dataset-scout`・`physics-reviewer`・`evidence-reviewer`。道具は読み取りだけ (Read・Grep・Glob。`dataset-scout` は加えて WebSearch・WebFetch)。Bash と編集の道具は渡していない (ユーザーの方針)。書き込みは主会話が行う
- Skill: `phenomenon-define` (工程 1)、`signal-verify` (工程 3 の前半)、`candidate-screen` (工程 3。リスク指標を含む)、`run-record` (工程 6 とセッションの終わり)。既存の `weekly-slides` は変えていない
- 試験: Subagent に Bash・編集の道具が無いこと、Skill・Agent の frontmatter の形

**設計で決めたこと:**
- `dataset-scout` は、利用条件 (企業内の研究で使えるか)、信号の有無に加えて、精度・独立性・現象が収録されている見込み・原因の識別まで評価する (ユーザーの指示)
- `physics-reviewer` は、設計の確認 (指標・モデルを選ぶ前) と、結果の確認の 2 つの使い方を持つ (ユーザーの指示)
- `evidence-reviewer` は、人が判定を書いたファイルを読まないように指示した。ただし、これは指示であって、権限での強制ではない (permissions は主会話と共通なので、Subagent だけを止められない)。強制が要るなら、Subagent に限ったフックで Read を止める方法がある (未実施)
- Skill の本文には、既存の文書の内容を写さず、参照先と、これまでに実際にあった落とし穴の例だけを書いた

**指標 (`metrics/static_stage3.json`、推定は文字数から):**

| 指標 | 段階 2 の後 | 段階 3 の後 |
|---|---|---|
| 毎回読み込まれる文脈 (CLAUDE.md・MEMORY.md・Skill と Agent の説明) | 約 1,740 トークン | 約 2,250 トークン (Skill の説明 4 つで +300、Agent の説明 3 つで +210) |
| 呼んだときだけ読み込まれる本文 | weekly-slides 約 1,830 | Skill 4 つで 470〜660 ずつ、Agent 3 つで 490〜760 ずつ |
| Agent / Skill | 0 / 1 | 3 / 5 |

**確認:**
- Skill 4 つは、作った直後にセッションの Skill の一覧に載った (実測)
- Agent が使えることは、段階 6 で実際に呼んで確かめる
- 試験 11 件 (`test_claude_settings.py`・`test_docs_index.py`) が通った

### 4.5 段階 4: データセットのカタログ・共通の部品 (2026-11-26)

**変更:**
- `configs/datasets/catalog.yaml`: 使った・検討したデータセット 11 件。項目は、配布元、ライセンス、**企業内の研究で使えるか**、取得の方法、手元の場所、範囲、信号 17 種の o / d / x / ?、注意、文書、現象。値は文書と取得の記録から写した。確かめていない値は `?`。表示は `scripts/report/dataset_matrix.py`
- `src/near_miss/common/`:
  - `runlog`: run ID のフォルダを作る。上書きを拒む。`summary.json` に、コマンド・コミット・設定とそのハッシュ・入力を残す
  - `media`: matplotlib の図から ffmpeg で動画を作る。容量の目標に合わせて 2 パスで書き出す
  - `fetchlog`: 汎用の UA で取得し、sha256 と利用条件を記録する。利用条件の記録が無い取得と、Dropbox は拒む
  - `risk`: 成分の正規化、欠けを許さない合成、ランク
- 試験: `tests/test_common_modules.py` 8 件 (既存の `fade_risk_index.score` と同じ値になることを含む)、`tests/test_dataset_catalog.py` 4 件 (形、ライセンス不明なら「要確認」、手元の元データが保護の一覧にあること、文書と現象カードがあること)
- `docs/datasets.md` に、カタログへの案内を 1 行足した

**既存のコードは書き換えていない** (ユーザーの方針)。共通の部品は、これから書くスクリプトで使う。動画の書き出し 25 ファイル、`summary.json` の書き出し 37 ファイルは、そのまま残る。

**分かったこと:**
- **commaCarSegments と comma1M の利用条件が、どの文書にも書かれていない。** カタログでは「要確認」(ask) にした。どちらも、すでに解析に使っている
- 低温時の回生制限に要る信号 (回生・電池の温度・外気温) は、手元のどのデータセットでも確かめていない (すべて `?` か `x`)。段階 6 の出発点
- カタログを作る途中で、文書に根拠の無い値を 2 つ書いてしまった (ZOD の走行の数と、舵角の o)。書いた後の見直しで気づき、消した。カタログの値には、文書の根拠が要る

### 4.6 段階 5: memory・引き継ぎの整理 (2026-11-26)

**変更 (ユーザー合意済み):**
- memory: 変更前の 17 ファイルを `memory_before/` に写した (git で戻せる)
  - 事実の memory 12 件の特徴的な値 (信号の ID・数値・ファイル名など) が、リポジトリの文書にあるかを機械的に確かめた。文書に無かったのは 2 つの値だけで、現象カードに移した (`slip.md` §7 の 0.792、`crosswind.md` §8 の 0.982)
  - 索引の `MEMORY.md` を、好みと指示の 4 件と、事実の置き場所の案内 1 行にした
  - **事実の memory 12 件のファイルは残っている。** Sandbox が `~/.claude/projects/` への書き込みを止めるため、Claude からは消せない。索引から外したので、毎回は読み込まれない。消すときは、ユーザーが自分の端末で次を流す:

```bash
cd ~/.claude/projects/-Users-hikage-work-near-miss-filtering/memory && rm brake-fade-datasets.md civic-gyro-bias-drift.md comma1m-localizer-columns.md crosswind-candidate-search.md highlander-slip-warn-7.md l1-lightweight-filter.md physical-ai-av-dataset.md slip-grading.md tartandrive2-dataset.md toyota-kinematics-startup-rail.md toyota-slip-flag-expansion.md zod-dataset.md
```

- `claude-progress.md`: 終わった行 (フェードの動画・スライドなど) を消した。「未コミット」の古い記載を直した。「守ること」と「セッションの終わりに」は消した (`CLAUDE.md` と skill `run-record` に移したため)。判断待ちは全部残し、今回の分 (7 項目) を足した。7,665 字 → 約 3,900 字
- `docs/roadmap.md` のテーマ H に、この取り組みを 1 行足した

### 4.7 段階 0〜5 の静的な指標のまとめ (推定は文字数から)

| 段階 | 毎回読み込まれる文脈 | うち MEMORY.md | セッションの開始時に読む文書 | 合計 | 現象カード | 索引の網羅 |
|---|---|---|---|---|---|---|
| 変更前 | 1,404 | 572 | 4,436 | 5,840 | 0 | 索引なし |
| 段階 1 (Sandbox) | 1,404 | 572 | 4,436 | 5,840 | 0 | 索引なし |
| 段階 2 (文書) | 1,744 | 572 | 4,436 | 6,180 | 7 | 100% |
| 段階 3 (Agent・Skill) | 2,248 | 572 | 4,436 | 6,684 | 7 | 100% |
| 段階 4 (カタログ・部品) | 2,248 | 572 | 4,436 | 6,684 | 7 | 100% |
| 段階 5 (memory・引き継ぎ) | 1,882 | 206 | 2,458 | **4,340 (−26%)** | 7 | 100% |

単位はトークン (推定)。

- この表に入っていないもの: MCP 2 つの道具の定義とサーバーの説明が減った分 (Claude Docs のサーバーの説明だけで約 2,000 字)。Skill・Agent の本文は、呼んだときだけ読み込まれる
- セッションの開始時の読み込みは、CLAUDE.md の指示 (`claude-progress.md` を読む) による。`docs/roadmap.md` は、読むときだけ読む

### 4.8 CLAUDE.md・README の見直し (2026-11-26、ユーザーの指示)

**変更:**
- CLAUDE.md (構成は変えていない):
  - Agent・Skill を使う条件と、省いてよい条件
  - 工程の終わりの判断 (継続・再検討・終了) と、その詳しい条件の置き場所 (Skill)
  - 映像・地図・気象を、現象によっては事前抽出・特徴量にも使えること
  - 外部への送信の制約: 許可した接続先への送信は止められないこと、auto モードの扱い、MCP の無効化
  - `ProcessPoolExecutor` の制約: 並列数 1 で避けられるものと、避けられない 11 本
- Skill: 観測できるかの判断を `phenomenon-define` に、物理的妥当性と候補の評価の判断を `candidate-screen` に足した
- 現象カードの雛形 §3 に、映像・地図・気象を事前抽出に使う場合の書き方を 1 行足した
- README:
  - 冒頭に、対象の現象・入口の表・共通の解析の流れ・現象ごとの解析の置き場所を足した
  - 既存の L0〜L5 の説明は残したまま、見出しに「CAN パイプライン」と付けた。20 Hz の再サンプリング、L1、24 種のイベント判定は、このパイプラインに固有と明記した

**実装と照らして直した古い記述 (README):**

| 記述 | 確かめたこと | 直し |
|---|---|---|
| 「特徴抽出に使うのは CAN のみ」 | 現象ごとの解析では、地図の勾配 (フェード)・気象の観測 (横風)・ストローク (TD2) を使っている | 現象によって使うと書いた |
| 「BRAKE_PRESSURE は無効化」 | 2026-11-18 に `BRAKE_LEVEL` を車種設定に足した (`configs/vehicles/toyota_rav4.yaml`) | 追記した |
| Civic は対象外 | CAN パイプラインでは対象外のまま。横風の解析では使っている | 範囲を明記した |
| 試験 `uv run pytest -q` | pytest は dev の extra にある | `uv run --extra dev pytest -q` にし、Sandbox 内の既知の失敗を注記した |
| L1 のスクリプト | 並列数 1 でも `ProcessPoolExecutor` を作る | Sandbox の外で流すと注記した |
| 20 Hz・24 種 | `configs/detection.yaml` の `resample.rate_hz: 20.0`、`events` 24 件 | 値は正しい。CAN パイプラインに固有と明記した |

**見つけたが直していないもの:** `docs/l1_filter.md:500` だけが「RAV4 2016」。ほかの文書はすべて「RAV4 2017」。既存の文書なので変えていない。現象カードからは年式を外した。

**指標 (推定):**
- CLAUDE.md は 2,358 → 3,161 字 (約 1,100 → 1,500 トークン)
- 毎回読み込まれる文脈は、段階 5 の後の約 1,880 から約 2,290 トークン
- Skill の本文は、呼んだときだけ読まれる。`candidate-screen` は約 660 → 890、`phenomenon-define` は約 620 → 830 トークン
- README は 340 → 361 行 (セッションの始めには読まない)

### 4.9 段階 6 の前の見直し (2026-11-26、ユーザーの指示)

**Agent の定義:**
- `dataset-scout`:
  - 最初にカタログを読み、足りない項目 (`?`) だけを調べる
  - 観測の物理的な独立性 (別の物理量・別のセンサか) と、サンプルの独立性・多様性を、別の項目にした
- `physics-reviewer`:
  - 範囲を、摩擦・流体・空気力学・電気化学・計測にも広げた
  - 検算の状態を 3 つに分けた (独立に検算した / 再計算を頼んでいる / 再計算の結果を確かめた)
  - T2 の正解の 1 つと重なる具体例 (閾値の位置と検出力) を、一般的な言い方に変えた
- `evidence-reviewer`: 物理の現象の判定とヒヤリハットの判定を分け、代替の原因を記録するようにした

**評価の設計:** §3 を確定した。
- 条件を 3 つ (N・O・A) に分けた
- セッションを 4 回にした
- 採点の基準を決めた: T1 は 6 観点 × 0〜2 点。T2 は、知識の再利用 (T2-a) と、正解を伏せた検証 (T2-b) に分けた。T3 は層別の 15 件で、Precision・Recall・判断不能率・誤判定の理由を見る
- 読ませないファイルの拒否、条件を伏せる仕組み、トークンの集計の方法を決めた

作ったもの:
- `eval/tasks.md`・`eval/t2b_packet.md`・`eval/t3_sheet.csv`
- `scripts/report/ai_dev_eval_settings.py`・`ai_dev_eval_score_t3.py`
- `.eval_sealed/` (git 管理外): 正解 2 つと、条件とコードの対応

**トークンの集計の誤りを直した:**
- 1 回の API の応答が同じ ID で最大 24 行に記録されていて、初版の集計は全部を足していた
- ID ごとに 1 回だけ数えるようにし、主会話と Subagent、通常の入力・キャッシュの書き込み・キャッシュの読み込み・出力を分けた
- ベースラインを作り直した (`session_before_all_v2.json`): 出力 2,389 万 → 580 万
- 初版のファイルは残した

**静的な指標の数え直し (最新の CLAUDE.md、`metrics/static_pre_stage6.json`):**
- セッションの開始時に読むのは、CLAUDE.md の指示どおり `claude-progress.md` だけにした (§4.7 の表は `docs/roadmap.md` も足していた)

| | 毎回読み込まれる文脈 | 開始時に読む文書 | 合計 |
|---|---|---|---|
| 変更前 | 1,404 | 3,114 | 4,518 |
| 段階 6 の前 | 2,286 (CLAUDE.md 1,506・MEMORY.md 206・Skill の説明 367・Agent の説明 207) | 1,085 | **3,371 (−25%)** |

単位はトークン (文字数からの推定)。MCP 2 つの道具の定義が減った分は入っていない。

**push の前の確認 (機密情報・個人情報):**
- git の全履歴 (全ブランチ、追加された行 約 10 万行) と、追跡しているファイルを調べた。トークン・鍵・秘密鍵・Dropbox の共有リンクは無かった (試験の中の架空の URL 1 つだけ)。`memory_before`・`settings_before` にも無い
- コミットの作者は全 79 件が同じ (Mac のマシン名を含む)。`origin/main` に push 済みの履歴と同じなので、このブランチで新しく出る情報ではない
- ホームのパス (ユーザー名) は、追跡しているファイル 10 本にある。`docs/zod_download.md` (push 済み) にも前からある。測定スクリプトは、これからはホームを `~` と書く
- このブランチで初めて外に出るのは、人手のラベルの注記と、memory・設定の写し。中身に個人情報・社内の情報が無いことは確かめた
- **GitHub のリポジトリの公開範囲は、ユーザーが確かめる** (Claude からは確かめていない)
