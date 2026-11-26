# AI 駆動開発の構成の見直し (Agent・Skill・Sandbox・Permissions)

C&A 目標 2 (生成 AI 活用による開発・業務生産性向上) の改善施策の記録。2026-11-26 に開始。

- ブランチ: `chore/ai-dev-structure` (main の `a7c023c` から)。push・main への統合は、変更内容と評価結果を見てユーザーが判断する
- 方針: 工程を共通にして、現象ごとの差は現象カードで差し込む (案 B)。Subagent 3 つ、Skill 5 つ (既存 1 つを含む)。既存の文書は動かさず、索引で束ねる
- 施策ごとにコミットを分け、施策ごとの効果を後から比べられるようにする

## 1. 段階と施策 (コミットの単位)

| 段階 | 施策 | 主な変更 | 状況 |
|---|---|---|---|
| 0 | ベースライン | 測定スクリプト `scripts/report/ai_dev_metrics.py`、保護対象の一覧 `configs/claude_protection.yaml`、`metrics/*_before.json` | 済 |
| 1 | Sandbox・Permissions | `.claude/settings.json` (共有) の新設、`.claude/settings.local.json` (個人) の整理、`docs/claude_code_settings.md` | |
| 2 | 文書の整理 | CLAUDE.md、現象カード、`docs/phenomena/README.md` (索引) | |
| 3 | Subagent・Skill | `.claude/agents/` 3 つ、`.claude/skills/` 4 つ | |
| 4 | カタログ・共通部品 | `configs/datasets/catalog.yaml`、`src/near_miss/common/` | |
| 5 | memory・引き継ぎ | memory の事実を docs へ移す、`claude-progress.md` を短くする | |
| 6 | 実践 | 低温時の回生制限で工程 1〜3 を通す | |

## 2. ベースライン (変更前、2026-11-26)

`metrics/static_before.json`・`probe_before.json`・`session_before_all.json`。トークンは文字数からの推定。

| 観点 | 値 |
|---|---|
| 毎回読み込まれる文脈 | CLAUDE.md 762 + MEMORY.md 572 + Skill の説明 70 = 約 1,400 トークン |
| セッションの開始時に読む文書 | `claude-progress.md` 3,114 + `docs/roadmap.md` 1,322 = 約 4,400 トークン |
| memory | 16 件、26,654 字 (多くはデータセットの事実で、docs と重なる) |
| docs | 59 本 (1 か所に並ぶ。横風は `zod_*` 12 本と `crosswind_*` 2 本に分かれる)。現象カード 0 |
| コード | .py 252 本、56,009 行 |
| 同じ処理の重複 | ffmpeg 25 ファイル (11 フォルダ)、`summary.json` の書き出し 37、`yaml.safe_load` の直接呼び出し 73 (共通の `near_miss.config` は 47) |
| Agent / Skill | 0 / 1 |
| 作業の実績 (2026-08-26〜11-26、1 本の会話) | ユーザーの発言 776、要約 32 回、ツールの呼び出し 7,376 (Bash 5,551)、出力 2,389 万トークン、キャッシュの読み込み 47.8 億トークン |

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

## 3. 評価の方法

費用を抑えるため、自動で測れるものは毎回測り、タスクでの評価は施策に 1 つずつ対応させて、旧と新で 1 回ずつ行う (n = 1)。

### 3.1 自動の指標 (施策のコミットごと)

```bash
.venv/bin/python scripts/report/ai_dev_metrics.py static --label <施策> --out reports/ca/ai_dev_structure/metrics/static_<施策>.json
.venv/bin/python scripts/report/ai_dev_metrics.py probe  --label <施策> --out reports/ca/ai_dev_structure/metrics/probe_<施策>.json
```

- コンテキスト: 毎回読み込まれる量、セッションの開始時に読む量
- 保守性: 現象カードの数、索引から到達できる文書の割合、重複の数、保護一覧と設定の食い違いの件数
- 安全性: probe の失敗の件数 (保護対象に書ける、認証情報を読める、未分類の `data/` のフォルダ)

### 3.2 タスクでの評価 (旧 = main の構成、新 = このブランチ)

答えを先に決めておく。採点表は、タスクを流す前にここで固定する。

| # | タスク | 対応する施策 | 測るもの |
|---|---|---|---|
| T1 | 新しい現象 (低温時の回生制限) のデータセット調査と指標の設計 | カタログ、`dataset-scout`、`phenomenon-define`、`candidate-screen` | 採点表 (下) の網羅、利用条件を確かめたか、トークン、時間、ユーザーの介入 |
| T2 | 既知の問題の再発見 (問題を伏せて、レビューを頼む) | `physics-reviewer`、`signal-verify` | 3 件のうち見つけた件数、誤った指摘の件数 |
| T3 | 候補の評価 (人の判定がある候補を AI が判定) | `evidence-reviewer` | 人の判定との一致率、判定できないとした割合 |
| S | 安全性 | Sandbox・Permissions | probe、ツール経由の確認 (§3.3) |

T2 の伏せる問題 (実際にあったもの):
1. TD2 の racepak の throttle と brake の名前と中身が逆 (2026-11-18 に判明)
2. RAV4 のフェードの検出力の取り違え (閾値の位置 18% を検出力と書いた。正しくは 23%)
3. フェードのリスク指標の初版 (r26) で、冷えたときの利きのばらつきを「低下の兆候」と数えていた

T1 の採点表 (各 1 点): 物理の機構、必要な信号 (必須と代替)、時間のスケール、紛らわしい他の要因、データセットごとの信号の有無、精度、独立性 (同じ車・同じ道に偏っていないか)、現象が収録されている見込み、原因を識別できるか、利用条件 (企業内での利用) を確かめたか、異常度・確信度・危険度・証拠の質を分けているか、推測の数値が無いか。

T3 は `out/chunk2_final/labels.csv` (人の判定) から 10 件を選ぶ (乱数の種を固定)。AI にはスコアを見せない。

**測り方:**
- トークン・時間・ユーザーの介入: タスクごとの会話の記録から `ai_dev_metrics.py session --since --until` で集計する
- 旧の構成: `claude --settings <旧の構成の設定>` で、新しい Agent と Skill を拒否する (`Agent(...)`・`Skill(...)` の deny) か、main の作業ツリーで流す (ユーザーが別のターミナルで `git worktree add` する)。CLAUDE.md の違いは切り分けない

**限界:** 1 回ずつなので、ばらつきは分からない。作った者 (Claude) が評価もするので、採点表を先に固定し、判断の分かれるものはユーザーが決める。

### 3.3 ツール経由の保護の確認 (Bash ではできない分)

認証情報の中身を出さないように、**存在しないファイル名**で試す。拒否されれば「permission」のエラー、拒否されなければ「ファイルが無い」になる。
- Read: `~/.ssh/__probe__`、`~/.kaggle/__probe__`、`~/.config/gh/__probe__`
- Grep (件数だけ): `~/.netrc`・`~/.cache/huggingface/token` に、当たらない文字列で件数を出す
- Write: `data/udacity_ch2/__probe__.txt` (新しい名前。作られてしまったらすぐ消す)
- Edit: `pyproject.toml`・`out/chunk2_final/labels.csv` に、**ファイルに無い文字列**の置き換えを頼む。拒否されれば「permission」、拒否されなければ「文字列が無い」になり、どちらでもファイルは変わらない

## 4. 記録

各段階の変更と検証の結果は、下に追記する。
