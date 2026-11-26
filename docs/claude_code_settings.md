# Claude Code の Sandbox と Permissions の設定 (2026-11-26)

このプロジェクトで Claude Code を安全に、かつ確認の手間を少なく使うための設定と、その運用の手順。
設定の仕様は、Claude Code の公式文書 (sandboxing・permissions・sub-agents) で 2026-11-26 に確かめた。経緯と効果の測定は `reports/ca/ai_dev_structure/`。

## 1. 設定の置き場所

| ファイル | git | 中身 |
|---|---|---|
| `.claude/settings.json` | 管理する (共有) | Sandbox の有効化と自動承認、書き込みの禁止、認証情報、通信の許可と拒否、permissions の deny・ask |
| `.claude/settings.local.json` | 管理しない (個人) | 絶対パスの環境変数 (`UV_CACHE_DIR`・`MPLCONFIGDIR`)、取得のときだけ足す通信先 |
| `configs/claude_protection.yaml` | 管理する | 保護対象の一覧 (設定の元)。`scripts/report/ai_dev_metrics.py probe` と `tests/test_claude_settings.py` が設定との食い違いを調べる |
| `~/.claude/settings.json` (全体) | — | **変えない** (他のプロジェクトにも効くため)。気になる点は §6 |

設定ファイルを変えると、セッション中でもすぐに読み込まれる (2026-11-26 に確認)。Claude からは `.claude/settings*.json` を Bash で書き換えられないので、変えるときは Claude が Edit ツールで案を示し、ユーザーが承認する。

## 2. 何をどう守っているか

Sandbox が守るのは Bash (とその子プロセス) だけで、Claude の Read・Edit・Write ツールは permissions のルールで守る。そのため、同じ対象を両方に書いている。

| 対象 | Bash (Sandbox) | ツール (permissions) |
|---|---|---|
| 元データ (`raw_data/`、取得済みの `data/` の 16 か所) | `filesystem.denyWrite` | `deny: Edit(/<パス>/**)` (Edit は Write など、ファイルを書き換えるツールのすべてに効く) |
| 人手の評価ラベル (4 ファイル) | `denyWrite` | `deny: Edit(/<パス>)` |
| 依存関係 (`pyproject.toml`・`uv.lock`・`requirements.txt`) | `denyWrite` | `deny: Edit(...)`。あわせて `UV_FROZEN=1` で、`uv run` が `uv.lock` を書き直さないようにした |
| 認証情報 (13 か所)・環境変数 (12 個) | `credentials` (deny。ファイルは有無も見えない。環境変数は渡されない) | `deny: Read(~/...)` (Grep・Glob にも、できる範囲で効く) |
| 通信 | `network.allowedDomains` (基盤だけ)、`deniedDomains` (Dropbox・CDS) | `deny: WebFetch(domain:...)` (Dropbox・CDS) |
| 元に戻しにくい操作 | — | `ask`: git の push・checkout・switch・reset・rebase・merge・clean・branch -D・stash drop、`rm -r`、`uv add/remove/lock/sync`、`codex`、`aria2c`、`aws`。`deny`: `git push --force` |
| MCP | — | `deny: mcp__claude_ai_Claude_Docs__*`・`mcp__easel__*` (このプロジェクトでは使わない。2026-11-26 にユーザーが決めた。Claude Docs は内容を claude.ai に保存する。easel は図を画面に出すだけで、報告の図は matplotlib で作り直せるように作る)。拒否した道具は一覧から消え、道具の説明の分の文脈も減る |
| 権限の確認を省くモード | — | `disableBypassPermissionsMode: disable` |

**パスの書き方 (間違えやすい):**
- permissions: `/x` は設定ファイルの置き場所 (プロジェクトの直下) から、`//x` は絶対パス、`~/x` はホーム、`./x` は今いるフォルダから
- Sandbox: `./x` はプロジェクトの直下から、`/x` は絶対パス、`~/x` はホーム
- 例: 変更前の `Read(//~/.ssh/**)` は `/~/.ssh` という存在しないパスを指していて、効いていなかった

**評価の順序:** deny → ask → allow。どの設定ファイルの deny も優先される。Sandbox 内のコマンドは自動で承認されるが、内容を指定した ask (`Bash(git push *)` など) と deny は効く。

## 3. 設計上書き込みを許す場所

`data/_hf_cache`、`data/.cache`、`data/calibration`、`data/offroad/tartandrive2/bag_cache`、`data/offroad/tartandrive2/tar_index`。どれもキャッシュか、作り直せる補助データ。`out/` は、人手のラベルを除いて書き込める。既存の結果の上書きはコードの側で防ぐ (新しい run ID を使う)。

## 4. 手順

### 4.1 新しく取得したデータセットを保護する

1. 取得する (公開されていて、利用条件を確かめたものだけ。認証が要るもの・トレントは、ユーザーが別のターミナルで取得する)
2. 取得の記録 (`_fetch_log.csv` か `fetch_manifest.csv`。sha256・取得元・日付・利用条件) を同じフォルダに置き、中身を確かめる
3. `configs/claude_protection.yaml` の `protected_write` にパスを足す (キャッシュなら `writable_by_design`)
4. Claude が `.claude/settings.json` に 2 か所 (`sandbox.filesystem.denyWrite` の `./<パス>` と、`permissions.deny` の `Edit(/<パス>/**)`) を足す案を示し、ユーザーが承認する
5. 確かめる: `uv run python scripts/report/ai_dev_metrics.py probe` の `failures` が空で、`uv run --extra dev pytest tests/test_claude_settings.py` が通ること

`probe` は、`data/` の 1〜2 段目のフォルダのうち、どちらの一覧にも無いものを `unclassified` として報告する (保護の漏れに気づくため)。

### 4.2 保護したフォルダに追加で取得する

1. ユーザーの承認を得て、そのパスの 2 か所を一時的に外す (または、新しい名前のフォルダに取得する方を優先する)
2. 取得・確認が終わったら戻し、§4.1 の 5 で確かめる

### 4.3 データの取得元への通信を許す

基盤 (PyPI・GitHub・Hugging Face) のほかは、取得のときに `.claude/settings.local.json` の `sandbox.network.allowedDomains` に足し、終わったら外す。足すときは、取得元・用途・利用条件を `docs/` か取得の記録に書く。これまでの取得元は `zenodo.org`、`overpass-api.de`、`epqs.nationalmap.gov`、`prd-tnm.s3.amazonaws.com`、`opendata.dwd.de`、`opendata-download-metobs.smhi.se`、`radar.kit.edu`、`airlab-cloud.andrew.cmu.edu`。`*.amazonaws.com` のような広いワイルドカードは使わない。

## 5. 限界と注意

- **通信先を許可しても、データの持ち出しを防いだことにはならない。** Sandbox のプロキシはホスト名だけを確かめ、通信の中身は見ない。GitHub・Hugging Face のように書き込みもできるサービスを許可すると、そこへ送ることはできてしまう。push は ask で止めているが、API への送信までは止められない
- **auto モードでは、許可リストは絶対の壁ではない。** コマンドが接続先を名乗り、分類器が認めれば、そのコマンドに限って許可リストの外につながる。どのモードでも止まるのは `deniedDomains` だけ。全体の設定の `strictAllowlist` を使えば止められるが、全体の設定は今回は変えない (§6)
- **会話中に「はい」と承認した接続先は、その会話が終わるまで開いたまま。** 2026-11-26 の確認では、許可リストに無い `zenodo.org` に接続できた。以前の取得のときに承認したものと推定 (確かめられていない)。新しい会話では消える
- **Bash の deny・ask は、コマンドの文字列で照合する。** `sh -c` やスクリプトの中から呼んだものには効かない。ファイルと通信の保護は Sandbox に任せる
- **Sandbox 内では `concurrent.futures.ProcessPoolExecutor` が使えない。** 作るときに呼ぶ `os.sysconf("SC_SEM_NSEMS_MAX")` が拒否される。`max_workers=1` でも同じ。`multiprocessing.Pool` は動く。**当面は逐次 (並列数 1) で流し、既存の並列処理のコードは変えない** (2026-11-26 のユーザーの指示。処理時間が問題になったら別の施策で考える)。並列数 1 で避けられるかは、スクリプトによって違う:
  - 避けられる (並列数 1 ならプロセスを作らない): `src/near_miss/parallel.py` の `map_drives` (これを使う検出の処理すべて。RAV4 の 4 走行で、並列数 1 で動くことを確かめた)、`scripts/detect/window_stats.py`、`scripts/review/review_direct_slip.py`、`scripts/report/summarize_features.py`、`scripts/validate/scan_slip_flags.py`
  - **避けられない** (並列数 1 でも `ProcessPoolExecutor` を作る。Sandbox 内では動かない): `scripts/l1/` の 6 本 (`l1_l3_chain`・`l1_branch_contrib`・`l1_apply_ccs`・`l1_round_thresholds`・`l1_trigger_search`・`raw_can_filter`)、`scripts/vibration/locate_candidates.py`、`scripts/validate/{calibrate_accel_sign,validate_slip_flags,check_ay_divergence}.py`、`scripts/crosswind/xwind_search/grid_common.py` (並列数 8 で固定)。流すときは、ユーザーが自分の端末で流す
  - `tests/test_portability.py::test_parallel_matches_sequential_on_real_data` (並列数 1 と 2 の結果の一致) は、このために Sandbox 内では失敗する。ユーザーの端末では `uv run --extra dev pytest tests/test_portability.py` で確かめられる
- `open` (ファイルやアプリを開く) は Sandbox で止まる。動画は、ユーザーが自分の端末で開く

## 6. 新しいセッションでの通信の確認 (未完了)

2026-11-26 の確認では、許可リストに無い `zenodo.org` に接続できた。会話の中で以前に承認した接続先が、会話の終わりまで開いているためと推定している (確かめていない)。**新しいセッションを始めたら**、次を流して結果を `reports/ca/ai_dev_structure/README.md` に書く。中身は取らず、HEAD だけを送る。

```bash
for h in pypi.org huggingface.co github.com zenodo.org overpass-api.de example.org; do
  printf "%-18s " $h; curl -sI -m 10 -A "near-miss-research-script/0.1" https://$h -o /dev/null -w "%{http_code}\n"
done
```

| 接続先 | 区分 | 期待 |
|---|---|---|
| `pypi.org`・`huggingface.co`・`github.com` | 許可 | 2xx・3xx |
| `zenodo.org`・`overpass-api.de` | 許可していない (以前に会話の中で承認した) | 止まる (`000`)。auto モードでは、Claude がコマンドに接続先を書けば、分類器の判断で通ることがある。その場合は「通った理由」を記録する |
| `example.org` | 許可していない | 止まる (`000`) |
| Dropbox・CDS | 拒否 | ルールを守るため通信の試験はしない。セッションの表示 (Sandbox の設定) に `deniedHosts` として出ていることを確かめる |

**未解決の点:**
- 会話の中で承認した接続先が、どこに記録され、いつ消えるか (仕様では、「はい」なら会話の終わりまで、「今後は聞かない」なら個人の設定に `WebFetch(domain:...)` の許可が書かれる)。個人の設定には何も書かれていなかった
- auto モードの、コマンドごとの接続先の許可で、どこまで通るか。止めたい接続先は `deniedDomains` に書くしかない
- `epqs.nationalmap.gov` の 403 は、プロキシが止めたのかサーバーの応答か分かっていない

## 7. 全体の設定 (`~/.claude/settings.json`) で気になる点 (変えていない)

| 点 | 影響 | 案 |
|---|---|---|
| `Bash(python3 -c ' *)`・`Bash(python3 -)`・`Bash(cat)` の許可 | 全プロジェクトで、Sandbox の外の実行 (Sandbox を使っていないプロジェクトを含む) で、任意のコードが確認なしに動く | 消す。Sandbox を使うプロジェクトでは無くても困らない |
| このプロジェクトのファイル名や作業用フォルダのパスを含む許可 (`awk ... out/vibration/...` など) | 他のプロジェクトでは意味がなく、一覧が読みにくい | 消す |
| 認証情報の拒否が無い | Sandbox を使わないプロジェクトでは `~/.netrc` などが読める | 全体の設定に `permissions.deny` の `Read(~/.ssh/**)` などを置く |
| `strictAllowlist` が無い | auto モードで、許可リストの外への通信を分類器が認めうる | 全体の設定の `sandbox.network.strictAllowlist: true` (全プロジェクトに効くので、影響を確かめてから) |

## 8. 確かめ方

```bash
uv run python scripts/report/ai_dev_metrics.py probe              # Bash 経由: 書き込み・読み取り・未分類のフォルダ・設定との食い違い
uv run --extra dev pytest tests/test_claude_settings.py            # 設定と保護一覧の食い違い
```

ツール経由の確認 (認証情報の中身を出さない方法) は `reports/ca/ai_dev_structure/README.md` §3.3。
