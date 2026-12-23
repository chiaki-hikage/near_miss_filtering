# 作業の引き継ぎ (claude-progress.md)

セッションをまたいで作業を続けるためのメモ。「次に開いたときにすぐ要ること」だけを書き、終わった項目は消す (履歴は git に残る)。長期の状況は `docs/roadmap.md`、現象ごとの状況は `docs/phenomena/README.md`、守ることは `CLAUDE.md`、セッションの終わりの手順は skill `run-record`。

最終更新: 2026-12-09

## 今の状態

- ブランチ: `chore/ai-dev-structure` (main の `a7c023c` から。AI 駆動開発の構成の見直し)。**push・main への統合はユーザーが判断する** (変更内容と評価の結果を見てから)
- 試験: Sandbox 内の `uv run --extra dev pytest` で 2 件が失敗する。どちらも今回の構成変更による回帰ではない (`reports/ca/ai_dev_structure/stage1_evaluation.md` §3)
  - `test_weekly_report.py::test_build_follows_outline`: 試験の期待値が古い (主文の「■」)
  - `test_portability.py::test_parallel_matches_sequential_on_real_data`: Sandbox 内で `ProcessPoolExecutor` が使えない
  - (2026-12-17 に確認) `test_portability.py` の 2 件: `scripts/electrical/{vw,toyota}_eps_event_plot.py` の `/Users/` の直書きと、`src/near_miss/story_video.py` の matplotlib のトップレベルの import (以前の電気・電子系の作業で入った。未修正)
  - (2026-11-27 に 1 回) `test_vlm_perf.py::test_runner_meter_counts_every_request` が全体で流したときだけ失敗。単独では 4 回とも通る (順番か時間に依存する見込み。原因は未確認)
- **未コミット** (2026-11-27〜28 の低温時の回生制限の作業): カード・`docs/tum_bmw_i3.md`・`docs/cold_regen_tum_physics.md`・`docs/cold_regen_prius_signals.md`・`configs/cold_regen/`・`scripts/cold_regen/`・`scripts/validate/{validate_tum_i3_signals,check_tum_i3_power_grade}.py`・`src/near_miss/io/{tum_i3,rlog_signals}.py`・`src/near_miss/common/stats.py`・保護とカタログの追記・集計スクリプトの修正 (`ai_dev_eval_trace.py`)。`.claude/settings.json` の差分はユーザーが足した保護 (TUM i3・Bolt)。コミットはユーザーが頼んだときだけ
- Sandbox 内では `ProcessPoolExecutor` を使うスクリプト 11 本が動かない。並列数 1 で流すか、ユーザーの端末で流す (`docs/claude_code_settings.md` §5)

## 進行中

| 項目 | 状態 | 次の一手 | 参照 |
|---|---|---|---|
| AI 駆動開発の構成の見直し | 段階 0〜6 済。S1・S2 を評価し (`eval/scores_S1_S2.md`)、評価の仕組みの修正・Subagent の定義の追記・ai-dev-auditor の導入まで済み。S3〜S5 は保留 (再開の手順は README §3.3) | 実業務 (低温時の回生制限) を通じて、構成と監査の有効性を確かめる。工程の区切りで `docs/ai_dev_audit.md` の手順で監査する | `reports/ca/ai_dev_structure/README.md` §4.11・§5 |
| 低温時の回生制限 (実業務) | カード r5。候補は種類 1・2 に分ける。i3 の層 2 → 3 は保留。Prius の信号を確認済み (`docs/cold_regen_prius_signals.md`: FDRVREAL・BRAKE_FORCE・ペダル・アクセル 0x245・レーダーが使える、0x3CB の仮説は合わない)。Bolt EUV は 200 セグメントを取得して確かめ、回生の量・ワンペダル・先行車の距離が無いので使わない (2026-11-28) | ユーザーと決めた方針 (2026-11-28): 候補は種類 1 (低温が原因と確認・推定) と種類 2 (原因不明の回生不足) に分け、原因の確信度と危険度を別に持つ。温度が無いことで有用な場面を除かない。別の車の結果を組み合わせて個々の候補の原因を確定しない。i3 の値 (減速の不足 0.2〜0.26 m/s²・余分な距離 約 3 m) は桁の参考値で、他の車種に当てはめない。BRAKE_FORCE・FDRVREAL は ECU の値 (測った力ではない)。最終成果物は、候補ごとに期待の減速と実際の減速・追加のブレーキ・先行車の距離と TTC・余分に進んだ距離を時系列で示す図 (Prius には映像が無い)。追加の物理調査・データセット探索は抽出と可視化に要るものだけ。**次:** Prius で種類 2 の候補の抽出の設計 (アクセルを離した区間の期待の減速と実際の減速、ブレーキの区間の摩擦の割合、追加のブレーキ、TTC、余分に進んだ距離) → physics-reviewer の設計の確認 → 抽出と可視化。工程 3〜5 の区切りで監査 (`docs/ai_dev_audit.md`、工程 1・2 の後の監査は済み、TUM i3 の物理と Prius・Bolt の信号の確認の後は未実施) | カード §7、`docs/cold_regen_prius_signals.md` §2 |
| ハイドロプレーニング (テーマ I) | カード r3 (`docs/phenomena/hydroplaning.md`)。試験取得と信号の確認は済み (`out/hydroplaning/20261202_r1`〜`r5`)。**VW MQB 系の全量 (8,457 件・11 GB) を 2026-12-02 に取得済み、候補の抽出 (r7・r9) と ZOD 17 本の確認 (r8) 済み** (ユーザーの承認。curl で取得し、取得直後に zstd を展開して確かめた。失敗 0、`.part` の残り 0)。ZOD の雨の高速 17 本 (映像の暫定の目視) を取り出し済み (`data/zod_rain_images/`) | 下の「ハイドロプレーニングの次の作業」 | カード §6・§7、`out/hydroplaning/` |
| 電気・電子制御の候補 (ACC の解除・引き継ぎ ほか) | 2026-12-08。車の電気・電子系の候補はすべて**一区切り** (候補の文書 §8・§8.1)。見た範囲で、車の電気・電子系の故障で挙動が変わり安全性が下がった場面は見つからない。後付けの装置 (openpilot) の停止で 116 km/h で操舵の支援と ACC が同時に外れた 1 場面は、ユーザーの指定で調査の対象に含め、現象カード `docs/phenomena/aftermarket_control_loss.md` を作った (同期した図 `out/electrical/20261208_r24`。根本の原因は断定しない)。PCS の静止物への警報 4 回 (`r22`) は認識の異常の参考候補として残す。11.0 V 未満の 60 本 (`r25`) に制御の異常は見えない (初めの集計の「6 本」は誤りで、実際は 61 本) | **2026-12-09 ユーザーの判断で電気・電子系の調査を終了**。正常な範囲内の過渡的な余裕の低下の予備調査 (`docs/electrical_transient_margin.md`、`out/electrical/20261209_r26`〜`r32`。physics-reviewer の設計の確認 (A) と結果の確認 (B) を反映) で、主なヒヤリハットの抽出の成果は無し。後付けの装置の CAN の通信の喪失 (116 km/h の場面と、走行中に装置の車側の CAN が止まった 2 場面) は、完全な故障に近く既存の故障の診断で検出されうるので**参考事例** (主な成果から除く。カード `aftermarket_control_loss.md` は保留)。操舵の指令の上限への張り付き 49 回 (37 台) は制御の余裕が無くなった**参考候補** (追加の解析はしない)。検出されなかった項目と、時間の分解能・信号の不足で観測できなかった項目は §6.3・§6.4 で分けた。未評価のまま残す項目は §6.5。panda の canState の番号と src は本ごとに入れ替わる。DBC の取得元 (opendbc のコミット 7ee5b97)・置き場・sha256 は `configs/electrical/dbc_sources.yaml`。トヨタの 4 本も 2026-12-09 にユーザーが `data/opendbc/` に写した (sha256 一致、設定のパスを直した) | `docs/phenomena/aftermarket_control_loss.md`、`docs/electrical_control_candidates.md` §8.1、`out/electrical/` |
| CAN の通信容量の限界と連鎖的な波及 (電気・電子系の追加の依頼、2026-12-15) | 機構・観測可能性・設計・実データの抽出・physics-reviewer の A と B まで済み (`docs/electrical_can_comm.md` §1〜§5、`out/electrical/20261215_r59`〜`r65`、設定 `configs/electrical/can_comm_survey.yaml`、スクリプト `scripts/electrical/can_comm_*.py`)。結論: 容量の限界から始まる連鎖は確認できない。欠落 → 制御の変化の候補は、送り手の停止・ECU 自身の乱れ・記録の側・物理層のエラー (Octavia の 1 件は整合) で説明できる。r61 は 2026-12-16 にユーザーの指示で削除。2026-12-16 追加調査 (§6、r66〜r68): パンダのエラーの計数はエラーの割り込みの回数 (ソースとデータで確認)、Octavia は src 2 の区間の通信の障害 → 車側・バス 1 への ACC のメッセージの途絶と転送の遅れ → ACC が可逆の故障を報告、と整合 (障害の源は判定できない。ACC の送り手はカウンタを進め続けた。車両の挙動の変化なし)、0x343 は 4 件が openpilot の取り消しの指令・6 件は運転者のブレーキが共通の原因。r69 で Octavia の時系列の図 (報告用)。2026-12-16 ユーザーの指定で、最終の件数の前に判定基準・抽出方式の確認と全量への棚卸し (`docs/electrical_full_plan.md`、r70・r71、physics-reviewer A の必須 5 を記録)。2026-12-16〜17 (ユーザーの決定 §0.2 による): 見逃しの確認 r76・一次 v2、全量の特徴量 r77・r78 (43,683 本、22.8 GB。許容の約 16 GB を超えた)、全量の一次 v2.1 r86 (2.81 %)・二次 r90 (有力 103 = b 40・c 63)・集計 r91、標本の外の見逃しの確認 r84 (AI の判定、確定版で有力の見逃しの上限 約 6 %)、968 は型 b の有力 (記録済み)。2026-12-17 追加: dos の電圧の印の修正で一次 v2.2 r93 (1,221 本・2.80 %)・二次 r94 (1,343 場面、有力 103)、イベントの表 r95 (詳細版・プレゼン用。暫定。plan §7.6)。2026-12-18: 標本調査だった 4 行 (HV のエンジン始動・低電圧・固着と舵角 2 系統・ABS と ADAS。輪速は除く) を全量にした (r96 表・r97 一次 v2.3・r98 二次・r99 イベントの表の第 3 版。新しい項目の印 0、合計は同じ。VW の dos の電圧も読めないので電圧の分母を tres に。plan §7.7)。ユーザーの次の指示 (規則の修正・VW の横の制御・二次の精度と独立の AI 評価・監査の提案の採用・最終成果物) は未着手。physics-reviewer の最終の確認を反映 (`docs/electrical_full_plan.md` §7.5)。**判断待ち: 全量を見た後の規則の変更の採否 (§7.5)、VW の横の制御を一次に入れるか (符号の確かめが先)、人の確認 (r84 の Q059・Q067・Q103 と、二次が有力にした S060・S027・C01・R5190)、監査の提案 (audit_log 2026-12-17)、容量 22.8 GB の扱い、r57 を消すか**。Octavia は 2026-12-16 にユーザーの判断で電気・電子系の候補に「参考」として加えた (ACC が 1.96 s 使えない状態。顕在化はしていない)。physics-reviewer の §6 の確認 (必須 6) を反映済み。未コミット | 未実施の追加: 締め切り越えの率 (間隔 ≥2T) の比べ、整数秒の除外を途切れ単位にすること、29 bit の ID の意味、9.43 s のバス 1 のエラーの理由 | `docs/electrical_can_comm.md` §4・§5 |
| 新しいセッションでの通信の確認 | 未実施 | 新しいセッションで `docs/claude_code_settings.md` §6 の手順を流し、結果を記録する | 同左 |
| 異常振動 (TartanDrive 2.0) の人のレビュー | レビューの準備まで完了。現行は `out/offroad/tartandrive2/20261118_r6`・`r7`・`r8`・`r9`・`r11`・`r13` | ユーザーがレビューして `review_result.csv` を書き出す → `td2_review_evaluate.py --review .../20261118_r7`。書き出したら、git の管理と保護の対象に足す | `docs/offroad_tartandrive2_review.md` |
| 週次報告 | 2026-W46 の原稿・変更点はある。構成案は未作成 | ユーザーが時期を指定するまで PPT は作らない (skill `weekly-slides`) | `reports/weekly/` |

## ハイドロプレーニングの次の作業 (2026-12-02 更新)

済み: VW 全量の取得・検査 (r6)、候補の抽出 (r7)、読み直し (r9)、ZOD 17 本の確認 (r8)、physics-reviewer の結果の確認 (B)、同じ車両の駆動系の応答との比較 (r10)、ZOD の短時間の挙動と映像の水の照合 (r11)。**継続の判断はユーザーに提示済み (2026-12-02)**。結果はカード §7 と各 README。

1. 雨の最上位の VW の候補 (Golf `434df3000c5d36ff/00000114--f8f36990f3/13`) の駆動トルクの過渡の切り分け: ギア (変速)・ACC の状態の信号を vw_mqb.dbc で探し、同じ車両の乾いた路面の同じトルクの増減でのすべりと比べる
2. 縦加速度が比力かの確認 (停車中の坂の値)
3. 文脈 (加減速・旋回) で除いた事象の中の、雨の候補の見直し (ハイドロプレーニングは加速・カーブで起きやすい)
4. ZOD の 17 本: 最大値の指標 (0.4 s の事象向け) と、映像での水たまりの区別。種類 C の可視化 (動画) の要否はユーザーと決める
5. 工程 3〜5 の区切りの監査 (`docs/ai_dev_audit.md`、項目 A4・C3・C4・C9・D3・E1〜E5)
6. 保護: `data/comma_car_segments_vw_refetch` を `.claude/settings.json` に足す (ユーザー)
7. 保留 (ユーザーの判断): ZOD の残りの画像 (約 94 GB)、OpenLKA、その他のデータセット

## 判断待ち (ユーザー)

電気・電子系の全量への移行 (2026-12-16、`docs/electrical_full_plan.md` §0・§6):
- 一次抽出の改善版 (r74、標本で和集合 3.13 %) の確認。確認の後に方法を固定し、全量の抽出 (r72 の一覧の残り 37,618 本、sandbox の中で 8 分割。r73 の実測で P1 45〜64 分・15.8 GB、通信 26〜37 分) へ
- 見逃しの確認の層・件数・工数の案 (r74 の README) の確認。実施はその後
- 968 を「型 b の有力」とする案 (r75 で自車の車線への進入を確認) の確認
- r57 (S069 の動画 v2) を消すか (前からの確認待ち)

電気・電子系のスライドの見直し (2026-12-11):
- 追加の調査項目 `docs/electrical_transient_margin.md` §8 (8.1 バス負荷の 0.1 s のスパイク、8.2 電圧・電流の瞬時の変化、8.3 運転者の不安定な操作の繰り返し、8.4 ADAS と運転者の入力の対立の影響、8.5 低コストの確認)。一覧と一括実行計画は `docs/electrical_additional_plan.md`。2026-12-11 に P0 (前提の確認) を実施 (`out/electrical/20261211_r48_additional_p0_probe`、計画の §3.6) し、physics-reviewer の設計の確認 (A) の要対応 5 点を反映。P1 (`r49`)・P2 (`r50`、計画の §3.8) まで実施。P3 (`r51`、計画の §3.9・§4.1) まで実施: 91 場面を evidence-reviewer の図の判定 + 主会話の数値の確認 (check A〜E) で判定し、余裕の低下と整合 21 (人の確認の前)。physics-reviewer の結果の確認 (B) の要対応 10 点を反映。dos の電圧は電池の電圧として読めない (0.13〜0.32 V) と分かり、P0 の記述を撤回。r52 (最終確認) と physics-reviewer の最終確認 (B) を反映: 有力 6 (S041 と ACC 5)・参考 11・判定不能 2 (S027・C01)。§8.3 の有力は 0。2026-12-11 に S041 の動画 (`out/electrical/20261211_r54_input_conflict_video_v2`、`input_conflict_v2`。r53 は削除) と S069 の動画は v3 (`out/electrical/20261213_r58_steer_conflict_video_v3`、`steer_conflict_v3`。v2 に、走行場面の想定の軌跡 (模式)・車間と車間時間・舵角速度とヨーレートの札と、主メッセージを足した)。r55 (v1)・r56 は削除、r57 (v2) は消すかがユーザーの確認待ち。r58 はユーザーの確認待ち。**次: ユーザーが代表事象の図と最終の分類を確かめ、スライドの構成と動画の場面を決める。その後、週次スライドの原稿の更新 (表の更新・6 枚目の削除・図 3 の標本数を 5,177 に) が残る**。r27 のウインカーの数え方の誤り (値 3 = なし を点灯に数えた) を見つけ、§8 に訂正を書いた
- スライド 1・3 の表の内容の確定 (ヒヤリハット事象・検出の条件・該当候補件数)、6 枚目の削除。outline はまだ直していない

AI 駆動開発の構成の見直し (2026-11-26):
- このブランチの push と main への統合
- memory のファイル 12 件の削除 (Sandbox からは消せない。索引 `MEMORY.md` からは外した)。消すコマンドは `reports/ca/ai_dev_structure/README.md` §4.6
- comma1M の利用条件 (企業内の研究で使えるか) が、どの文書にも記録されていない。カタログでは「要確認」 (commaCarSegments は 2026-11-27 にユーザーが利用可と判断し、カタログに記録した)
- 低温時の回生制限: (a) 既存の Prius の車種の設定のアクセル (0x2C1) が Prius に流れていない (正は 0x245) ことの扱い (既存の検出への影響は未確認)。(b) カタログに TUM i3 の項目を足すか・commaCarSegments の regen・battery_temp の注記を直すか (Prius は FDRVREAL・BRAKE_FORCE あり、Bolt は 200 件中 1 件だけ)。(c) `phenomenon-define` に「手元のデータは有無・周期まで、意味は signal-verify。判断に使ったスクリプトは out/ に残す」を足すか (監査の要改善)。(d) ロードマップにテーマを足すか
- 評価用の作業ツリー 5 つ (`../nmf_eval_S1`〜`S5`、それぞれ .venv あり) と、その memory・`~/.nmf_eval/` を消すか (S3〜S5 を再開するときは作り直す)
- `test_weekly_report.py` の期待値の修正 (小さな修正。構成変更とは別に)
- 全体の設定 (`~/.claude/settings.json`) の見直し (`docs/claude_code_settings.md` §7)
- `evidence-reviewer` が人の判定のファイルを読まないことを、フックで強制するか (今は指示だけ)
- GitHub のリポジトリの公開範囲の確認 (人手のラベルの注記を git に入れたため。push の前に)


ブレーキフェード:
- 実証のデータの確保の方法 (GR Cup の許可の問い合わせ・自前の計測・論文の著者への問い合わせ・CSU の J1939 320 MB の取得)
- PDR の CSV: MIT がデータに及ぶか確認できず、作者への問い合わせ (ユーザーが行う) を待つ
- Udacity の展開した bag (約 6.2 GB、`data/udacity_ch2/extracted/`) を残すか消すか (今は書き込み禁止で保護している)
- NCST の前方視点の CG に、Mapillary の実写を添えるか (CC BY-SA、社内の確認が要る)
- 安全上の影響の評価 (`docs/brake_fade_safety.md`) を、週次スライドに反映するか (未依頼)

異常振動:
- TartanDrive 2.0 の上位 5 件の長めの動画の範囲と組み合わせ。PVS は CC BY-NC-ND の確認まで保留。代わりの候補 A2D2 (CC BY-ND 4.0) を調べるか

横風:
- BDD100K の利用 (非商用ライセンスの範囲に入るか、3.9 GB)。**AI からは取得しない** (ユーザーがログインして得たリンクを渡す)
- `docs/crosswind_wind_data.md` の付録のコードをスクリプトにするか

構成:
- 構成の整理の提案 4・6・7: 保留 (`docs/project_structure.md` §5)

## ハイドロプレーニング: データセットの見直しと ZOD の縦方向のリスクの場面 (2026-12-04、済み・未コミット)
- 選定の見直し (dataset-scout 2 本、r22〜r24): comma2k19 は霧雨の痕跡だけ、A2D2 は乾いた路面、OpenLKA のサンプルは輪速なし (`docs/openlka_access.md`、申請はまだしない)。comma5k は保留、nuScenes は見送り (ユーザー)
- ZOD (r25〜r28): 縦の操作と要求 μ。動画 3 本 (000776・000771・000734、潜在的なリスク)。最新は r29 (000738 を追加して 4 本、右上はリスクの要因のランプ。アクセル開度は 0〜1 の比で、r27 で訂正)
- 判断待ち (ユーザー):
  - ZOD の画像のアーカイブ `images_blur_000000_000490.tar.gz` (約 46 GB、Dropbox なのでユーザーが取得) を取るか。000337 (2022-04-04、117 km/h から −5.5 m/s² の制動) と 000359 が入る
  - `.claude/settings.json` に新しい 4 つの data のフォルダの保護を足すこと (`configs/claude_protection.yaml` には足した)
  - 選定方針の変更 (phenomenon-define・dataset-scout・雛形) の適用。案は 2026-12-04 の会話。ユーザーは 3 点を採用し、本取得の条件を 3 点にすると指定
- 新しい run: r22〜r26 (`out/hydroplaning/`)。新しいデータ: `data/comma2k19_precip`・`comma2k19_wet_video`・`a2d2`・`openlka_sample`

## ハイドロプレーニング: 除外を外した評価 (2026-12-03、済み・未コミット)
- VW 46 件を除外せずに並べた (r14・r16・r19)。ZOD の水の区間と挙動の照合 (r15・r18。r17 は誤った題の版)。結果と限界は現象カード §7 と各 README
- 次にできること (ユーザーの判断): VW のエンジン回転数 (DBC で確かめる) で変速を見分ける (上位 2 件の代替説明)。ZOD 000773 を舵角の大きさで層に分けた比較。人による動画の確認
