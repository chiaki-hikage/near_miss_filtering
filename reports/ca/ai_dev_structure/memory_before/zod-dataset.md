---
name: zod-dataset
description: ZOD の利用の決まり (Dropbox リンクは Claude が扱わない) と、公式 CLI 0.8.0 の癖・信号の置き場所
metadata:
  node_type: memory
  type: project
  originSessionId: 34e33346-227d-446c-a6a7-3a98c80afe76
  modified: 2026-11-13T04:17:05.474Z
---

Zenseact Open Dataset (ZOD) は 2026-11 に利用申請が承認され、Dropbox の共有リンクで配布される。CC BY-SA 4.0。

**リンクの扱い (ユーザーの指示)**: 共有リンクは機密。Claude は要求しない・読まない・コマンドに渡さない (.env・履歴・ログ・一時ファイルからも取らない)。ダウンロードはユーザーが Claude Code の外の端末で行い、Claude はリンクを含まない手順の雛形だけを作る。手順は docs/zod_download.md、仕様は docs/zod.md。
**Why:** リンクが漏れると第三者に配布される。
**How to apply:** ZOD のデータが要るときは、ユーザーに取ってもらい、名前と大きさの一覧・`zod verify` の結果だけを受け取る。`-y` は勧めない。

CLI (`zod` 0.8.0) の癖 (ソースと一時環境で確認、2026-11-12):
- 基準の構成は zod==0.8.0 + dataclass-wizard==0.39.1 + typer==0.15.4 (ユーザーが実際に動かした版。一時環境で import・help・対話入力まで確認)。固定しないと dataclass-wizard 1.0.0 が入り import で落ちる
- 再実行: 大きさが同じファイルは取得も展開も飛ばす (hash は見ない)。小さいファイルは Range で続きを要求 (サーバーの応答は確かめない、実地は未確認)
- `zod verify` はファイルの有無だけ。未取得のストリームは 0% で出て、部分取得では黄色の Found xx% になる。レーダーは見ない
- 対話式の URL の入力は伏せ字にならず、確認の前の設定の一覧に `url:` が出る
- `--dry-run` は大きさを出さない。シーケンスの ID では選べない (アーカイブ名の語で除外するだけ)。mini は絞り込みが全部無視される
- 失敗したファイルがあっても「Download complete.」と出る

信号 (mini 2 シーケンスのデータで確認、2026-11-12。docs/zod_signals.md):
- 車両データ (vehicle_data.hdf5) はシーケンスの 20 s ではなく走行全体 (55〜98 分)。操作信号 約 98 Hz (舵角 rad 左が正、トルク N·m、方向指示器)、車両 IMU 約 49 Hz (横加速度は左が正・重力含む)。ヨーレートは無い、ピッチ角速度は全部 0、横速度は OXTS と合わない
- OXTS は 100 Hz で 50 s だけ (カメラの 5 s 前〜25 s 後)。angularRate は deg/s で z 下 (右回りが正)、y 右、加速度は重力を含む。poses は z 上で符号が逆。slipAngle (deg) がある
- 車両データと OXTS の時計は 0.03 s 以内で一致。カメラ (10.1 Hz、20 s) は画像との照合で ±1 s までしか確かめられない
- 単軌道モデルのヨー残差 (交差検証) 0.15〜0.24 deg/s で Civic と同程度。romeo の舵角の中立は約 4 deg ずれる
- 容量 (mini 実測 × 1,473): 構成 A 約 20 GB、カメラ 約 110〜120 GB。最初の見積もりは外れていた
- 解析は `uv run --offline --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1"` (プロジェクト環境に上乗せ。--no-project では matplotlib がオフラインで解決できない)

走行全体と検証 (2026-11-12、docs/zod_drive_validation.md・docs/zod_full_plan.md):
- ユーザーは ZOD を横風の主なデータセットにする方針 (NVIDIA より信号がそろうため)
- 車両データの satellite に走行全体の UTC と緯度経度 (約 1 Hz、誤差 3〜4 m、精度の列なし)。操作信号・IMU は 99.9% 連続
- 車両データだけの横加速度の残差は OXTS のヨー残差と合わない (相関 0.04〜0.44): ロールの重力成分と横滑りの変化が主。走行全体はふるい分けまで
- 舵角 → ヨーの遅れ 0.04〜0.06 s。OXTS の slipAngle は RTK のときだけ使える (000002 は不確かさ 1.2 deg)
- full 構成 A: 展開後 18〜37 GB、作業中の最大 24〜74 GB (推定。車両データは走行の長さに比例)
- 危険度と横風の可能性は別の指標にする (ユーザーの指示)

気象照合 PoC (2026-11-12、docs/zod_weather_poc.md):
- SMHI (CC BY 4.0、過去分は毎正時の 10 分平均と 1 時間の最大瞬間風速。1 分値は過去分なし) と DWD (CC BY 4.0、10 分値と最大瞬間風速の風向あり) は接続でき、取得は data/zod_weather/ に記録つき
- mini の OXTS の 50 s から 20 km 以内に観測所なし (21 km、28 km)。走行全体では最寄りの中央値 8〜15 km、10 km 以内の時間 27〜63%
- 観測所どうしの 10 分値の相関 0.35〜0.61、横風成分の幅 2〜4.5 m/s → 観測は正解ではなく強風の群分けに使う
- 検出限界は空力の作用点の仮定しだい (中立操舵点の近くなら 20 m/s でも見えない)

風の別の情報源 (2026-11-12、docs/zod_wind_sources_amv_era5.md):
- 2022 年の MSG AMV は Data Store に無い (CDR は 2019/2020 まで、MTG は 2025 から)。運用 AMV は Data Centre の注文の見込み (未確認)。ZOD の地点では 1 本が 80×160〜200 km の代表値で、10 m の横風の推定には使えない
- ERA5 (地点の時系列あり、u10/v10/u100/v100/fg10) と CERRA (5.5 km、15〜500 m の風) は CC BY 4.0、CDS の登録と API の鍵が要る。ERA5 を優先し、まず観測所と比べる PoC を提案 (未実行)

full 構成 A の Phase 1 (2026-11-12、docs/zod_full_inventory.md、out/zod/full_inventory/20261112_r2):
- ユーザーが取得済み (sequences 24 GB + アーカイブ 12 GB)。1,473 件・177 走行・170 時間、4 台 (uniform・sierra は mini に無い)
- OXTS の 50 s は同じ走行内で 25 s ずつ重なる (546 組)。重なりを除いた高速 (80 km/h 超)・直進は 131.6 分しかない。走行全体の高速・直進は 51 時間 (ヨーレートなし、ふるい用)
- 符号・単位は 4 台とも mini と同じ。舵角のゼロ点は車両ごと (quebec・sierra 約 1.7、romeo 3.8、uniform 6.0 deg) で、走行ごとにも 2〜4 deg 動く → 走行ごとに決める
- sierra の 2022-02 の 8 走行は車両データが OXTS より約 0.13 s 早い (時計のずれ)。8 走行はロール角速度が全部 0。衛星測位の品質の列は 2 通り (HDOP / 水平の標準偏差)
- ZOD の train/val は走行で分かれている。quebec には val の高速直進が無い → 閾値は車両ごとの走行 k 分割で決める
- Phase 2 以降はユーザーが Phase 1 の報告を確かめてから進める (ユーザーの指示)

full の Phase 2 (2026-11-12、docs/zod_full_screening.md、out/zod/full_screening/20261112_r6):
- ユーザーは Phase 3 の観測データの一括取得 (1〜1.4 GB) を保留にした。ERA5・CERRA も未取得
- sierra 2 月の約 0.11 s は時刻同期の誤差 (補正後の舵角→ヨーの遅れが他と同じ 0.026 s)。補正は走行ごとに横加速度の相互相関で
- 判定の対象 80 km/h 以上・直進は 126 分。重複除外後の候補 67 件、「ヨーの変化が先」は弱い 2 件だけ、持続型 12 件 (横風と路面の横断勾配を分けられない)
- OXTS の β は速度の標準偏差では異常を見つけられない (一部の区間で 15〜20 deg)。区間の |β| の中央値で確かめる
- Phase 3 は候補に絞れば約 260 MB (14 件)。5 件は取得済みの観測所から 30 km 以内

full の Phase 3 (2026-11-12、docs/zod_full_weather.md、out/zod/full_weather/20261112_r3、data/zod_weather/phase3/):
- ユーザーの許可で SMHI・DWD を 261.0 MB 取得 (39 観測所、68 ファイル)。既存の data/zod_weather/fetch_log.csv には書き足さず phase3/ に記録
- 持続型 12 件: 支持 3 (E0096・E0097・E0196)、反証 6 (06-13 の 5 件は横風が弱いか逆向き、2 件はロールの変化=勾配で説明)、不明 3。突発型 2 件は不明
- 一番強い横風の走行 (uniform 04-04) では、走行ごとのゼロ点補正 Δc が当て舵を吸収していた (補正前 +0.36 → 補正後 +0.06 deg/s)
- 横風の効果は物理の中央の仮定より 3〜10 倍小さい。OXTS の区間だけでの探索を続ける価値は低いと報告。提案は映像 2 シーケンス、Δc の分解、走行全体 (51 h) への拡張
- 山頂の観測所 (Brocken 1135 m) は除く (事後に足した規則)

映像の確認 (2026-11-13、out/zod/video_review/、docs/zod_download_images.md):
- 構成 A にカメラ画像は無い (mini の 000000・000002 だけ)。CLI はアーカイブ単位なので、画像 (blur) 全体 約 110〜120 GB (推定) を `--no-extract` で取り、必要なシーケンスだけ Claude が tar で取り出す方針。ユーザーの取得待ち
- 独自スクリプトへのリンク入力 (流しながら取り出す) は「リンクは公式 CLI とブラウザだけ」の決まりに反するので勧めない
- Phase 2 の in_camera の判定は広すぎた。検出区間で数えると、優先 6 件のうち 5 件 (E0096, E0196, E0082, E0004, E0148) はカメラより前に終わる
- scripts/zod/video_review.py: info.json の UTC で可変フレームレートの実時間 MP4。画像を取り出したら新しい run-id で流す

時刻の対応 (2026-11-13、docs/zod_time_alignment.md、out/zod/time_alignment/20261113_r1):
- カメラ・LiDAR・info・metadata・ego_motion.json は同じ 20 s。oxts.hdf5 は全件 50 s (カメラの 5 s 前〜25 s 後)、車両データは走行全体
- 時刻の変換は SDK と同じ。ego_motion.json は OXTS の補間と完全一致 (全件)。カメラは OXTS と約 ±1 s で合う (000000、±10 s 探索)
- 主な原因は解析側: Phase 2 の t_onset (半分まで戻った時刻、持続型では 1〜21 s 前) + duration_s を検出区間にした誤り。正しい区間は配列の位置 i0〜i1

時刻の定義の修正 (2026-11-13、承認済み、docs/zod_event_time_fix.md):
- scripts/zod/event_time.py に定義を集約: t_rise (推定開始、= t_onset)、t_exceed_start/end (閾値超過区間)、t_peak、打ち切りの印。区間は event_interval() だけで取る (旧い結果は拒む)
- tests/test_zod_event_time.py (10 件)。全体 459 passed
- 再実行: Phase 2 r7、Phase 3 r4、映像 r2。件数・仮説・判定 (支持 3・反証 6・不明 3+2) は不変。カメラと重なる注目候補 6→9、E0160 は映らない
- 映像の順: 000765 > 000675 > 000662 > 反証 3 本 > 000249

前方画像の取得 (2026-11-13、docs/zod_download_images.md 改訂):
- Academic Torrents の公開一覧で確認: Sequences の前方画像は images_front_blur.tar.gz 1 つ、140.76 GB (前の推定 110〜120 GB は誤り)。dnat 版は無い。CC BY-SA 4.0
- アーカイブの中は ID 順でない (oxts.tar.gz で確認) → 部分取得では足りない見込み。全体を --no-extract で取り、scripts/zod/extract_camera_images.py で 6 シーケンスだけ取り出す
- 方法 A (公式 CLI・Dropbox、勧める) と B (Torrent、リンク不要だがアップロードあり・シード数不明・クライアント未導入) を提示。ユーザーの取得待ち
- 6 シーケンス用の設定 configs/zod/front_video_review.yaml、出力 out/zod/front_video_review/
- Dropbox では画像が images_blur_000000_000490 / 000491_000981 / 000982_001472 の 3 分割 (ユーザー確認)。ユーザーが 000491_000981 (46.26 GB) を取得 (CLI の Dropbox クライアントを getpass で使う 1 ファイル取得のコマンドを案内)
- 映像のレビュー (out/zod/front_video_review/review.md): 横風を確定できた候補なし・反証が覆った候補なし。E0082・E0044 は閾値超過中に大型車・バンを追い越し/並走 → 追い越しの影響が新しい別原因の候補 (仮説に未導入、別課題)。E0096/E0097 は開けた平地の直線

保存先は raw_data/zod/、コードは scripts/zod/、設定は configs/zod/、出力は out/zod/。

関連: [[dataset-download-legitimacy]], [[physical-ai-av-dataset]], [[crosswind-candidate-search]]
