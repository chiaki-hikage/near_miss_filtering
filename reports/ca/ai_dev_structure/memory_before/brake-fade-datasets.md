---
name: brake-fade-datasets
description: ブレーキフェード用のデータセットの適合性 (2026-11-18)。GR Cup はハッカソン限りの規約で使えない、NCST は CC0、Civic に未使用のブレーキの連続信号
metadata:
  type: project
---

2026-11-18 にブレーキフェードの候補抽出用のデータセットを調べた (docs/brake_fade_datasets.md)。

- Toyota GR Cup (Hack the Track): 前後の油圧・加速度・舵角・位置はあるが、Official Rules 15 条で「ハッカソンのためだけに使い、終了後は消す」。配布先 trddev.com/hackathon-2025/ は 404。GitHub の写しも使わない。使うには TRD の許可が要る (問い合わせはユーザーが行う)
- NCST 重量車 (Dryad/Zenodo、DOI 10.6086/D14H5C): CC0、17 MB、1 Hz の油圧 (psi) とブレーキの温度。温度は約 100 °C 低く測れていた可能性あり (報告書)。加速度・映像なし。T と CJC の列名が逆 (README)
- ZOD: ブレーキは on/off だけ。熱負荷の高い場面も少ない
- comma2k19 RAV4 (2026-11-18 追加調査): 0x224 バス 0 の byte4〜5 が制動の連続値 (41.4 Hz、踏まないと 0〜5、減速度と直線 R² 0.999)。opendbc の BRAKE_PRESSURE (start 43/12 bit) は位置違いで、docs/signals_rav4.md 2 章の「byte5 はカウンタ」は誤り (文書は未修正、ユーザー判断待ち)。openpilot の自動ブレーキでは上がらない (運転者側の油圧とみられる)。0x226 VSC1F06 (PMC・ABSACT・VSCACT) はバス 0 に無く、バス 1 の 0x226 はレーダーの並び
- comma2k19 Civic: 本プロジェクトで未復号だった 0x1A4 USER_BRAKE・0x1E7 BRAKE_PRESSURE1/2 がバス 0 に 50 Hz で流れる (単位不明)。USER_BRAKE は運転者だけ、BRAKE_PRESSURE1/2 は自動ブレーキでも上がる。0x1EA LONG_ACCEL は 0.1 m/s² 刻みだが輪速の微分と r 0.97 で使える
- PoC 段階 1 (2026-11-18、docs/brake_performance_rav4.md): BRAKE_LEVEL は物理単位不明の運転者側の制動操作量 (TSS2 の BRAKE_PRESSURE に近く、踏み込み量とは違う)。勾配は global_pose の速度の向きで (ASLP は目盛りが条件で変わる、加速度センサは制動中にピッチ 0.26 deg/(m/s²) が混ざる)。抵抗はアクセル 0 の時刻で当てはめると openpilot の駆動が混ざるので、制動中の時刻で模型と一緒に当てはめる。利きのばらつき 11%、1 回で見分けられる低下 約 18%。熱負荷の蓄積は comma2k19 に無い

**Why:** 使えないデータを選んだり、規約違反の写しを取ったりしないため。
**How to apply:** フェードの話では、まず Civic (取得なし) と NCST (取得の承認が要る) で熱負荷の推定と「利き」の推定を作る提案が出ている。ユーザーの承認を待つ。

関連: [[dataset-download-legitimacy]], [[zod-dataset]]

実現可能性の検討 (2026-11-18、docs/brake_fade_feasibility.md):
- NCST はユーザーの承認で取得済み (data/brake/ncst_hdv_brake/、md5 確認、温度の抜けは 10001・10002・0)。圧力×車速の 2 段の熱の模型が路上で 11〜21 °C の誤差。車速の減りだけの熱の指標は重量車で不成立
- 「18% の低下を識別可能」は誤りで訂正済み: 閾値の位置 (検出力 約 50% の想定)。抵抗を残した模擬では効き 17.5% 低下で検出力 23%、80% には 1 回で約 43%
- TSS2 の 0x226 BRAKE_PRESSURE は参照 DBC の PMC (0.02 MPa) の下位 9 bit。RAV4 2017 の BRAKE_LEVEL も同じ符号化のマスターシリンダ圧の可能性が高い (推定)
- commaCarSegments の rlog には GPS が無い (CAN・pandaStates・carParams だけ)
- 公開データに、熱負荷の高い実走行+ブレーキ圧+温度のものは見つからない。実証には GR Cup の許可か自前の計測が要る

追加調査 (2026-11-19、docs/brake_fade_datasets_round2.md):
- PDR の信号は MP4 内の ctbx/marl トラック (ExifTool 12.82+ の -ee で読める)。制動は BrakePos (%) だけ (1/255 刻みの連続値、差分記録)。圧・温度なし。映像付きの元 MP4 の公開は見つからない。a7v7/gm_pdr_analyzer (MIT) に C8 の PIR 周回の CSV 31 MB (映像なし)。
- 映像付きの第 1 候補は Udacity CH2_002 (MIT、トレント 4.4 GB、HMB_2 が峠越え)。dbw_mkz の brake_report/brake_info_report は CH3_002 で確認、CH2_002 は未確認。
- RACECAR は制動信号なし・NC、nuScenes CAN は NC、Wyoming CV の BSM は制限付き。
- Udacity CH2_002 は取得済み (2026-11-19、data/udacity_ch2/、MD5 一致)。HMB_2 の峠の下り 201 m でもブレーキの仕事は E300 最大 352 J/kg (100 km/h 停止 0.9 回分) と低い。位置エネルギーの 44% は駆動側の負のトルク。brake_torque_actual は Nm のままだと減速の約 73% しか説明しない (kb を実測で校正)。Xsens のピッチはカーブで振れるので勾配は高度から。docs/udacity_hmb_brake.md
- NCST の高速道路の走行: HEM の GPS は 136.85 分で切れる (直前は I-15 を南西へ)。高温の場面は Cajon Pass の下り 2 本 (峠 1,298 m、−4.6%/−4.1%) と推定 (地図 OSM + USGS EPQS、data/brake/ncst_route/)。IMU・舵角・ヨーレートは J1939 にも無い。OSRM 公開サーバーは非商用限りなので使わない。docs/brake_fade_feasibility.md 2.6
- NCST の台上の高温の利きの差 (−22%) は車速・圧力で調整すると −9% (区間 −18〜+2%)。報告で「約 2 割の低下」をフェードの大きさとして使わない。FMVSS 121 は熱電対 0.040 in・初期温度 150〜200 °F だが温度閾値なし。docs/brake_fade_safety.md
