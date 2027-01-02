# 道具 — 枝 claude/genten で使っている物（12-30）

ほかの apply_・check_・measure_・bench_・probe_ などは 前の網（版118f4 まで）の道具で、この枝では使わない（measure_genten_step.py と check_genten_elem.py だけ この枝の物）。くわしい使い方は 各ファイルの頭。

## 網

| 道具 | 何か |
|---|---|
| genten_net.py | **本体**。みわに見せるまで変えない |
| genten_net_check.py | 本体が 式どおりに動くか |
| genten_net_jump.py・genten_awake.py | 跳ねるか・起きている動きか |
| genten_net_try.py | **写し**。項目を入れ切りして試す |
| genten_net_fast.py・.c | 写しの速い版（同じ答え。CPU） |
| genten_elem.py・../data/genten_elem_v11.npz | 焼いた素子 |

## いまの試し（一枚が中身を保つか。資料 38 の A）

| 道具 | 何か |
|---|---|
| genten_net_try_wheel.py | 暮らし（聞く・声・返事・泣き笑い）を回す。形は環境変数で選ぶ |
| genten_net_try_same.py | 残した網の 似かた・当て・見込みを測る |
| genten_net_try_swap.py | 2つの網で 線の束を1組ずつ入れ替えて測る |
| genten_net_try_plug.py | 学びの式の行き先を 回す前に差して測る |
| genten_run_rule.py | **arkhe 用**。式を並べて回し、2分・10分・終わりを測る |
| genten_net_try_story.py | 決まった順の話と ばらばらで育て、奥が前の並びを持つかを測る |
| genten_net_try_blur.py | 絵と名前を食い違わせ、絵をぼかすと 奥が音へ寄るかを測る |
| genten_net_try_share.py | 中と奥へ入る線の太さのうち 耳の側が何割かを数え、揃えた時の当てを測る |
| genten_run_life.py | **arkhe 用**。目と耳を一緒に使う暮らしを 長く回す（左に耳と目・手前だけ分ける・奥を広く。既定 2時間・乱数6つ） |
| genten_guard.py | GPU の守り。0.5秒返らなければ 別のプロセスの見張りが道具を落とす・1歩ごとに待って休む。genten_net_gpu.Big は 自分で立てる。Big を使わない GPU の道具は 自分で Guard() を立てる |
| screen_revive/ | **arkhe 用**。2分おきに、画面が死んでいて GPU の計算が終わっていたら 画面を起こす（開いている物が残る手だけ。`sudo bash install.sh`、外すのは末尾に remove） |
| genten_net_gpu.py | 写しを GPU で回す形（同じ答え。check で照らす） |
| genten_run_big.py | **arkhe 用（GPU）**。本番の大きさで 答えを照らす → 1歩の時間と VRAM → 絵と名前の暮らし。続きから回せる。WHY=1 で 崩れの元さがし（横の線の学びを 1つずつ止める）。絵は 400点ぶんの粗さ（PIC=0 で 前の 見えない絵） |
| genten_room.py・.c | **暮らす部屋**（みわ 01-01）。天気・鳥・虫・窓の小鳥・モニターと左右のスピーカー・歩く・首・網の目と耳への変換。CPU だけ。組み表_部屋_案 |
| genten_avatar.py | **部屋の中の体と返し手**（みわ 01-01）。マイクラのスキンを着る・鏡・まばたき・口・腕・36% の返事・VOICEVOX（無ければ仮の声）。スキンは ~/genten_try/skin/partner.png（公開しない）。組み表_部屋_案 §10 |
| genten_body.py | **網と体の間**：目と耳の撃ち・反射（出口の体を押す）・出口の撃ち → 筋 → 体・声（前の枝の口 → VOICEVOX）。組み表_部屋_案 §11 |
| genten_run_room.py | 目は人の網膜の比・視線の核つき（組み表_部屋_案 §15・§17）。**部屋で暮らさせる**（arkhe 用。python3 genten_run_room.py 10）。学びを止めない。/room で部屋が見える・部屋.mp4・見る.html・結果.txt。SMALL=1 で 小さい網を CPU |
| genten_read_room.py | 部屋の 撃ち_…npz を 読み直す（CPU、数秒）。1分ごと・出来事のあとの誤差・奥の形（時間の離れ方をそろえた比べ） |
| genten_film.py・.html | **発火と視界を見る仕組み**（みわ 01-01 00:30）。回しの道具に F.mark・F.push を足すだけで付く。回している間は http://127.0.0.1:8770、終わったら 見る.html（ブラウザで開く1枚）。genten_run_big には もう付いている。残した網を あとから見る：SEE="網.pt 網.pt" genten_run_big.py。網の答えは 付けても同じ【測】。⚠️ 見せた絵が写るので 録画の回しの物は arkhe の外へ出さない |
| genten_run_big_look.py | arkhe 用（GPU）。育てた本番の大きさの網を 学ばせずに見る：1歩の時間の内わけ・束ごとの重さ・撃ち方・束を始めに戻す |
| genten_run_movie.py | **arkhe 用**。音つきの動画の暮らし（そのまま／0.8秒ごとに ばらばら）で育て、奥が 長いつながりを使うかを測る。先に look で 変えた絵を見る |
| genten_movie_in.py・genten_net_try_movie.py | その中身。動画を 目と耳の強さに変える・1本ぶんの計算 |
| genten_run_swap.py | **arkhe 用**。束の入れ替えを まとめて回す |
| genten_net_drift.py | 前の網と後の網で 線の太さの付き方が どうずれたかを出す（読むだけ） |
| genten_duty.py | コアの使用率を 90% までに抑える（自動で動く） |

## 声の試し（12-29 で止めた。組み表_泣き笑い §21〜29）

genten_run_s1med.py・genten_run_outeta.py（arkhe 用）・genten_net_try_heard.py（返事がどこで消えるか）

## 役を終えた試し

genten_net_try_（carve・dig・life・feel・cry・cry3・cry_why・reply・run・a1・keep・rules）・genten_carve_・genten_hip_・genten_slp・genten_cry_alone・genten_learn_small・genten_pred_replay・genten_bake_。記録を読み直す時だけ使う。

## data/ の名前

arkhe_○_月日.txt ＝ arkhe の出力、container_○_月日.txt ＝ 容器の出力。genten の付く物が この枝。
| genten_keep_room.py | **前半に出た奥の形が 後半まで残ったか**（撃ち_…秒から.npz を読むだけ）。組み表_部屋_案 §19 |
| genten_time_room.py | **1歩が遅い元を 短く測る**（30分暮らした網を読むだけ。部屋を別の糸／別のプログラム／なし・絵と書き留めの有無・育つ前の網、500歩ずつ、約3分）。みわ 01-02 08:30 |
| genten_same_room.py | **同じ1分間の暮らしを 時間のたった網へ流し直し、網が書き換わったのか 聞こえた物が違うのかを分ける**。前の線の束を戻した網にも流す。組み表_部屋_案 §21 |
| genten_read_same.py（genten_keep_like.py を使う） | genten_same_room の残した物を読むだけ：体ごとの撃ちの散らばり・どの体の形が先に替わるか・束ごとに 前の重さが どれだけ残ったか。組み表_部屋_案 §22 |
| genten_arm_same.py | 書き換わる元を1つずつ変えて比べる：付け替えだけ止める／撃ちの目標を体ごとに散らす。genten_same_room の後に使う。組み表_部屋_案 §23。「黙った線」＝ 付け替えた興奮の線を 太さ 0 から始める（§31） |
| genten_read_elem.py・genten_elem_teacher.py | 育った網の中で、焼いた素子が 手本どおりに撃っているか（率・瞬間の相関・もれ）を 型ごと・場所ごとに読む。組み表_部屋_案 §32 |
| genten_bake_fine.py | 素子を、育った網が実際に使う強さで 手本どおりになるまで焼き直す（v12）。網の側は ELEM=12 で使う。組み表_部屋_案 §33 |
| genten_grow_same.py（SPREAD=1） | 散らして育てた網・そろえて育てた網・育つ前の網に 同じ1分を流して、育ちを比べる。組み表_部屋_案 §27 |
| genten_read_grow.py | genten_grow_same の残した物を読むだけ：撃ちの揺れを くり返す分・くじの分・残り に分け、目標の配り方が元かを見る。組み表_部屋_案 §28 |
| genten_measure.py・genten_read_measure.py | **中身を測る物差し**：同じ1分を2回ずつ流した物から、応えの強さ・形（同じ体か）・関係（場面どうしの似方が同じか）・学びの関係（育つ前の網で出る分を引く）を別々に出す。作り物で確かめた。後ろの道具は 今日の記録に当てる。組み表_部屋_案 §29・§30 |
