"""genten_net_try — ⚠️ 試すための写し（37_足りないもの の段取り 0）。本体は genten_net.py。cfg["try_"] に入れた項目だけが動き、空なら本体と同じ答え
  a1 驚いたら組み替える：付け替えの見込みに ② を掛ける（組み表 §4-2）
  gz 視線の核：出口の名前「視線の核」の体だけ、率を目標へ戻す力と 抑えの学びを掛けない（みわ 01-01 22:39。組み表_部屋_案 §17）
  a9 眠気を持つ体：誤差の体から線を受ける興奮の集まり（いつもは静か）。「率を目標へ戻す」いつもの総量の上下で 起きている間に入る線が育ち、撃ち始めると 細る。② が抑えて隠す（落ち着いたら表に出る）
  a7 眠気の体 → 入口の差さる所と出口の近くの抑え（ふつうの線）
  u1 一様な一枚：「下の誤差 → 上の表現」「上の表現 → 誤差（予測）」の上下の決めを外し、一枚のどこからでも くじで引く（本数は同じ）。上下が掘られて出るかを見る
  u2 もっと一様な一枚：u1 に加え、一枚の中の興奮の線（表現・誤差 → 表現・抑え・誤差）を「近く」「遠く」の2束だけにする。送り手は 表現と誤差を分けずに引き、付け替えで どの種類がどの種類へ送るかも変わりうる（口は 実際の口だけ。予測の口と 抑えは そのまま）
  r0 遠い線を増やすだけ（対照）：近くの線の一部を 遠い線に回し、表現への線の 1/3 にする。相手は でたらめ
  r1 大まかな道・段：r0 と同じ本数で、遠い線と「下の誤差 → 上の表現」を 1段だけ入口に近い所から、上からの予測を 1段だけ遠い所から引く。段は 入口からの遠さで4つ（0 ／ 〜6 ／ 〜11.5 ／ それより奥）、離れすぎない範囲（16 まで）
  r2 大まかな道・均等な勾配：r1 の段をやめ、どの体も 自分より ちょうど 5.5（±1.5）だけ入口に近い所から・予測は 5.5 だけ遠い所から
  sd 撃ちの目標を 体ごとに散らす：表現の体だけ。平均は同じまま 対数正規 σ 1（人の皮質 939体の帯に合わせた。組み表_部屋_案 §23・§25）
  tg 時定数の勾配：表現の体の時定数 4段（10・50・300・2000ms）を、数は同じまま 入口に近いほど短く・遠いほど長く（でたらめの幅つき）
  h1 海馬の書き方を「実際 − 予測 の差」に（genten_hip_delta と同じ考え）。撃った体は 1 へ、撃たないのに強く入る体は 0 へ。海馬の興奮の体は 総量を決めた量へ戻さない（率での上げ下げは残す）
  e1 泣き・笑いの集まり（みわ 12-26 23:37「それでやってみよう」）：網の側の小さな集まり1つ。半分は「来ない」から（泣きの側）・半分は「来た」から（笑いの側）ふつうの学ぶ線を受け、両方とも 一枚の表現・抑えからも 学ぶ線を受ける（いつ泣くか・こらえるか は ここで掘る）。時定数は一番長い型（ためる）。
     いつもは静か：目標 0.5Hz（海馬と同じ数。新しい数は置かない）・総量の上下は その目標へ・抑えの学びは 誤差の体と同じく 強める側だけ。口へは網の外で 決まった型として読む。e1r は比べる相手（送り手を「来ない・来た」でなく 表現・誤差ぜんぶから でたらめに。本数は同じ）
  e2 e1 の直し（みわ 12-27 00:54「泣き笑いは違いを受けて泣く前から出るんじゃなかった？」）：始めから自分で出る形。集まりの 1割を 一人で撃つ体（もうある型）に・「来ない・来た」からの線をやめ、代わりに 泣きどうし・笑いどうしの線（ためて一気に出す門）。いつ泣くかは決めない。ほかは e1 と同じ
  emJ・emX（cfg の数。e2 と一緒に使う）：集まりの中の線の始めの総量・一枚からの線（興奮・抑え2つ）の始めの倍率
  e3 泣き・笑い、補助輪無し・きっかけがある間だけ出る形（みわ 12-27 17:02「まぁやってみて」。組み表_泣き笑い §9）：声を出す体 20ずつ（全部 型12 を 一人では撃たない所 emOff まで下げる）＋ 集まりの中の抑え 4ずつ（型5）。中の線（泣き emJc・笑い emJl・中の抑え 20）は学ばない。
     学ぶのは 一枚の表現から来る2束だけ（声を出す体へ emD から・中の抑えへ emDi から）で、決まりは出口と同じ（印 2秒 ×（① − 1））。この2束の総量は 一定に戻さない（始めの 1/4〜10倍の中で 重さの和のまま）。率を目標へ戻す力・抑えの学びは 掛けない
     emR（学ぶ2束の決まり）：O 出口と同じ ／ N 学ばせない ／ X 対照：① だけ emLag 秒前のもの（速い版 genten_net_fast だけ）
     emPos=1：この集まりの印を 撃った側だけに（組み表_本番の網 §4-2「行わなければ印が無い」のとおり。いまのコードは 黙っている体に 負の印が付く。速い版だけ）
  e4（e3 と一緒に使う）泣き・笑い ＝ 声の出し方を学ぶ補助輪（みわ 12-27 19:36。組み表_泣き笑い §13）：集まり → 声の体（出口）へ 決まった線（学ばない。cfg の emPat ＝ 泣き・笑いの型 [2 × 声の体の数]、1体への総量 emOut）。声の体の写しは もうある「出口の写し」2束が 一枚へ運ぶ。emCopy=0 ＝ その写しだけを切る対照（線は残し 重さ 0・学ばない）
  outE=2（cfg、速い版だけ）：outE=1 の決まりに ①を掛け戻す（印 × ② × ①。印は 2秒残り、①が 1 のままなら ふつうの興奮の線と同じ量を学ぶ。12-28。組み表_泣き笑い §22）
  outE=1（cfg）：「表現 → 出口」を 出口だけの決まり（①−1）でなく ほかの興奮の線と同じ決まり（印 × ②）に戻す（みわ 12-27 20:53「線を戻すのは試していい」。組み表_泣き笑い §15）
  outH=0（cfg）：出口（声の体・見る点）から 率を目標へ戻す力（総量の上下）を外す。抑えの学びは そのまま（みわ 12-27 21:30「試していいよ」。組み表_泣き笑い §16）
  outS=0（cfg）：声の体（見る点は入れない）が「表現 → 出口」で受ける総量を 一定に戻さない（総量 ＝ いまの重さの和。泣き・笑いの集まりと同じ扱い・始めの 1/4〜10倍の中。みわ 12-28 19:30「試していいよ」。組み表_泣き笑い §25）
  outEta（cfg、速い版だけ。元は 1）：「表現 → 出口」の学びの速さの倍（①−1 に掛ける。声の体と見る点の両方）。12-29。組み表_泣き笑い §28
  s1med=1（cfg）：①の「普段」を 2秒の平均でなく 真ん中の値（60秒で追う。いまが上なら少し上げ、下なら少し下げる）にする ＝ 静かな時の高さが 0点。音が固まって来ても 普段は動かない（みわ 12-28 21:16「試していい」。組み表_泣き笑い §27）
  nearP=1（cfg）：一枚どうしの線（近く・遠く）の印を「自分の撃ち ÷ ふだん − 一枚からの入り ÷ ふだん」に（予測の線と同じ向き：見込めた分は太らない。37 の 12-29 夜の 案1）・2 先生を 自分の撃ちでなく 下からの入りに（下からの入り ÷ ふだん − 1）・3 下からの入り ÷ ふだん − 一枚からの入り ÷ ふだん（37 の 12-30）／toI=1（nearP と一緒に）：抑えの体へ入る線（入口・表現 → 抑え）は 学ばない・2 印の向きを逆に（一緒に撃つと細る。人の錐体 → 速い籠細胞は 小さい線が変わらず、大きい線だけ弱まる：Szegedi 2016。37 の 12-30）／nearF=1：一枚どうしの線を「受け手ごとの総量を戻す」決まりから外す（37 の 12-30。率を目標へ戻す上下は 残す）・2 それに 付け替えた線へ 重さを足さない（1 では 付け替えのたびに 平均の半分が足されて 総量が戻る【測】）／inhB=1：表現の体への抑えの印を「興奮の入り − 抑えの入り」に（それぞれ 始めの総量 × 目標の率 で割る。12-29：5分で抑えが 4割減り 撃ちすぎる ⇒ 使わない）・inhB=2：同じ印を「いまの撃ち（30ms）÷ 目標 − 1」に（いまは 2秒の率。目標は そのままで 見る時間だけ短く。案2）
  outPos=1（cfg、速い版だけ）：声の体が 撃っていない・ふだんより少ない間は 印を付けない（組み表_本番の網 §4-2「行わなければ印が無い」のとおり。emPos を 声の体にも。12-28 20時。組み表_泣き笑い §25）
  outS=2（cfg、速い版だけ）：outS=0 に加えて、声の体の「表現 → 出口」で付け替えた線を 平均の半分からでなく 元の細さのままにする（付け替えが 重さを足さない。12-28 20時。組み表_泣き笑い §25）
  outI=0（cfg）：出口へ入る抑え2束を 学ばせない（始めの強さのまま）。⚠️ 12-27 22時まで e4 は 泣き・笑いの型の体だけ「表現 → 出口」の総量が 1/3 になっていた（組が2つになり まとめる所を通らなかった誤り）。直した
  e2n／e2o（e2 と一緒に使う。どの線が効いているかを見る対照）：e2n 一枚の抑えから 泣き・笑いへの線 2束を外す ／ e2o 一枚からの線を 3束とも外す
  m1 学びの決まりをまとめる：出口 ＝ ふつうの興奮 ×（① − 1）・印の残り 2秒。決まり O を無くし、束に「掛ける信号」と「印の残り」を持たせる
 genten_net — 本番の網（原点の形）。組み表_本番の網_案 §1〜§4 をそのまま組む。コードは これ1本だけで、大きさ（一枚・線の数・入口・出口）は数で変える（12-25）
  体：一枚（表現・来た・来ない・抑え2種）・海馬・信号①②③・出口。入口（感覚器）は体を持たない送り手。素子は焼いた v11（genten_elem）
  線：§2 の束の一覧 BUNDLES から作る。手で決めるのは「どこへ差すか」と「口の向き」だけ。束ごとの本数と 動いた重さは report() が出し、0 の束があれば check() が止める
  入口はどれも同じ関数で差す（名前は 記録の見出しだけ。海馬・信号・学びは どの感覚から来たかを知らない【み】12-25 10:05「音専用になってないよね？」）
  学び（§3）：重さの変わり ＝ 速さ × 印 × 信号。印は 線が着いたときに 受け手の体の中の値から付ける。予測の線は 40周あとに 実際 − 予測
    総量：受け手ごと・組（下から／それ以外）ごとに一定。戻すのは NORM 回りに1度（足し算が全部の線に要るため）
    付け替え：同じ束の弱い線2本で 受け手を取り替える ⇒ 送る本数も受ける本数も変わらない。近くの束は 近いままのときだけ
    海馬：海馬の体が撃ったときだけ、その体に入る線と 一枚へ出る線を いまの撃ちの形へ寄せる。海馬どうしは 少し前（約43ms）に撃っていた体の形へ
  【人と違う】40周あとの印・線の本数一定・海馬の率 0.5Hz・1体の線の数 ／【人では未確認】差で学ぶ・来た／来ない の体・誤差の体が上へ線を出す・信号の掛け算・海馬から戻る線も速く書く・抑えで 覚える／思い出す を切り替える
  覚醒は置かない【み】12-25 10:05（眠りの動きでなく 覚醒時の動きが出ているなら）⇒ genten_awake の物差しを いつも一緒に出す
"""
import math, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import genten_elem as GE
DT, CYC, STEP = 1.067, 10, 10.67
REP, EP, EM, INS, IND, HE, HS, HD, S1E, S1I, S2E, S2I, S3E, S3I, OUT, ENT, SLP, SLI, CRY, LAU, CRI, LAI = range(22)
CLASS = ["表現", "来た", "来ない", "抑え(細胞体側)", "抑え(樹状突起側)", "海馬", "海馬の抑え(細)", "海馬の抑え(樹)", "信号①", "信号①の抑え", "信号②", "信号②の抑え", "信号③", "信号③の抑え", "出口", "入口", "眠気", "眠気の抑え", "泣き", "笑い", "泣きの抑え", "笑いの抑え"]
KIND = {INS: 1, HS: 1, S1I: 1, S2I: 1, S3I: 1, SLI: 1, CRI: 1, LAI: 1, IND: 2, HD: 2}                 # 送り手の口（ほかは 0 ＝ 実際）
# 始めの総量の倍率（興奮 下・興奮 横・抑え細・抑え樹）：小さい大きさで 150秒 学んで落ち着いた値（12-25、乱数1つ）。遠い所から始めると 落ち着く前に跳ねる
SETTLE = {REP: (3.5, 3.5, 2., 2.05), EP: (1, 1, 1.4, 1.4), EM: (1, 1, 1.15, 1.15), INS: (.75, .8, 1, 1), IND: (.8, .8, 1, 1), HE: (.4, .4, 14, 9), HS: (1.2, 1.2, 1, 1), HD: (1.3, 1.3, 1, 1),
          S1E: (2.9, 1, 6.3, 1), S1I: (8.5, 1, 1, 1), S2E: (6.7, 1, 2.3, 1), S2I: (4.9, 1, 1, 1), S3E: (1, 1, 4.5, 1), S3I: (.8, 1, 1, 1), OUT: (1.5, 1, 1, 1.2)}
RULES = dict(E=0, P=1, I=2, O=3, H=4, N=5, X=6, W=7)                                        # 興奮・予測・抑え・出口へ・海馬


def small(**k):
    """容器で確かめる大きさ（できる・できない は言わない）"""
    c = dict(W=64, H=64, near=5., Ke=180, Ki=60, Kp=180, hip=340, hipin=120, hiprec=80, sig=40, ears=200, eyes=400, outs=(("声", 60), ("見る点", 12)), npz=os.path.join(HERE, "../data/genten_elem_v11.npz"), seed=0, dev="cpu", learn=1, settle=SETTLE, errinh="up", ii=0, try_=())
    c.update(k); return c


def full(**k):
    return small(**{**dict(W=224, H=192, near=24., Ke=2100, Ki=350, Kp=1000, hip=3500, hipin=1800, hiprec=1000, sig=128, ears=800, eyes=55680, outs=(("声", 840), ("見る点", 64), ("まぶた", 16), ("首", 64), ("キーとマウス", 136)), dev="cuda"), **k})


def spread(n, mean, seed, sig=1.0):
    """平均 mean の 対数正規。くじの外れで平均がずれないよう 等しい刻みの分位から取り、体へ でたらめに配る"""
    from statistics import NormalDist; q = np.exp(sig * np.array([NormalDist().inv_cdf((i + .5) / 2000) for i in range(2000)])); q = np.clip(q * mean / q.mean(), .1, 25); q *= mean / q.mean(); g = np.random.default_rng([seed, 5]); return q[g.permutation(np.arange(n) * 2000 // n)].astype(np.float32)


class Net:
    target, targetI, targetH = 3.3, 4.7, .5
    etaW, etaP, etaI, clip, smax, kap, sumx, prune, pprune, beta, NORM, ROUND, LAG, LATE = .01, 2., 1.2, 6., .03, .01, 10., .2, .1, .072, 10, 40, 9, 40

    def __init__(s, cfg, entrances=None):
        s.c = cfg; c = cfg; s.dev = dev = torch.device(c["dev"]); g = np.random.default_rng(c["seed"]); torch.manual_seed(c["seed"]); W, H = c["W"], c["H"]; ns = W * H
        s.f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); s.i = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev)
        # ---- 体 ----
        u = g.permutation(ns); cls = np.full(ns, REP); q = np.cumsum([int(ns * f) for f in (.4, .2, .2, .1)]); cls[u[q[0]:q[1]]] = EP; cls[u[q[1]:q[2]]] = EM; cls[u[q[2]:q[3]]] = INS; cls[u[q[3]:]] = IND
        T = 32 if W % 32 == 0 and H % 32 == 0 else 1; yy, xx = np.divmod(np.arange(ns), W); od = np.lexsort((xx % T, yy % T, xx // T, yy // T)); X, Y = xx[od].astype(float), yy[od].astype(float)      # 住所は 32×32 のタイルの順
        nh, k = c["hip"], c["sig"]; hi = nh // 10; si = k // 5
        ext = [HE] * (nh - 2 * hi) + [HS] * hi + [HD] * hi
        for e, i_ in ((S1E, S1I), (S2E, S2I), (S3E, S3I)): ext += [e] * (k - si) + [i_] * si
        s.on = set(c["try_"]); nz = k if "a9" in s.on else 0; nzi = nz // 5; ext += [SLP] * nz + [SLI] * nzi; emo = bool(s.on & {"e1", "e1r", "e2", "e3"}); e3 = "e3" in s.on; ext += ([CRY] * (k // 2) + [LAU] * (k // 2)) if emo else []; ext += ([CRI] * 4 + [LAI] * 4) if e3 else []; gz = "gz" in s.on
        no = sum(n for _, n in c["outs"]); cls = np.r_[cls, ext, [OUT] * no].astype(int); n = s.n = len(cls); s.ns = ns
        s.outs = {}; a = n - no
        for nm, m in c["outs"]: s.outs[nm] = (a, a + m); a += m
        kd = np.array([KIND.get(q_, 0) for q_ in range(22)])[cls]; tau = g.integers(0, 4, n); slf = (g.random(n) < .1) & ~np.isin(cls, (EP, EM, SLP, SLI, CRY, LAU, CRI, LAI)); err = np.where(cls == EP, 1, np.where(cls == EM, 2, 0))
        if "e2" in s.on:
            for q_ in (CRY, LAU): i_ = np.flatnonzero(cls == q_); slf[i_[:max(1, len(i_) // 10)]] = True
        if e3: slf[np.isin(cls, (CRY, LAU))] = True
        tau[np.isin(cls, (SLP, CRY, LAU))] = 3; tau[np.isin(cls, (SLI, CRI, LAI))] = 1; typ = GE.assign_types(kd, tau, slf, err); hipx = (cls == HE) & ~slf; typ[hipx] = 17
        s.cls, s.typ, s.X, s.Y = cls, typ, X, Y; s.el = GE.Elements(c["npz"], typ, dev, seed=c["seed"], compile=c["dev"] != "cpu", form="fused" if c["dev"] != "cpu" else "block", layout="inter", seg=256 if c["dev"] != "cpu" else 64, ports=4)
        # ---- 入口：平面の四角へ 並びを保って差す（どの感覚も同じ形：名前・数・四角の中の場所 u,v）----
        if entrances is None:                                                 # 耳：左の端・音の高さの順（低・高の鏡写し 2枚）／ 目：右の側・見える所の並び
            b = (np.arange(c["ears"]) * 40 // c["ears"] + .5) / 40; m2 = np.arange(c["ears"]) % 2; m = c["eyes"]
            entrances = [dict(name="耳", u=g.random(c["ears"]), v=np.where(m2 == 0, .5 * (1 - b), .5 * (1 + b)), rect=(0, .1, .05, .95)), dict(name="目", u=g.random(m), v=g.random(m), rect=c.get("eyeRect", (.65, 1, 0, 1)))]
            if "eyeUV" in c: entrances[1].update(u=np.asarray(c["eyeUV"][0]), v=np.asarray(c["eyeUV"][1]))      # 目の点の並びを 動画の点の並びに合わせる
            if "lf" in s.on:                                                  # 耳と目を どちらも左に差す（みわ 12-30 21:10）。右へ 手前・中・奥。耳は 音の高さを横に並べる（縦が短いので）
                ye = c.get("lfY", .22); e0 = entrances[0]; e0.update(v=(m2 + e0["u"]) / 2, u=b, rect=(0, .35, 0, ye)); entrances[1]["rect"] = (0, .35, ye + .06, 1)
        s.ent = entrances; ex, ey, s.ents = [], [], {}; a = n; reach = np.zeros(ns, bool); depth = np.full(ns, 1e9); side = np.zeros(ns, int)
        for e in entrances:
            x0, x1, y0, y1 = e["rect"]; ex.append((x0 + (x1 - x0) * e["u"]) * (W - 1)); ey.append((y0 + (y1 - y0) * e["v"]) * (H - 1)); s.ents[e["name"]] = (a, a + len(e["u"])); a += len(e["u"])
            d = np.hypot(np.maximum(np.maximum(x0 * (W - 1) - X, X - x1 * (W - 1)), 0), np.maximum(np.maximum(y0 * (H - 1) - Y, Y - y1 * (H - 1)), 0)); side[d < depth] = len(s.ents) - 1; depth = np.minimum(depth, d); reach |= d <= .5
        N = s.N = a; s.nx = N - n; ex, ey = np.concatenate(ex), np.concatenate(ey); s.depth, s.reach, s.side = depth, reach, side      # side：いちばん近い入口の番号
        clsN = np.r_[cls, [ENT] * s.nx]; s.clsN = clsN
        if "tg" in s.on:                                                      # 時定数の勾配：遠さの順位 ＋ くじ の順に並べ、4段に同じ数ずつ
            gt = np.random.default_rng(c["seed"] + 31); rp = np.flatnonzero((cls == REP) & ~slf); sc = np.argsort(np.argsort(depth[rp] + gt.random(len(rp)) * .01)) / len(rp) + gt.normal(0, .25, len(rp)); tau[rp[np.argsort(sc)]] = np.sort(tau[rp])
            typ = GE.assign_types(kd, tau, slf, err); typ[hipx] = 17; s.typ, s.tau = typ, tau; s.el = GE.Elements(c["npz"], typ, dev, seed=c["seed"], compile=c["dev"] != "cpu", form="fused" if c["dev"] != "cpu" else "block", layout="inter", seg=256 if c["dev"] != "cpu" else 64, ports=4)
        if e3: s.el.offset[torch.as_tensor(np.isin(cls, (CRY, LAU)), device=dev)] += c.get("emOff", -3.5) - 1.1
        ox = np.zeros(ns, bool); ox[(np.abs(X / (W - 1) - (.77 if "lf" in s.on else .375)) < .14) & (Y / (H - 1) > .86)] = True; s.zone = ox      # 出口の近く：下の端（耳と目の間）
        # ---- 送り手の引き方（どれも乱数。範囲だけが決まっている）。ii=0：抑えの体へ入る抑えは引かない（学ばせると育ちすぎ、跳ねを止められなくなった。12-25）----
        S = np.arange(ns) if c["ii"] else np.flatnonzero(~np.isin(cls[:ns], (INS, IND))); id_ = lambda *k_: np.flatnonzero(np.isin(cls, k_)); near = c["near"]
        def grid(ids, x, y):                                                  # 4×4 の升ごとの名簿
            w4 = (W + 3) // 4; cell = np.clip((y / 4).astype(int), 0, (H - 1) // 4) * w4 + np.clip((x / 4).astype(int), 0, w4 - 1); o_ = np.argsort(cell, kind="stable"); st = np.searchsorted(cell[o_], np.arange(w4 * ((H + 3) // 4) + 1)); return ids[o_], st, w4
        def near_of(tab, sg):
            ids, st, w4 = tab; refl = lambda v, m: np.clip(np.abs(np.where(v > m, 2 * m - v, v)), 0, m)
            def f(r, xr=X, yr=Y):
                o = np.full(len(r), -1); todo = np.arange(len(r)); w = sg
                for t in range(40):
                    if not len(todo): break
                    R = r[todo]; x, y = refl(xr[R] + g.normal(0, w, len(R)), W - 1), refl(yr[R] + g.normal(0, w, len(R)), H - 1); ce = (y / 4).astype(int) * w4 + (x / 4).astype(int); m = st[ce + 1] - st[ce]; p = ids[np.minimum(st[ce] + (g.random(len(R)) * m).astype(int), len(ids) - 1)]
                    ok = (m > 0) & (p != R); o[todo[ok]] = p[ok]; todo = todo[~ok]; w = sg * (1 + t / 10)
                o[todo] = ids[g.integers(0, len(ids), len(todo))]; return o
            return f
        any_of = lambda ids: lambda r: ids[g.integers(0, len(ids), len(r))]
        rep, er = id_(REP), id_(EP, EM); far = rep[g.random(len(rep)) < .22]; eo, ro = er[np.argsort(depth[er], kind="stable")], rep[np.argsort(depth[rep], kind="stable")]
        lowN = np.searchsorted(depth[eo], depth + 1e-6)                       # 自分と同じか 入口に近い 誤差の体の数
        upN = np.searchsorted(depth[ro], depth + near, side="right"); upN = np.minimum(upN, len(ro) - max(8, len(ro) // 20))      # 自分より入口から遠い 表現の体（一番奥の体は 奥の 1/20 から）
        below = lambda r: eo[(g.random(len(r)) * lowN[r]).astype(int)]; above = lambda r: ro[upN[r] + (g.random(len(r)) * (len(ro) - upN[r])).astype(int)]
        if "u1" in s.on or "u2" in s.on: below = any_of(er); above = any_of(rep)
        nrep = near_of(grid(rep, X[rep], Y[rep]), near); nent = near_of(grid(n + np.arange(s.nx), ex, ey), max(2., near / 4)); nins, nind = (near_of(grid(id_(q_), X[id_(q_)], Y[id_(q_)]), near) for q_ in (INS, IND))
        if s.on & {"r1", "r2"}:                                               # 大まかな道：入口に近い側（sg −1）か 遠い側（＋1）の 1つ分から
            lv = np.searchsorted([.5, 6, 11.5], depth)
            def road(ids, sg, alt):
                ids = np.asarray(ids)
                def f(r):
                    o = np.full(len(r), -1); todo = np.flatnonzero((sg > 0) | (depth[r] > .5)); top = depth[ids].max(); rest = np.flatnonzero((sg < 0) & (depth[r] <= .5)); o[rest] = alt(r[rest]) if len(rest) else o[rest]      # 入口そのものの体は 元の引き方
                    for t in range(3000):
                        if not len(todo): break
                        R = r[todo]; p = ids[g.integers(0, len(ids), len(R))]; near_ = np.hypot(X[p] - X[R], Y[p] - Y[R]) <= 16
                        ok = near_ & (p != R) & ((lv[p] == np.minimum(lv[R] + sg, 3)) if "r1" in s.on else (np.abs(depth[p] - np.clip(depth[R] + sg * 5.5, 0, top - 1.5)) <= 1.5)); o[todo[ok]] = p[ok]; todo = todo[~ok]
                    if len(todo): o[todo] = alt(r[todo])
                    s.road = getattr(s, "road", []) + [round(1 - len(todo) / len(r), 2)]; return o
                return f
            below, above, farf = road(er, -1, below), road(rep, 1, above), road(rep, -1, any_of(far))
        else: farf = any_of(far)
        if s.on & {"sp", "s1"}:                                               # sp：手前と中を 感覚ごとに分ける ／ s1：手前だけ分け、中は混ぜる。分けた所の体は、同じ側の体か それより奥の体からだけ受ける（下から・遠く・予測。近くの線は そのまま）
            lim = (11.5 if "sp" in s.on else 6.) * c.get("dz", 1.)
            def split(f):
                def h(r):
                    o = f(r)
                    for t in range(400):
                        q = np.flatnonzero((depth[r] <= lim) & (depth[o] <= lim) & (side[o] != side[r]))
                        if not len(q): break
                        o[q] = f(r[q])
                    s.splitLeft = getattr(s, "splitLeft", 0) + len(q); return o
                return h
            below, above, farf = split(below), split(above), split(farf)
        if "eq" in s.on:                                                      # 中と奥が「下から」「遠く」で受ける線の本数を、耳の側と目の側で半々にする（奥どうしの本数は そのまま）
            def half(f):
                def h(r):
                    o = f(r); q = np.flatnonzero((depth[r] > 6) & (depth[o] <= 11.5)); w_ = g.integers(2, size=len(q))
                    for t in range(400):
                        k = (side[o[q]] != w_) | (depth[o[q]] > 11.5); q, w_ = q[k], w_[k]
                        if not len(q): break
                        o[q] = f(r[q])
                    s.halfLeft = getattr(s, "halfLeft", 0) + len(q); return o
                return h
            below, farf = half(below), half(farf)
        rin, rout = rep[reach[rep]], rep[~reach[rep]]; iin, iall = id_(INS, IND)[reach[id_(INS, IND)]], id_(INS, IND); ein = er[reach[er]]; hx, hs = np.flatnonzero(hipx), np.flatnonzero((cls == HE) & slf); ou, he = id_(OUT), id_(HE); zi = iall[ox[iall]]
        A, Kb = c["Ke"] // 3, c["Ke"] - c["Ke"] // 3; kf, kh, kc = Kb // 3 if s.on & {"r0", "r1", "r2"} else Kb // 10, max(1, round(len(he) * c["hipin"] / len(rep))), max(1, Kb // 20); Kn = Kb - kf - kh - kc; s.kh = kh; s.hk = min(1., c["hipK"] / kh) if c.get("hipK") else 1.; ki, Kp = c["Ki"], c["Kp"]; ih = lambda q_: any_of(id_(q_))
        # 束：名前・受け手・送り手の引き方・1体の本数・口・規則・組（0 下から・1 それ以外）・近くの束か
        B = s.BUNDLES = [
            ("入口 → 表現", rin, nent, A, 0, "E", 0, 0), ("誤差（下）→ 表現（上）", rout, below, A, 0, "E", 0, 0), ("表現 → 表現（近く）", rep, nrep, Kn, 0, "E", 1, 1), ("表現 → 表現（遠く）", rep, farf, kf, 0, "E", 1, 0),
            ("海馬 → 表現", rep, any_of(he), kh, 0, "H", 1, 0), ("出口の写し → 表現", rep, any_of(ou), kc, 0, "E", 1, 0),
            ("入口 → 抑え", iin if c.get("entI", 1) else iin[cls[iin] == IND], nent, A, 0, "E", 0, 0), ("表現 → 抑え", iall, nrep, Kb, 0, "E", 1, 1),
            ("入口 → 誤差（実際）", ein, nent, Kp // 3, 0, "E", 0, 0), ("表現 → 誤差（実際）", er, nrep, Kp - Kp // 3, 0, "E", 1, 1), ("表現（上）→ 誤差（予測）", er, above, Kp - Kp // 10, 3, "P", 1, 0), ("出口の写し → 誤差（予測）", er, any_of(ou), Kp // 10, 3, "P", 1, 0),
            ("抑え(細) → 一枚", S, nins, ki, 1, "I", 0, 1), ("抑え(樹) → 一枚", S, nind, ki, 2, "I", 0, 1),
            ("表現 → 海馬", he, any_of(rep), c["hipin"], 0, "H", 0, 0), ("海馬どうし", hx, any_of(he), c["hiprec"], 3, "H", 1, 0), ("海馬どうし（一人で撃つ体）", hs, any_of(he), c["hiprec"], 0, "H", 1, 0),
            ("表現 → 海馬の抑え", id_(HS, HD), any_of(rep), c["hipin"], 0, "E", 0, 0), ("海馬 → 海馬の抑え", id_(HS, HD), any_of(he), c["hiprec"] // 2, 0, "E", 1, 0), ("海馬の抑え(細) → 海馬", id_(HE, HS, HD) if c["ii"] else he, ih(HS), min(ki, hi), 1, "I", 0, 0), ("海馬の抑え(樹) → 海馬", he, ih(HD), min(ki, hi), 2, "I", 0, 0),
            ("来た → 信号①", id_(S1E), any_of(id_(EP)), c["Ke"], 0, "E", 0, 0), ("来ない → 信号①の抑え", id_(S1I), any_of(id_(EM)), c["Ke"], 0, "E", 0, 0), ("信号①の抑え → 信号①", id_(S1E), ih(S1I), si, 1, "I", 0, 0),
            ("誤差 → 信号②", id_(S2E, S2I), any_of(er), c["Ke"], 0, "E", 0, 0), ("信号②の抑え → 信号②", id_(S2E), ih(S2I), si, 1, "I", 0, 0), ("表現 → 信号③", id_(S3E, S3I), any_of(rep), c["Ke"], 0, "E", 0, 0), ("信号③の抑え → 信号③", id_(S3E), ih(S3I), si, 1, "I", 0, 0),
            ("信号③ → 出口の近くの抑え", zi, ih(S3E), max(8, c["Ke"] // 8), 0, "E", 1, 0), ("表現 → 出口", ou, any_of(rep), c["Ke"], 0, "O", 0, 0), ("抑え(細) → 出口", ou, any_of(np.intersect1d(zi, id_(INS))), ki, 1, "I", 0, 0), ("抑え(樹) → 出口", ou, any_of(np.intersect1d(zi, id_(IND))), ki, 2, "I", 0, 0)]
        s.merge = {}; core = np.zeros(n, bool)
        if gz:                                                                # 視線の核（上丘の役）：泣き・笑いの集まりと同じく 率を目標へ戻す力・抑えの学びを 掛けない（掛けると 反射が 40秒で弱り、見境なく消える【測】01-01）。一枚の抑えからの線は 始めの強さのまま（黒質網様部の いつもの抑えの代わり【C】）。一枚から育つのは「向けたい所を押す」線だけ。総量は 始めのまま縛る（01-01 夜に 外したら、30分で 2〜5倍にふくらみ 目が 1秒に 2〜3回 跳び続けた。12-28 の声の体と同じ失敗。組み表_泣き笑い §25・部屋_案 §20）
            a_, b_ = s.outs["視線の核"]; core[a_:b_] = True; co_ = np.arange(a_, b_)
            B[:] = [(b[0], ou[~core[ou]], *b[2:]) if b[0] in ("抑え(細) → 出口", "抑え(樹) → 出口") else b for b in B]; B += [(f"抑え({q_}) → 視線の核", co_, any_of(np.intersect1d(zi, id_(k_))), ki, p_, "N", p_ + 1, 0) for q_, k_, p_ in (("細", INS, 1), ("樹", IND, 2))]
        if e3:
            eR = c.get("emR", "O"); cr, la, ci, li = (id_(q_) for q_ in (CRY, LAU, CRI, LAI))
            B += [("泣きどうし", cr, any_of(cr), len(cr) // 2, 0, "N", 0, 0), ("笑いどうし", la, any_of(la), len(la) // 2, 0, "N", 0, 0), ("中の抑え → 泣き", cr, any_of(ci), 4, 1, "N", 2, 0), ("中の抑え → 笑い", la, any_of(li), 4, 1, "N", 2, 0),
                  ("表現 → 泣き・笑い", id_(CRY, LAU), any_of(rep), Kb, 0, eR, 1, 0), ("表現 → 泣き・笑いの抑え", id_(CRI, LAI), any_of(rep), Kb, 0, eR, 1, 0)]
            if "e4" in s.on:
                va_ = s.outs["声"][0]; B += [(nm_, va_ + np.flatnonzero(c["emPat"][j_]), any_of(q_), len(cr) // 2, 0, "N", 1, 0) for j_, (nm_, q_) in enumerate((("泣き → 声の体", cr), ("笑い → 声の体", la)))]
        elif emo:
            cr, la = id_(CRY), id_(LAU); al = id_(REP, EP, EM); fr = lambda q_: any_of(al if "e1r" in s.on else id_(q_))
            B += [("泣きどうし", cr, any_of(cr), len(cr) // 2, 0, "E", 0, 0), ("笑いどうし", la, any_of(la), len(la) // 2, 0, "E", 0, 0)] if "e2" in s.on else [("来ない → 泣き", cr, fr(EM), c["Ke"], 0, "E", 0, 0), ("来た → 笑い", la, fr(EP), c["Ke"], 0, "E", 0, 0)]
            B += [("表現 → 泣き・笑い", id_(CRY, LAU), any_of(rep), Kb, 0, "E", 1, 0), ("抑え(細) → 泣き・笑い", id_(CRY, LAU), ih(INS), ki, 1, "I", 0, 0), ("抑え(樹) → 泣き・笑い", id_(CRY, LAU), ih(IND), ki, 2, "I", 0, 0)]
        if s.on & {"e2n", "e2o"}: B = [b for b in B if not (b[0] in ("抑え(細) → 泣き・笑い", "抑え(樹) → 泣き・笑い") or ("e2o" in s.on and b[0] == "表現 → 泣き・笑い"))]
        if "u2" in s.on:
            al = id_(REP, EP, EM); nal = near_of(grid(al, X[al], Y[al]), near); fal = al[g.random(len(al)) < .22]; nm_ = [b[0] for b in B]; k_ = nm_.index
            for a_, R_, m_ in (("表現 → 表現（近く）", rep, Kn), ("表現 → 抑え", iall, Kb), ("表現 → 誤差（実際）", er, Kp - Kp // 3)): B[k_(a_)] = (a_, R_, nal, m_, 0, "E", 1, 1)
            for a_, R_, m_ in (("誤差（下）→ 表現（上）", rout, A), ("表現 → 表現（遠く）", rep, kf)): B[k_(a_)] = (a_, R_, any_of(fal), m_, 0, "E", 1, 0)
            s.merge = {k_("表現 → 抑え"): k_("表現 → 表現（近く）"), k_("表現 → 誤差（実際）"): k_("表現 → 表現（近く）"), k_("誤差（下）→ 表現（上）"): k_("表現 → 表現（遠く）")}
        if nz:
            zc = {**dict(rec=4., tgt=8., w0=1., kap=.01, mask=20., wake=28., gi=8.), **c.get("slp", {})}; s.zc = zc
            B += [("誤差 → 眠気", id_(SLP), any_of(er), c["Ke"], 0, "N", 0, 0), ("眠気どうし", id_(SLP), ih(SLP), nz // 2, 0, "N", 1, 0), ("信号② → 眠気の抑え", id_(SLI), ih(S2E), k // 2, 0, "N", 0, 0), ("眠気 → 眠気の抑え", id_(SLI), ih(SLP), nz // 2, 0, "N", 1, 0), ("眠気の抑え → 眠気", id_(SLP), ih(SLI), max(2, nzi // 2), 1, "N", 2, 0)]
            if "a7r" in s.on: q_ = np.union1d(iin, zi); B += [("眠気 → でたらめな抑え", np.sort(np.random.default_rng(c["seed"] + 77).permutation(iall)[:len(q_)]), ih(SLP), nz // 2, 0, "N", 1, 0)]      # 比べる相手：同じ本数を 場所を決めずに
            if "a7" in s.on: B += [("眠気 → 入口の所の抑え", np.union1d(iin, zi), ih(SLP), nz // 2, 0, "N", 1, 0)]
        # 受け手ごとの 始めの総量（1周に 1発ぶん × 本数。小さい一枚で 止まる条件を満たした値から）。[興奮 下から・興奮 それ以外・抑え細・抑え樹]
        S0 = np.zeros((n, 4)); isE = np.isin(cls, (EP, EM)); inh = np.isin(kd, (1, 2)); S0[:, 0], S0[:, 1] = 28 / 3, 56 / 3; S0[inh, 0], S0[inh, 1] = 10, 20; S0[isE, 0], S0[isE, 1] = 6, 12; S0[:, 2] = S0[:, 3] = 180; S0[isE | inh, 2:] = 18; S0[cls == HE] = (28, 28, 60, 100); S0[np.isin(cls, (S1E, S2E, S3E)), 2:] = 30
        if emo and not s.on & {"e2", "e3"}: S0[cls == CRY, 0] = 28 * s.target / c.get("em0", .2); S0[cls == LAU, 0] = 28 * s.target / c.get("ep0", 1.2)      # 始めの総量：ふだんの入りが 表現の体と同じになる量（送り手の ふだんの率で割る。【測】12-26 23時）
        if nz: S0[cls == SLP] = (28 * zc["w0"], zc["rec"], zc["mask"], 0); S0[cls == SLI] = (zc["wake"], zc["gi"], 0, 0)
        
        if c.get("outE"): B[:] = [(*b[:5], "W" if c["outE"] == 2 else "E", *b[6:]) if b[0] == "表現 → 出口" else b for b in B]
        if not c.get("outI", 1): B[:] = [(*b[:5], "N", b[4] + 1, b[7]) if b[0] in ("抑え(細) → 出口", "抑え(樹) → 出口") else b for b in B]
        if "m1" in s.on: B[:] = [(*b[:5], "E", *b[6:]) if b[5] == "O" else b for b in B]
        s.b_out = torch.as_tensor(np.array([b[0] == "表現 → 出口" for b in B]), device=dev); s.names = [b[0] for b in B]; snd, rcv, bun, w = [], [], [], []; cnt = np.zeros((n, 5)); jit = np.exp(g.normal(-.02, .2, n)); s.lines = []
        for j, (nm, R, f, m, p, rule, gr, nr) in enumerate(B):
            m_ = np.maximum(1, np.round(m * jit[R])).astype(int); r = np.repeat(R, m_); x = f(r); (x, r) = (x.astype(np.int32), r.astype(np.int32)) if c.get("lean") else (x, r); snd.append(x); rcv.append(r); bun.append(np.full(len(r), j, np.uint8)); co = 4 if p == 3 and rule == "P" else gr if rule != "I" else p + 1; np.add.at(cnt, (r, co), 1); s.lines.append(len(r))
            v_ = np.exp(g.normal(-.111, .47, len(r))) if rule != "P" else 2 * g.random(len(r)); w.append(v_.astype(np.float32) if c.get("lean") else v_); del v_, x, r
        L_ = [snd, rcv, bun, w]; del snd, rcv, bun, w
        for i_ in range(4): L_[i_] = np.concatenate(L_[i_])                   # lean：1つずつ つないで 元を捨てる（本番の大きさは 線が 1億本を越える）
        snd, rcv, bun, w = L_; del L_; s.E = E = len(snd); bp = np.array([b[4] for b in B], np.int16); br = np.array([RULES[b[5]] for b in B], np.int16); bg = np.array([b[6] for b in B], np.int16); co = np.where(br[bun] == 1, 4, np.where(br[bun] == 2, bp[bun] + 1, bg[bun]))
        for a_, b_ in s.merge.items(): bun[bun == a_] = b_; s.lines[b_] += s.lines[a_]; s.lines[a_] = 0
        # 組が1つしか無い受け手は その組が総量を全部持つ
        for a_, b_ in ((0, 1), (1, 0)): m_ = (cnt[:, a_] == 0) & (cnt[:, b_] > 0); S0[m_, b_] += S0[m_, a_]; S0[m_, a_] = 0
        for q_, v in (c["settle"] or {}).items(): S0[cls == q_, :4] *= v         # 落ち着いた先の値（体の種類ごとの倍率）から始める
        if emo and not e3 and c.get("emJ"): m_ = np.isin(cls, (CRY, LAU)); S0[m_, 0] = c["emJ"]; S0[m_, 1:4] *= c.get("emX", 1.)      # 泣き・笑い：集まりの中の線の総量 emJ（いまは 9.3）・一枚からの線の倍率 emX（12-27。始めの値だけ。束も式も足さない）
        if e3:
            for q_, v in ((CRY, (c.get("emJc", 20.), c["emD"], 20., 0)), (LAU, (c.get("emJl", 12.), c.get("emDl", c["emD"]), 20., 0)), (CRI, (0, c["emDi"], 0, 0)), (LAI, (0, c["emDi"], 0, 0))): S0[cls == q_] = v
            if "e4" in s.on: S0[cls == OUT, 0] = S0[cls == OUT, 0].max(); S0[cls == OUT, 1] = np.where(cnt[cls == OUT, 1] > 0, c.get("emOut", 30.), 0)
        S0 = np.c_[S0, np.full(n, .01 * 200)]; unit = np.where(cnt > 0, S0 / np.maximum(cnt, 1), 0); w = w * (unit.astype(np.float32) if c.get("lean") else unit)[rcv, co]; del co
        if c.get("nearF"):                                                # 一枚どうしの線（近く・遠く）を 別の組（列4。表現の体は 使っていない）へ分ける：始めの重さは同じまま
            nf = np.array([b[0] in ("表現 → 表現（近く）", "表現 → 表現（遠く）") for b in B]); q_ = np.bincount(rcv[nf[bun]], minlength=n).astype(float); R_ = np.flatnonzero(cls == REP); assert (cnt[R_, 4] == 0).all(); S0[R_, 4] = (unit[:, 1] * q_)[R_]; S0[R_, 1] -= S0[R_, 4]; cnt[R_, 4] = q_[R_]; cnt[R_, 1] -= q_[R_]
        if c.get("lean"): k_ = (snd.astype(np.uint64) * 2 + (bp[bun] != 3)) << np.uint64(40); k_ |= g.integers(0, 1 << 40, E, dtype=np.uint64); od = np.argsort(k_); del k_      # 送り手 → 予測の線が先 → くじ の順（lexsort と同じ並べ方。くじの引き方だけ違う）
        else: od = np.lexsort((g.random(E), bp[bun] != 3, snd))
        snd, rcv, bun, w = snd[od], rcv[od], bun[od], w[od]; p3 = bp[bun] == 3
        s.start = s.i(np.r_[0, np.cumsum(np.bincount(snd, minlength=N))]); s.deg = s.start[1:] - s.start[:-1]; s.degp = s.i(np.bincount(snd[p3], minlength=N))
        s.recv = torch.as_tensor((rcv * 4 + bp[bun]).astype(np.int32), device=dev); s.w = s.f(w); s.bun = torch.as_tensor(bun, device=dev); s.tag = torch.zeros(E, device=dev); s.w0 = s.w.clone() if E < 5e6 else None
        s.br, s.bco, s.bnear = s.i(br), s.i(np.where(br == 1, 4, np.where(br == 2, bp + 1, bg))), torch.as_tensor(np.array([bool(b[7]) for b in B]), device=dev)
        if c.get("nearF"): s.bco[s.i(np.flatnonzero(nf))] = 4
        s.S0, s.Sum, s.cnt = s.f(S0), s.f(S0), s.f(np.maximum(cnt, 1)); s.fac = torch.ones(n, 5, device=dev); s.acc = torch.zeros(n, 5, device=dev); s.moved = torch.zeros(len(B), device=dev); s.nswap = torch.zeros(len(B), device=dev)
        s.bnew = torch.where(s.br == 1, .25, .5).to(s.S0.dtype)      # 付け替えた線の始めの太さ（平均の何倍）。束ごと
        if not c.get("emCopy", 1): cp = [j for j, b_ in enumerate(B) if b_[0].startswith("出口の写し")]; s.br[cp] = 5; s.w[torch.as_tensor(np.isin(bun, cp), device=dev)] = 0.
        hin = np.flatnonzero((br[bun] == 4) & (cls[rcv] == HE)); o_ = np.argsort(rcv[hin], kind="stable"); s.hin = s.i(hin[o_]); s.hs = s.i(np.searchsorted(rcv[hin][o_], np.arange(n + 1)))      # 海馬の体ごとの 入る線の番号
        s.hids = s.i(he); s.is_h = torch.as_tensor(cls == HE, device=dev); s.is_rep = torch.as_tensor(cls == REP, device=dev); s.is_out = torch.as_tensor(np.isin(cls, (CRY, LAU, CRI, LAI) if c.get("outE") else (OUT, CRY, LAU, CRI, LAI)) if e3 else (cls == OUT) & (not c.get("outE")), device=dev); s.is_err = torch.as_tensor(isE, device=dev)
        s.core = torch.as_tensor(core, device=dev); s.isV = torch.zeros(n, dtype=torch.bool, device=dev); s.isV[slice(*s.outs.get("声", (0, 0)))] = True
        s.isO = torch.as_tensor(cls == OUT, device=dev); s.quiet = torch.as_tensor(np.isin(cls, (CRY, LAU)) & (not e3), device=dev); s.free = torch.as_tensor(np.isin(cls, (CRY, LAU, CRI, LAI)) & e3, device=dev); s.kz = s.kap; s.tg = s.f(np.where(np.isin(cls, (CRY, LAU)), s.targetH, np.where(cls == SLP, s.zc['tgt'] if nz else 1., np.where(cls == HE, s.targetH, np.where(inh, s.targetI, s.target))))); s.px, s.py = s.f(np.r_[X, np.full(N - ns, 0.)]), s.f(np.r_[Y, np.full(N - ns, 0.)])
        if "sd" in s.on: s.tg[s.is_rep] = s.f(spread(int((cls == REP).sum()), s.target, c["seed"]))
        s.homeo = torch.as_tensor(~isE & (cls != SLI) & ~((cls == OUT) & (not c.get("outH", 1))) & ~(np.isin(cls, (CRY, LAU, CRI, LAI)) & e3) & ~core, device=dev); s.is_z = torch.as_tensor(cls == SLP, device=dev)                          # 誤差の体は 率で総量を上下させない（静か ＝ 当たっている）
        # ---- 状態 ----
        z = lambda *k_: torch.zeros(*k_, device=dev); s.I = z(n * 4); s.fired = torch.zeros(N, dtype=torch.bool, device=dev); s.ring = torch.zeros(64, N, dtype=torch.bool, device=dev); s.t = 0; s.srate = z(N) + s.target; s.srate[n:] = 15.
        s.rate = s.tg.clone(); s.yf = z(n); s.amean = z(n) + .3; s.mark = z(n * 4); s.own = torch.zeros(n, dtype=torch.bool, device=dev); s.spk = z(N); s.pre50 = z(N); s.old50 = z(5, N); s.sf, s.ss = z(3) + s.target, z(3) + s.target
        s.sigid = [s.i(id_(q_)) for q_ in (S1E, S2E, S3E)]; s.S1 = s.S2 = torch.ones((), device=dev); s.sm = s.sf[0].clone(); s.nstep = 0; s.gen = torch.Generator(device=dev); s.gen.manual_seed(c["seed"] + 1); s.pre_g = z(N) + 1.; s.exc = torch.as_tensor(np.r_[~inh, np.ones(s.nx, bool)], device=dev)
        q_ = [{"表現 → 表現（近く）": 3, "表現 → 表現（遠く）": 3, "海馬 → 表現": 1, "出口の写し → 表現": 1, **({"入口 → 表現": 4, "誤差（下）→ 表現（上）": 4} if c.get("nearP", 0) >= 2 else {}), **({"入口 → 抑え": 8, "表現 → 抑え": 8} if c.get("toI") else {})}.get(b[0], 0) for b in B]; assert not (c.get("nearP", 0) >= 2 and c.get("inhB") == 1) and (c.get("nearP") or not c.get("toI")); s.isp = torch.as_tensor(np.array(q_, np.uint8), device=dev); pr_ = (s.isp[s.bun.long()] & 1) > 0      # nearP：1 見込みに数える束・2 その見込みとの差で学ぶ束
        s.pv, s.pvf, s.mkp, s.ef, s.jf = z(n), z(n), z(n), z(n), z(n * 2); s.pvm = z(n).index_add_(0, (s.recv[pr_] >> 2).long(), s.w[pr_]) * s.target * DT / 1000; s.eref = (s.exs(s.S0) * s.target * DT / 1000).clamp(min=1e-6); s.iref = (s.S0[:, 2:4] * s.targetI * DT / 1000).clamp(min=1e-6).reshape(-1).contiguous()
        if c.get("nearP", 0) >= 2: pl_ = (s.isp[s.bun.long()] & 4) > 0; s.jf[n:] = z(n).index_add_(0, (s.recv[pl_] >> 2).long(), s.w[pl_]) * s.target * DT / 1000

    def pvs(s): return (s.pvf / s.pvm.clamp(min=1e-6)).clamp(max=s.clip)      # 一枚からの入り ÷ ふだん

    def lo_(s): n = s.n; return (s.ef / s.jf[n:].clamp(min=1e-6)).clamp(max=s.clip)      # 下からの入り ÷ ふだん（nearP 2・3。ef ＝ 30ms の跡、jf の前半 ＝ この周の入り・後半 ＝ ふだん 2秒）

    def exs(s, S): return S[:, 0] + S[:, 1] + (torch.where(s.is_rep, S[:, 4], 0.) if s.c.get("nearF") else 0.)      # 受け手の 興奮の総量

    # ---- 1周：線を届ける（撃った線だけに触れる）＋ 着いた線に印 ----
    def deliver(s):
        lag = s.ring[(s.t - s.LAG) % 64]; lens = torch.cat([torch.where(s.fired, s.deg - s.degp, 0), torch.where(lag, s.degp, 0)]); st = torch.cat([s.start[:-1] + s.degp, s.start[:-1]])
        e, sn = s.expand(st, lens); ix = s.recv[e].long(); I = torch.zeros(s.n * 4, device=s.dev).index_add_(0, ix, s.w[e])
        if s.c["learn"]: s.tag[e] += s.pre_g[sn % s.N] * (torch.where((s.isp[s.bun[e].long()] & 2) > 0, s.mkp[ix >> 2], s.mark[ix] * (torch.where((s.isp[s.bun[e].long()] & 8) > 0, {1: 0., 2: -1.}[s.c["toI"]], 1.) if s.c.get("toI") else 1.)) if s.c.get("nearP") else s.mark[ix])
        if s.c.get("nearP"): k = (s.isp[s.bun[e].long()] & 1) > 0; s.pv.zero_().index_add_(0, ix[k] >> 2, s.w[e][k])
        if s.c.get("nearP", 0) >= 2: k = (s.isp[s.bun[e].long()] & 4) > 0; s.jf[:s.n].zero_().index_add_(0, ix[k] >> 2, s.w[e][k])
        return I

    def expand(s, st, lens):
        k = torch.nonzero(lens)[:, 0]; ln = lens[k]; j = torch.repeat_interleave(torch.arange(len(k), device=s.dev), ln); c = torch.cumsum(ln, 0) - ln; return st[k][j] + torch.arange(len(j), device=s.dev) - c[j], k[j]

    def cycle(s, pin):
        n = s.n; I = s.deliver(); s.el.step(I, torch.rand(n, generator=s.gen, device=s.dev), s.own); new = torch.cat([s.own, torch.rand(s.nx, generator=s.gen, device=s.dev) < pin])
        if s.c["learn"]:
            sp = s.own.float() * 1000 / DT; DR, D30 = math.exp(-DT / 2000), math.exp(-DT / 30); s.rate.mul_(DR).add_(sp, alpha=1 - DR); s.yf.mul_(D30).add_(sp, alpha=1 - D30); a = s.el.trk[:, 0]; s.amean.mul_(DR).add_(a, alpha=1 - DR)
            rel = torch.where(s.is_err, (a / s.amean.clamp(min=1e-4)).clamp(max=s.clip) - 1, ((s.yf / s.rate.clamp(min=.3)).clamp(max=s.clip) - 1) * (s.rate / s.tg).clamp(max=1)); m = s.mark.view(n, 4)
            m[:, 0] = rel * torch.where(s.is_out, 1., s.S2); m[:, 1] = m[:, 2] = s.inh_mark()
            if s.c.get("nearP"): s.pvf.mul_(D30).add_(s.pv, alpha=1 - D30); s.pvm.mul_(DR).add_(s.pv, alpha=1 - DR); s.mkp.copy_(((s.yf / s.rate.clamp(min=.3)).clamp(max=s.clip) - (s.pvf / s.pvm.clamp(min=1e-6)).clamp(max=s.clip)) * (s.rate / s.tg).clamp(max=1) * s.S2 * s.is_rep)      # 一枚どうしの線の印：自分の撃ち − 一枚からの見込み（どちらも ふだんで割る）
            if s.c.get("nearP", 0) >= 2: n_ = s.n; s.ef.mul_(D30).add_(s.jf[:n_], alpha=1 - D30); s.jf[n_:].mul_(DR).add_(s.jf[:n_], alpha=1 - DR); s.mkp.copy_((s.lo_() - (s.pvs() if s.c["nearP"] == 3 else 1.)) * (s.rate / s.tg).clamp(max=1) * s.S2 * s.is_rep)
            if s.c.get("inhB") == 2: m[:, 1:3] = torch.where(s.is_rep, s.yf / s.tg - 1, m[:, 1])[:, None]      # 表現の体への抑えの印：いまの撃ち（30ms）÷ 目標 − 1。率の目標は そのまま
            if s.c.get("inhB") == 1: J = I.view(n, 4); s.ef.mul_(D30).add_(J[:, 0], alpha=1 - D30); s.jf.mul_(D30).add_(J[:, 1:3].reshape(-1), alpha=1 - D30); m[:, 1:3] = torch.where(s.is_rep[:, None], (s.ef / s.eref).clamp(max=s.clip)[:, None] - (s.jf / s.iref).clamp(max=s.clip).view(n, 2), m[:, 1:3])      # 表現の体への抑えの印：興奮 − 抑え
            s.srate.mul_(DR).add_(new.float(), alpha=(1 - DR) * 1000 / DT); s.pre_g = torch.where(s.exc, s.target / s.srate.clamp(min=.5), 1.)
            old = s.ring[(s.t - s.LATE) % 64]; e, _ = s.expand(s.start[:-1], torch.where(old, s.degp, 0)); d = torch.where(s.is_err, s.el.trk[:, 0] - s.el.trk[:, 6], 0.) * s.S2; s.tag[e] += d[(s.recv[e] >> 2).long()]      # 予測の線：40周あとに 実際 − 予測
            d50 = math.exp(-DT / 50); s.pre50.mul_(d50).add_(new.float(), alpha=1 - d50)
        s.ring[s.t % 64] = new; s.fired = new; s.spk += new; s.t += 1

    def inh_mark(s):
        """抑えの線の印：受け手の率 ÷ 目標 − 1。誤差の体は 強める側だけ（静か ＝ 当たっている、なので 静かだからと抑えを外さない）"""
        v = s.rate / s.tg - 1; return torch.where(s.is_err | s.quiet, v.clamp(min=0), v) if s.c["errinh"] == "up" else v

    def settled(s):
        """体の種類ごとの いまの総量 ÷ 始めの総量（興奮 下・興奮 横・抑え細・抑え樹）"""
        A = torch.zeros(s.n, 5, device=s.dev).index_put_(((s.recv >> 2).long(), s.bco[s.bun.long()]), s.w, accumulate=True); r = {}
        for q in range(15):
            i = torch.as_tensor(s.cls == q, device=s.dev); r[q] = [round(float(A[i, j].sum() / s.S0[i, j].sum()), 2) if float(s.S0[i, j].sum()) > 0 and float(A[i, j].sum()) > 0 else 1. for j in range(4)]
        return r

    def step(s, pin):
        """1歩（10.67ms ＝ 10周）。pin：入口の送り手ごとの 1周に撃つ見込み。返すのは この歩に撃った数（体 ＋ 入口）"""
        s.spk.zero_()
        for _ in range(CYC): s.cycle(pin)
        for j, q in enumerate(s.sigid):                                       # 信号 ＝ 体の撃ちの率。いま ÷ 普段（2秒）
            r = s.spk[q].mean() * 1000 / STEP; tf = 427. if j == 0 else 100.; s.sf[j] += (1 - math.exp(-STEP / tf)) * (r - s.sf[j]); s.ss[j] += (1 - math.exp(-STEP / 2000)) * (r - s.ss[j])
        v = (s.sf / s.ss.clamp(min=.3)).clamp(max=s.clip); s.S1, s.S2 = v[0].clone(), v[1].clone()
        if s.c.get("s1med"): s.sm = s.sm * torch.exp(STEP / 60000 * torch.sign(s.sf[0] - s.sm)); s.S1 = (s.sf[0] / s.sm.clamp(min=.3)).clamp(max=s.clip)
        if s.c["learn"]: s.hippo(); s.sweep()
        s.old50 = torch.cat([s.pre50[None], s.old50[:-1]]); s.nstep += bool(s.c["learn"]); return s.spk      # 学びの回りの数え：学ばない歩は進めない（進めると、回りの途中で測りを挟んだ時に 総量を数えかけのまま戻し、重さが 2倍前後に跳ねた。12-31。本体にも同じ所がある）

    # ---- 海馬：撃った体に入る線・一枚へ出る線を いまの形へ寄せる ----
    def hippo(s):
        if "h1" in s.on: return s.hippo_d()
        return s.hippo_p()

    def hippo_d(s):
        """差で書く：y ＝ いま着いている形での入り具合（覚えた形そのものなら 1）。撃った体は 1、撃たないのに y が .3 を越えた体は 0 へ。戻る線も 海馬ぜんぶの予測との差で"""
        hh = s.hids; f = s.spk[hh] > 0
        if not bool(f.any()): return
        ln = torch.zeros(s.n, dtype=torch.long, device=s.dev); ln[hh] = (s.hs[1:] - s.hs[:-1])[hh]; q, r = s.expand(s.hs[:-1], ln); e = s.hin[q]; co = s.bco[s.bun[e].long()]; sd = torch.searchsorted(s.start, e, right=True) - 1
        x = torch.where(co == 1, s.old50[-1][sd], s.pre50[sd]); K = r * 2 + co; ad = lambda v: torch.zeros(s.n * 2, device=s.dev).index_add_(0, K, v); X1, X2 = ad(x), ad(x * x); y = ad(s.w[e] * x) * X1 / (s.Sum[:, :2].reshape(-1) * X2).clamp(min=1e-9); T = torch.zeros(s.n, device=s.dev); T[hh] = f.float(); T = T.repeat_interleave(2)
        g = torch.where((T > 0) | (y > .3), (1 - (1 - s.beta) ** 1.) * s.S2 * (T - y), 0.).clamp(-1, 1) * (X1 > 1e-6); d = g[K] * s.Sum[r, co] * x / X1[K].clamp(min=1e-6); nw = (s.w[e] + d).clamp(min=0); s.moved.index_add_(0, s.bun[e].long(), (nw - s.w[e]).abs()); s.w[e] = nw
        h = hh[f]; ln = torch.zeros(s.N, dtype=torch.long, device=s.dev); ln[h] = s.deg[h]; e, sd = s.expand(s.start[:-1], ln); r = (s.recv[e] >> 2).long(); k = s.is_rep[r]; e, r = e[k], r[k]; on = s.smax * (s.exs(s.Sum)[r] if s.c.get("nearF") else s.Sum[r].sum(1) - s.Sum[r, 2:].sum(1)); m = torch.zeros(s.n, device=s.dev).index_add_(0, r, s.w[e]) / torch.bincount(r, minlength=s.n).clamp(min=1)
        nw = (s.w[e] + s.beta * s.S2 * (on * (s.yf[r] > s.rate[r].clamp(min=1.)).float() - m[r])).clamp(min=0); s.moved.index_add_(0, s.bun[e].long(), (nw - s.w[e]).abs()); s.w[e] = nw

    def hippo_p(s):
        h = s.hids[s.spk[s.hids] > 0]
        if not len(h): return
        be = (1 - (1 - s.beta) ** s.spk[h]) * s.S2; be = be.clamp(max=1); L = torch.zeros(s.n, device=s.dev); L[h] = be
        ln = torch.zeros(s.n, dtype=torch.long, device=s.dev); ln[h] = (s.hs[1:] - s.hs[:-1])[h]; q, r = s.expand(s.hs[:-1], ln); e = s.hin[q]; co = s.bco[s.bun[e].long()]; sd = torch.searchsorted(s.start, e, right=True) - 1
        x = torch.where(co == 1, s.old50[-1][sd], s.pre50[sd]); t = torch.zeros(s.n * 2, device=s.dev).index_add_(0, r * 2 + co, x); ok = t[r * 2 + co] > 1e-6; new = x / t[r * 2 + co].clamp(min=1e-6) * s.Sum[r, co]; d = torch.where(ok, L[r] * (new - s.w[e]), 0.); s.w[e] += d; s.moved.index_add_(0, s.bun[e].long(), d.abs())
        ln = torch.zeros(s.N, dtype=torch.long, device=s.dev); ln[h] = s.deg[h]; e, sd = s.expand(s.start[:-1], ln); r = (s.recv[e] >> 2).long(); k = s.is_rep[r]; e, sd, r = e[k], sd[k], r[k]; on = s.smax * s.exs(s.Sum)[r] if s.c.get("nearF") else s.smax * s.Sum[r].sum(1) - s.Sum[r, 2:].sum(1) * s.smax
        if s.hk != 1: on = on * s.hk                                           # hipK：海馬 → 表現 の1本の強さを 本数で割る（基準 hipK 本）。本数が増えても 戻りの合計が同じ（12-31。本番 293本で 合計が 15倍になり 中身が消えた）
        d = L[sd] * (on * (s.yf[r] > s.rate[r].clamp(min=1.)).float() - s.w[e]); s.w[e] += d; s.moved.index_add_(0, s.bun[e].long(), d.abs())

    # ---- 40歩で全部の線を1回り：印を重さへ・総量を戻す・弱い線を付け替える ----
    def sweep(s):
        k = s.nstep % s.ROUND; rd = s.nstep // s.ROUND; C = (s.E + s.ROUND - 1) // s.ROUND; e = slice(k * C, min(s.E, (k + 1) * C)); b = s.bun[e].long(); r4 = s.recv[e].long(); r = r4 >> 2; ru, co = s.br[b], s.bco[b]; w, t = s.w[e], s.tag[e]; un = s.S0[r, co] / s.cnt[r, co]
        su = s.exs(s.Sum)[r]; dw = torch.where(ru == 0, s.etaW * s.Sum[r, co] / s.cnt[r, co] * t, torch.where(ru == 1, s.etaP * t / s.cnt[r, 4], torch.where(ru == 2, s.etaI * t / s.cnt[r, co], torch.where(ru == 3, s.etaW * s.Sum[r, co] / s.cnt[r, co] * t * (s.S1 - 1), 0.))))
        if "m1" in s.on: ou = s.b_out[b]; dw = torch.where(ru == 0, s.etaW * s.Sum[r, co] / s.cnt[r, co] * t * torch.where(ou, s.S1 - 1, 1.), dw)
        cap = torch.where(ru == 2, 1200 / s.cnt[r, co], torch.where(ru == 1, 1e9, s.smax * su)); nw = torch.minimum((w + dw).clamp(min=0), torch.maximum(cap, w * (ru >= 4))) * torch.where((ru == 0) | (ru >= 3), s.fac[r, co], 1.)
        s.moved.index_add_(0, b, (nw - w).abs()); t = torch.where((ru == 3) | (s.b_out[b] if "m1" in s.on else False), t * math.exp(-s.ROUND * STEP / 2000), 0.)
        # 付け替え：この切れの中で i と (a − i) を組にし、同じ束の弱い線どうしなら 受け手を取り替える
        m = len(b); a = int(torch.randint(0, m, (1,), generator=s.gen, device=s.dev)); j = (a - torch.arange(m, device=s.dev)) % m; weak = (nw < s.prune * un * (s.Sum[r, co] / s.S0[r, co].clamp(min=1e-9))) & (ru < 4); q = torch.rand(m, generator=s.gen, device=s.dev) < s.pprune * (s.S2 if "a1" in s.on else 1.)
        sd = torch.searchsorted(s.start, torch.arange(e.start, e.stop, device=s.dev), right=True) - 1; lim = 2.5 * s.c["near"]; nearok = ~s.bnear[b] | ((s.px[sd] - s.px[r[j]]).abs().le(lim) & (s.py[sd] - s.py[r[j]]).abs().le(lim)); ok = weak & nearok & (sd != r[j]); sw = ok & ok[j] & (b == b[j]) & (q | q[j]) & (j != torch.arange(m, device=s.dev))
        r4n = torch.where(sw, r4[j], r4); rn = r4n >> 2; s.recv[e] = r4n.to(torch.int32); nw = torch.where(sw & ~((s.isp[b] & 2) > 0) if s.c.get("nearF") == 2 else sw, s.bnew[b] * s.Sum[rn, co] / s.cnt[rn, co], nw); t = torch.where(sw, 0., t); s.nswap.index_add_(0, b, sw.float()); s.w[e], s.tag[e] = nw, t
        if rd % s.NORM == 0: s.acc.index_put_((rn, co), nw, accumulate=True)
        if k == s.ROUND - 1:
            s.fac.fill_(1.)
            f = torch.where(s.homeo, (1 + s.kap * (1 - s.rate / s.tg)).clamp(min=.7), 1.)[:, None]
            if "a9" in s.on: z_ = (1 + s.zc["kap"] * (1 - s.rate / s.tg)).clamp(min=.7); f = torch.where(s.is_z, z_, f[:, 0])[:, None]
            if s.on & {"e1", "e1r", "e2"}: f = torch.where(s.quiet, (1 + s.kz * (1 - s.rate / s.tg)).clamp(min=.7), f[:, 0])[:, None]
            o = s.Sum[:, :2].clone(); s.Sum[:, :2] = torch.minimum(torch.maximum(o * f, .25 * s.S0[:, :2]), s.sumx * s.S0[:, :2]); s.fac[:, :2] = torch.where(o > 0, s.Sum[:, :2] / o.clamp(min=1e-9), 1.)
            if rd % s.NORM == 0 and "h1" in s.on: s.Sum[:, :2] = torch.where(s.is_h[:, None] & (s.acc[:, :2] > 0), s.acc[:, :2] * s.fac[:, :2], s.Sum[:, :2]).clamp(max=1e9); s.acc[:, :2] = torch.where(s.is_h[:, None], s.Sum[:, :2] / s.fac[:, :2].clamp(min=1e-9), s.acc[:, :2])
            s.free_sum(rd)
            if rd % s.NORM == 0: s.fac[:, :2] = torch.where(s.acc[:, :2] > 0, s.Sum[:, :2] / s.acc[:, :2].clamp(min=1e-9), 1.); s.acc.zero_()

    def free_sum(s, rd):
        """e3 の学ぶ2束：総量 ＝ いまの重さの和（始めの 1/4〜10倍の中）。e4 の 集まり → 声の体 は 始めのまま"""
        if s.c.get("nearF"):                                              # 一枚どうしの線：総量 ＝ いまの重さの和（始めの 1/4〜10倍の中）。学びで減った分・増えた分を 戻さない。率を目標へ戻す上下は 掛ける
            f = s.is_rep; o = s.Sum[f, 4]; a = s.acc[f, 4]; o = torch.where(a > 0, a, o) if rd % s.NORM == 0 else o; h = (1 + s.kap * (1 - s.rate[f] / s.tg[f])).clamp(min=.7); q = torch.minimum(torch.maximum(o * h, .25 * s.S0[f, 4]), s.sumx * s.S0[f, 4]); s.Sum[f, 4] = q; s.fac[f, 4] = torch.where(o > 0, q / o.clamp(min=1e-9), 1.)
        if "e4" in s.on: f = s.isO; s.Sum[f, 1] = s.S0[f, 1]; s.fac[f, 1] = 1.; s.acc[f, 1] = s.S0[f, 1]
        if rd % s.NORM == 0 and s.c.get("outS", 1) in (0, 2): f = s.isV; s.Sum[f, 0] = torch.where(s.acc[f, 0] > 0, torch.minimum(torch.maximum(s.acc[f, 0], .25 * s.S0[f, 0]), s.sumx * s.S0[f, 0]), s.Sum[f, 0])
        if rd % s.NORM == 0 and "e3" in s.on: f = s.free; s.Sum[f, 1] = torch.where(s.acc[f, 1] > 0, torch.minimum(torch.maximum(s.acc[f, 1], .25 * s.S0[f, 1]), s.sumx * s.S0[f, 1]), s.Sum[f, 1])

    def report(s):
        """束ごとの 線の本数・動いた重さ（始めの重さの和に対して）・付け替えた本数"""
        tot = torch.zeros(len(s.names), device=s.dev).index_add_(0, s.bun.long(), s.w); return [(nm, s.lines[j], float(s.moved[j] / tot[j].clamp(min=1e-9)), int(s.nswap[j])) for j, nm in enumerate(s.names)]
