"""人の網の割り当て（Cole-Anticevic Brain-wide Network Partition、Ji ほか 2019 NeuroImage、HCP 337人）で
① 小脳の点（体積）がどの網にどれだけ割り当てられているか ② 網の領野（Glasser の区画）がどの網に入るか を数える（容器で。網は使わない）
  git clone --depth 1 https://github.com/ColeLab/ColeAnticevicNetPartition.git cabnp
  python3 cabnp_cerebellum.py cabnp
"""
import sys, collections
import numpy as np, nibabel as nib
D = sys.argv[1] if len(sys.argv) > 1 else "cabnp"
img = nib.load(f"{D}/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_netassignments_LR.dlabel.nii")
d = np.asarray(img.get_fdata()).ravel().astype(int)
lab = img.header.get_axis(0).label[0]
cnt, tot = collections.Counter(), 0
for name, sl, _ in img.header.get_axis(1).iter_structures():
    if "CEREBELLUM" in name:
        v = d[sl]; tot += len(v); cnt.update(v.tolist())
print(f"① 小脳の点 {tot}")
for k, c in cnt.most_common():
    print(f"  {lab[k][0]:22s} {100 * c / tot:5.1f}%")
key = [l.rstrip("\n").split("\t") for l in open(f"{D}/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt")][1:]
g = {r[11]: r[8] for r in key if r[11] != "NA"}
M = {"聴覚": ["A1"], "連合": ["LBelt", "MBelt", "PBelt"], "高次": ["A4", "A5"], "運動": ["4"], "補足": ["6mp"], "前補足": ["6ma", "SCEF"],
     "44": ["44"], "45": ["45"], "STS1": ["STSda", "STSdp"], "STS2": ["STSva", "STSvp"], "中側頭回の後ろ": ["TE1p"], "TPJ": ["PSL", "STV", "TPOJ1"],
     "視覚": ["V1"], "（参考）話す運動の近く": ["55b", "6v", "6r"]}
print("② 網の領野 → Glasser の区画 → 人の網（左・右）。区画の当てはめは組み表_版103 の【C】")
for m, ps in M.items():
    print(f"  {m}：" + " ／ ".join(f"{p} 左 {g.get('L_' + p + '_ROI', '?')}・右 {g.get('R_' + p + '_ROI', '?')}" for p in ps))
