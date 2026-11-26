"""Render shared-photo calorie errors and the different 22-photo output denominators."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/commercial_nutrients_2024_v1/paired_locked_v1"
NAMES = {
    "Latte Coffee with Full Cream Milk":"全脂奶拿铁", "Boiled Egg":"水煮蛋", "Potato Chips":"薯片",
    "Eggs on toast with butter":"黄油鸡蛋吐司", "Hamburger":"汉堡", "Bibimbap":"韩式拌饭",
    "Spaghetti Bolognese":"肉酱意面", "Beef Pho":"越南牛肉粉", "Beef and Vegetable Stir Fry":"牛肉炒蔬菜",
}


def main():
    data = OUT/"paired_cases.json"
    lock = json.loads((OUT/"score_lock.json").read_text())
    if sha256(data.read_bytes()).hexdigest() != lock["rows_sha256"]:
        raise ValueError("Published paired observations have changed")
    rows = json.loads(data.read_text())
    apps = ["Fastic","Foodvisor","HealthifyMe","MyFitnessPal"]
    research = "foodcal_cafe1_selected_research"
    methods = [*apps,research]
    labels = [*apps,"本地研究"]
    shared = [r for r in rows if r["reference_kcal"] is not None and all(r["energy"][a] is not None for a in methods)]
    if len(shared) != 9 or set(NAMES) != {r["case"] for r in shared}:
        raise ValueError("Unexpected shared subset")
    error = np.array([[abs(r["energy"][m]-r["reference_kcal"]) for m in methods] for r in shared])
    counts = [sum(r["energy"][m] is not None for r in rows) for m in [*methods,"foodcal_open"]]
    for family in ("PingFang SC","Heiti SC","Noto Sans CJK SC","Source Han Sans SC","Arial Unicode MS"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = family
        break
    plt.rcParams["axes.unicode_minus"] = False
    fig, (heat, bars) = plt.subplots(1,2,figsize=(13.6,6.35),gridspec_kw={"width_ratios":[1.9,1]})
    fig.subplots_adjust(left=.12,right=.962,top=.75,bottom=.15,wspace=.43)
    fig.text(.035,.94,"同一批餐照的整份热量误差",fontsize=24,weight="bold",color="#102d38")
    fig.text(.035,.885,"2024 年受测的商业版本与本地研究模型   ·   四款应用共同有结果的 9 张",fontsize=13,color="#355361")
    cmap = colors.LinearSegmentedColormap.from_list("energy_error",["#f4f6ef","#f3d19c","#d18157","#872d2b"])
    heat.imshow(error,cmap=cmap,norm=colors.PowerNorm(.55,vmin=0,vmax=error.max()),aspect="auto")
    for i,j in np.ndindex(error.shape):
        heat.text(j,i,f"{error[i,j]:.1f}",ha="center",va="center",fontsize=11,
                  color="white" if error[i,j] >= 310 else "#25333b")
    heat.set_title("逐图绝对误差（千卡）",loc="left",pad=28,fontsize=14,weight="bold")
    heat.set_yticks(range(9),[NAMES[r["case"]] for r in shared],fontsize=11)
    heat.set_xticks(range(5),labels,fontsize=10)
    heat.tick_params(top=True,bottom=False,labeltop=True,labelbottom=False,length=0,pad=5)
    heat.set_yticks(np.arange(.5,9,1),minor=True)
    heat.set_xticks(np.arange(.5,5,1),minor=True)
    heat.grid(which="minor",color="white",linewidth=1.3)
    heat.tick_params(which="minor",length=0)
    heat.axhline(2.5,color="white",lw=3)
    for axis in (heat,bars):
        for spine in axis.spines.values(): spine.set_visible(False)
    bars.set_title("有整份热量数值的照片（共 22 张）",loc="left",pad=28,fontsize=14,weight="bold")
    bars.barh(range(6),[22]*6,height=.46,color="#ecf0ef")
    bars.barh(range(6),counts,height=.46,color=["#447887"]*4+["#a76637","#465256"])
    bars.set_yticks(range(6),[*labels,"默认网页"],fontsize=10)
    bars.invert_yaxis()
    bars.set_xlim(0,24)
    bars.set_xticks([])
    bars.tick_params(axis="y",length=0,pad=5)
    for i,count in enumerate(counts):
        bars.text(22.5,i,str(count),va="center",ha="left",fontsize=11,color="#263e4b")
    fig.text(.035,.072,"论文给出 17 张的整份参考热量。未公布与未返回均保留为缺失。默认网页需取得同名菜的重量及营养来源。",fontsize=10,color="#355361")
    fig.text(.035,.032,"来源  Li 等，Nutrients 2024, 16, 2573，表 9–10 与补图 S1。本地方法在同批出版附图推理后封存预测。",fontsize=9,color="#547180")
    fig.savefig(OUT/"paired_energy.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
