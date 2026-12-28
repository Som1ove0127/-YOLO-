# -*- coding: utf-8 -*-
import sys, matplotlib
sys.stdout.reconfigure(encoding="utf-8")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib import font_manager as fm

SUN = r"C:\Windows\Fonts\simsun.ttc"; HEI = r"C:\Windows\Fonts\simhei.ttf"
fm.fontManager.addfont(SUN); fm.fontManager.addfont(HEI)
plt.rcParams["font.family"] = "SimSun"
plt.rcParams["axes.unicode_minus"] = False

INK="#1A1A1A"; LINE="#5A6672"; FILL="#F3F6FA"; ACC="#1F4E79"; PALE="#DCE6F1"

def box(ax,x,y,w,h,t,fs=9.2,bold=False,fc=FILL,ec=LINE,lw=0.9,ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.035",
                 linewidth=lw,facecolor=fc,edgecolor=ec,linestyle=ls))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=INK,
            fontweight="bold" if bold else "normal",linespacing=1.45)

def arrow(ax,x1,y1,x2,y2,ls="-",rad=0.0,color=LINE):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,
                 linewidth=0.9,color=color,linestyle=ls,shrinkA=2,shrinkB=2,
                 connectionstyle=f"arc3,rad={rad}"))

def canvas(w,h,xlim,ylim):
    fig,ax = plt.subplots(figsize=(w,h),dpi=300)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); fig.subplots_adjust(0,0,1,1)
    return fig,ax

# 图1 HIPO
fig,ax = canvas(6.6,4.2,(0,10),(0,9.2))
box(ax,3.3,7.85,3.4,0.95,"灶台离人干烧\n预警系统",fs=10,bold=True,fc=PALE)
mods=[(0.25,"设备接入\n与标定"),(2.7,"火焰锅具\n检测"),(5.15,"离人判定\n与预警"),(7.6,"记录回放\n与权限")]
for x,t in mods:
    box(ax,x,6.25,2.15,0.95,t,fs=9.2,bold=True)
    arrow(ax,5.0,7.85,x+1.075,7.22)
subs=[["设备注册","画面预览","灶台区域标定"],["帧抽取","YOLO 推理","火焰/锅具/人体框"],
      ["人在场计时","分级阈值","煲汤豁免","通知推送"],["事件落库","截图回放","本地存储","权限设置"]]
for i,(x,_) in enumerate(mods):
    n=len(subs[i]); top=5.55; gap=1.06
    for j,s in enumerate(subs[i]):
        y=top-j*gap
        box(ax,x+0.05,y,2.05,0.78,s,fs=8.4)
        arrow(ax,x+1.075,6.25 if j==0 else y+gap, x+1.075, y+0.78, color=LINE)
ax.text(5.0,0.55,"图 1  系统 HIPO 结构图",ha="center",fontsize=9.6,color=ACC,fontweight="bold")
fig.savefig(r"se_lab\figs\fig1_hipo.png",dpi=300,facecolor="white"); plt.close(fig)

# 图2 检测流程
fig,ax = canvas(4.6,6.2,(0,6),(0,12))
steps=[("开始：摄像头取帧",9.9,0),("图像预处理（缩放/去噪）",8.55,0),("YOLO 推理：火焰/锅具/人体",7.2,0),
       ("置信度 ≥ 阈值？",5.85,1),("输出目标框与类别",4.35,0),("写入帧结果缓存",3.0,0),("结束",1.65,0)]
for t,y,_ in steps:
    if t.endswith("？"):
        ax.add_patch(FancyBboxPatch((1.35,y),3.3,0.75,boxstyle="round,pad=0.01,rounding_size=0.03",
                     linewidth=0.9,facecolor="#FFFFFF",edgecolor=LINE))
        ax.text(3.0,y+0.375,t,ha="center",va="center",fontsize=9.0,color=INK)
    else:
        box(ax,1.35,y,3.3,0.75,t,fs=9.0)
for i in range(len(steps)-1):
    arrow(ax,3.0,steps[i][1],3.0,steps[i+1][1]+0.75)
arrow(ax,4.65,6.22,5.5,6.22); ax.text(5.05,6.42,"否",fontsize=8.6,ha="center",color=INK)
ax.plot([5.5,5.5],[6.22,1.5],color=LINE,lw=0.9,ls="--")
arrow(ax,5.5,1.5,3.0,1.5,ls="--"); ax.text(4.2,1.62,"丢弃该帧",fontsize=8.6,ha="center",color=INK)
ax.text(3.0,0.85,"图 2  火焰与锅具检测流程图",ha="center",fontsize=9.6,color=ACC,fontweight="bold")
fig.savefig(r"se_lab\figs\fig2_detect.png",dpi=300,facecolor="white"); plt.close(fig)
print("fig1/fig2 ok")
