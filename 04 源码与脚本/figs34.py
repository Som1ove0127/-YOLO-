# -*- coding: utf-8 -*-
import sys, matplotlib
sys.stdout.reconfigure(encoding="utf-8")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib import font_manager as fm
for f in (r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\simhei.ttf"): fm.fontManager.addfont(f)
plt.rcParams["font.family"]="SimSun"; plt.rcParams["axes.unicode_minus"]=False
INK="#1A1A1A"; LINE="#5A6672"; FILL="#F3F6FA"; ACC="#1F4E79"

def box(ax,x,y,w,h,t,fs=8.8,bold=False,fc=FILL):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.03",
                 linewidth=0.9,facecolor=fc,edgecolor=LINE))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=INK,
            family="SimHei" if bold else "SimSun",linespacing=1.4)
def diamond(ax,cx,cy,w,h,t,fs=8.6):
    ax.add_patch(plt.Polygon([[cx,cy+h/2],[cx+w/2,cy],[cx,cy-h/2],[cx-w/2,cy]],closed=True,fill=False,edgecolor=LINE,lw=0.9))
    ax.text(cx,cy,t,ha="center",va="center",fontsize=fs,color=INK,linespacing=1.3)
def arrow(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=10.5,linewidth=0.9,color=LINE,shrinkA=1,shrinkB=1))
def canvas(w,h,xlim,ylim):
    fig,ax=plt.subplots(figsize=(w,h),dpi=300); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); fig.subplots_adjust(0,0,1,1); return fig,ax

# ---------- 图3 ----------
fig,ax = canvas(5.2,6.4,(0,8),(0,13.8))
C=3.15; W=3.3
box(ax,C-W/2,12.45,W,0.72,"每帧结果汇总（火/锅/人/蒸汽）",fs=8.4)
diamond(ax,C,11.05,3.5,1.45,"检测到火焰\n或锅具？",fs=8.2)
diamond(ax,C,9.05,3.5,1.45,"厨房区域内\n有人？",fs=8.2)
diamond(ax,C,7.05,3.5,1.45,"处于豁免\n状态？",fs=8.2)
box(ax,C-W/2,5.35,W,0.7,"离人计时 +1 秒",fs=8.4)
diamond(ax,C,4.15,3.9,1.6,"离人 ≥180 秒 且\n蒸汽等级 ≥2？",fs=8.2)
box(ax,0.75,2.85,5.0,0.72,"分级预警：屏幕提示 → 响铃 → 手机推送",fs=8.0)
box(ax,C-W/2,1.75,W,0.68,"记录事件、截图、时长",fs=8.4)
box(ax,C-W/2,0.75,W,0.62,"结束",fs=8.6)
arrow(ax,C,12.45,C,11.78)
arrow(ax,C,10.32,C,9.78); ax.text(C+0.1,10.05,"否",fontsize=8.2)
arrow(ax,C,8.32,C,7.78); ax.text(C+0.1,8.05,"否",fontsize=8.2)
arrow(ax,C,6.32,C,6.05); ax.text(C+0.1,6.15,"否",fontsize=8.2)
arrow(ax,C,5.35,C,4.95)
arrow(ax,C,3.35,C,3.58); ax.text(C+0.1,3.45,"是",fontsize=8.2)
arrow(ax,C,2.85,C,2.43)
arrow(ax,C,1.75,C,1.37)
# 右侧否分支
xs=5.05
box(ax,5.35,10.62,2.3,0.62,"计时归零",fs=8.4,fc="#FFFFFF")
box(ax,5.35,8.62,2.3,0.62,"计时归零",fs=8.4,fc="#FFFFFF")
box(ax,5.35,6.62,2.3,0.62,"暂停计时",fs=8.4,fc="#FFFFFF")
for y in (11.05,9.05,7.05):
    arrow(ax,C+1.75,y,C+1.75,y)
    arrow(ax,C+ (1.75 if True else 0), y, 5.35, y)
ax.text(C,0.32,"图 3  离人判定与分级预警流程图",ha="center",fontsize=9.2,color=ACC,family="SimHei")
fig.savefig(r"se_lab\figs\fig3_alert.png",dpi=300,facecolor="white"); plt.close(fig)

# ---------- 图4 ----------
fig,ax = canvas(6.0,4.0,(0,12),(0,8))
def ent(x,y,w,h,t,attrs):
    ax.add_patch(Rectangle((x,y),w,h,fill=True,facecolor=FILL,edgecolor=LINE,lw=0.9))
    ax.plot([x,x+w],[y+h-0.45,y+h-0.45],color=LINE,lw=0.8)
    ax.text(x+w/2,y+h-0.22,t,ha="center",va="center",fontsize=9.0,family="SimHei",color=INK)
    ax.text(x+w/2,y+(h-0.45)/2,attrs,ha="center",va="center",fontsize=7.6,color=INK,linespacing=1.5)
ent(0.5,5.6,3.1,1.6,"设备 device","设备编号、安装位置\n分辨率、在线状态")
ent(8.4,5.6,3.1,1.6,"灶台区域 zone","区域编号、多边形坐标\n绑定设备、标定时间")
ent(0.5,1.6,3.1,1.6,"事件 event","事件编号、发生时间\n等级、持续时长、截图")
ent(8.4,1.6,3.1,1.6,"用户 user","用户编号、角色\n通知方式、权限")
def rel(cx,cy,t):
    ax.text(cx,cy,t,ha="center",va="center",fontsize=8.4,color=INK,family="SimSun")
arrow(ax,3.6,6.4,8.4,6.4); rel(6.0,6.4,"标定  1 : N")
arrow(ax,9.95,5.6,9.95,3.2); rel(9.95,4.4,"产生\n1 : N")
arrow(ax,3.6,2.4,8.4,2.4); rel(6.0,2.4,"接收  1 : N")
ax.text(6.0,0.55,"图 4  系统 E-R 图",ha="center",fontsize=9.2,color=ACC,family="SimHei")
fig.savefig(r"se_lab\figs\fig4_er.png",dpi=300,facecolor="white"); plt.close(fig)
print("ok")
