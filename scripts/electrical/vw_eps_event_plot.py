#!/usr/bin/env python3
# 使い方: uv run python scripts/electrical/vw_eps_event_plot.py <seg> <セグメントの初めからの秒> <印の長さ [s]> <png>
# VW の EPS_HCA_Status の印の前後: openpilot の HCA_01 (src 128) の指令と EPS の状態・運転者のトルク
# 定義: opendbc vw_mqb.dbc (data/opendbc/vw_mqb.dbc) の HCA_01・LH_EPS_03・ESP_21
import sys,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R='/Users/hikage/work/near_miss_filtering'; sys.path.insert(0,R+'/src'); sys.path.insert(0,R+'/scripts/electrical')
from near_miss.io.rlog import read_rlog_ext
from vw_scan import decode_src
seg,ts,dur,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
rx=read_rlog_ext(R+'/data/comma_car_segments_vw/segments/'+seg+'/rlog.zst',tolerant=True); c=rx.can; t0=c.t.min()+ts
D=lambda **s: decode_src(c,s)
lm=D(can_id=294,src=[128],start_bit=16,length=9); sg=D(can_id=294,src=[128],start_bit=31,length=1); se=D(can_id=294,src=[128],start_bit=30,length=1)
st=D(can_id=159,src=[0],start_bit=32,length=4); tq=D(can_id=159,src=[0],start_bit=40,length=10); tqs=D(can_id=159,src=[0],start_bit=55,length=1)
v=D(can_id=253,src=[0],start_bit=32,length=16,factor=0.01)
plt.rcParams["font.family"]="YuGothic"; f,ax=plt.subplots(4,1,figsize=(9,8),sharex=True); a,b=-5,dur+5
def P(x,d,y=None,**k):
    t,val=d; w=(t-t0>a)&(t-t0<b); x.plot(t[w]-t0,(val if y is None else y)[w],**k)
P(ax[0],lm,lm[1]*np.where(sg[1]>0.5,-1,1),label='HCA_01 の指令 [cNm] (符号つき)'); P(ax[0],tq,tq[1]*np.where(tqs[1]>0.5,-1,1),label='EPS_Lenkmoment 運転者 [cNm] (符号つき)',lw=.8); ax[0].legend(fontsize=7)
P(ax[1],se,label='HCA_01_Sendestatus (指令の有効)',drawstyle='steps-post'); ax[1].legend(fontsize=7)
P(ax[2],st,label='EPS_HCA_Status (2 fault、3 ready、4 rejected、5 active)',drawstyle='steps-post'); ax[2].legend(fontsize=7)
P(ax[3],v,label='車速 [km/h]'); ax[3].legend(fontsize=7)
for x in ax: x.axvline(0,color='k',ls=':'); x.axvline(dur,color='k',ls=':'); x.grid(alpha=.3)
f.suptitle(seg,fontsize=9); f.tight_layout(); f.savefig(out,dpi=90)
