#!/usr/bin/env python3
# 使い方: uv run python scripts/electrical/toyota_eps_event_plot.py <seg> <rlog の時刻 t0> <png> [前後の秒数]
# トヨタの EPS の故障の印の前後: openpilot の操舵の指令 (0x2E4、src 128) と EPS のトルク・舵角・舵角速度
# 定義: opendbc _toyota_adas_standard.dbc (sha256 432ca7e0…) の STEERING_LKA、_toyota_2017.dbc (sha256 818872b1…) の STEER_TORQUE_SENSOR・STEER_ANGLE_SENSOR
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R='/Users/hikage/work/near_miss_filtering'; sys.path.insert(0,R+'/src'); sys.path.insert(0,R+'/scripts/acc_handover')
from near_miss.io.rlog import read_rlog_ext
from toyota_scan import decode_src
S={'req':{'can_id':740,'src':[128],'start_bit':0,'length':1},'cmd':{'can_id':740,'src':[128],'start_bit':15,'length':16,'signed':True},
   'teps':{'can_id':608,'src':[0],'start_bit':47,'length':16,'signed':True},'tdrv':{'can_id':608,'src':[0],'start_bit':15,'length':16,'signed':True},
   'ang':{'can_id':37,'src':[0],'start_bit':3,'length':12,'signed':True,'factor':1.5},'rate':{'can_id':37,'src':[0],'start_bit':35,'length':12,'signed':True},
   'lka':{'can_id':610,'src':[0],'start_bit':31,'length':7},'spd':{'can_id':180,'src':[0],'start_bit':47,'length':16,'factor':0.01},
   'lka_tx':{'can_id':740,'src':[128],'start_bit':31,'length':8}}
seg,t0,out=sys.argv[1],float(sys.argv[2]),sys.argv[3]; pre=float(sys.argv[4]) if len(sys.argv)>4 else 6
rx=read_rlog_ext(R+'/raw_data/comma_car_segments/segments/'+seg.replace('/s','')+'/rlog.zst',tolerant=True)
d={k:decode_src(rx.can,s) for k,s in S.items()}
plt.rcParams["font.family"]="YuGothic"
f,ax=plt.subplots(4,1,figsize=(9,8.5),sharex=True)
def P(a,k,**kw):
    t,v=d[k]; w=(t-t0>-pre)&(t-t0<pre); a.plot(t[w]-t0,v[w],**kw)
P(ax[0],'cmd',label='指令 STEER_TORQUE_CMD (openpilot の送信)'); P(ax[0],'teps',label='STEER_TORQUE_EPS'); P(ax[0],'tdrv',label='STEER_TORQUE_DRIVER',lw=.8)
a0=ax[0].twinx(); t,v=d['req']; w=(t-t0>-pre)&(t-t0<pre); a0.step(t[w]-t0,v[w],color='k',lw=.8,where='post',label='STEER_REQUEST'); a0.set_ylim(-0.1,3); a0.legend(fontsize=7,loc='lower right')
ax[0].legend(fontsize=7,loc='upper left'); ax[0].set_ylabel('トルク (DBC の生の値)')
P(ax[1],'ang',label='舵角 [deg]'); a1=ax[1].twinx(); t,v=d['rate']; w=(t-t0>-pre)&(t-t0<pre); a1.plot(t[w]-t0,v[w],color='C1',lw=.7,label='舵角速度 [deg/s]'); ax[1].legend(fontsize=7,loc='upper left'); a1.legend(fontsize=7,loc='upper right')
P(ax[2],'lka',label='EPS_STATUS LKA_STATE',drawstyle='steps-post'); ax[2].legend(fontsize=7); ax[2].set_ylabel('状態')
P(ax[3],'spd',label='車速 [km/h]'); ax[3].legend(fontsize=7)
for x in ax: x.axvline(0,color='k',ls=':'); x.grid(alpha=.3)
ax[3].set_xlabel('故障の印からの時間 [s]'); f.suptitle(seg,fontsize=9); f.tight_layout(); f.savefig(out,dpi=90)
t,v=d['cmd']; w=(t-t0>-1)&(t-t0<0.1); tr,vr=d['rate']; wr=(tr-t0>-1)&(tr-t0<0.1)
print(seg, 'cmd n',d['cmd'][0].size,'|cmd|max -1..0',np.abs(v[w]).max() if w.any() else None,'dcmd/frame max',np.abs(np.diff(v[w])).max() if w.sum()>1 else None,'|rate|max',np.abs(vr[wr]).max() if wr.any() else None)
