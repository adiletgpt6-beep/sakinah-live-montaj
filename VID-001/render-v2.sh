#!/usr/bin/env bash
# Run after render.py with its intermediate files intact. Supply music video as $1.
# Needs OpenCV 4.11 headless, numpy, scipy, FFmpeg, Python 3.
# R2 version 06d5f29c-3d95-41be-912e-0d2c3da759de for VID-001.
set -eu
ffmpeg -loglevel error -y -i "$1" -vn -map_metadata -1 -c:a copy music.m4a
python - <<'PY'
import cv2 as c, numpy as np,json
c.setNumThreads(3)
cascade=c.CascadeClassifier(c.data.haarcascades+'haarcascade_frontalface_default.xml')
coords={}
for f in open('shots.txt'):
 f=f.split()[1]
 if '-1.' in f:continue
 cap=c.VideoCapture(f);pts=[];i=0
 while cap.grab():
  if i%6==0:
   a=cap.retrieve()[1];im=c.cvtColor(c.resize(a,(360,640)),c.COLOR_BGR2GRAY)
   rec=cascade.detectMultiScale(im[65:455],1.09,5,minSize=(100,100),maxSize=(237,237))
   if len(rec):
    x,y,w,h=map(int,max(rec,key=lambda b:b[2]));pts.append([i,(x+w/2)*3,(y+65+h/2)*3,w*3])
  i+=1
 coords[f]=pts
 print(f,len(pts),np.median(pts,axis=0),flush=True)
json.dump(coords,open('faces.json','w'))
import cv2 as c,numpy as np,subprocess as sp,json,sys
from scipy.ndimage import gaussian_filter1d
c.setNumThreads(2)
W,H=1080,1920
Y,X=np.mgrid[0:H:4,0:W:4].astype('f')
def light(buf,pos):
 x,y,w=pos
 lum=buf[:H,:];u,v=buf[H:].reshape(2,H//2,W//2)
 small=lambda a:c.resize(a,(270,480),interpolation=c.INTER_AREA).astype('f')
 blur=lambda a,s:c.GaussianBlur(a,(0,0),s)
 l=blur(small(lum),2.3);b=blur(small(u),1.6);r=blur(small(v),1.6)
 clip=lambda x:np.clip(x,0,1)
 dx=(X-x)/w;dy=(Y-y)/w
 face=np.exp(-1.5*((dx/.55)**2+((dy+.03)/.69)**2)**2)
 skin=clip((r-128)/12)*clip((134-b)/11)
 soft=face*(.14+.86*skin)
 eye=np.exp(-((dy+.13)/.105)**2)*np.exp(-((abs(dx)-.19)/.18)**2)
 glow=clip((l-30)/56)*clip((227-l)/78)
 fill=skin*4*np.exp(-(dx/.46)**2-((dy-.49)/.31)**2)*glow+(14-17*dx+eye*6)*glow*soft
 wall=clip((Y*-1+1470)/410)*(1-clip(skin*1.6))*(1-face)
 edge=clip(((X-525)/635)**2+((Y-850)/1080)**2)
 delta=fill-(.15*wall+.08*edge)*np.maximum(l-29,0)
 def add(ch,amount):
  a=c.resize(amount,(ch.shape[1],ch.shape[0]),interpolation=c.INTER_LINEAR)
  c.add(ch,a,dst=ch,dtype=c.CV_8U)
 add(lum,delta)
 add(u,soft*0.95+wall*1.25)
 add(v,-soft*0.85-wall*1.2)
 return buf
coords=json.load(open('faces.json'))
def render(f,preview=False):
 pts=np.array(coords[f]);ps=gaussian_filter1d(pts[:,1:],1.05,axis=0)
 dec=sp.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',f,'-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=sp.PIPE)
 if not preview:
  enc=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','yuv420p','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-threads','5','-preset','veryfast','-crf','15','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-video_track_timescale','90000','lit-'+f],stdin=sp.PIPE)
 i=0
 while data:=dec.stdout.read(W*H*3//2):
  buf=np.frombuffer(data,np.uint8).reshape(H*3//2,W).copy()
  if preview and i!=16:i+=1;continue
  if preview:old=buf.copy()
  light(buf,[np.interp(i,pts[:,0],p) for p in ps.T])
  if preview:
   pic=np.hstack([c.resize(c.cvtColor(o,c.COLOR_YUV2BGR_I420),(360,640)) for o in (old,buf)])
   c.imwrite('test-'+f+'.jpg',pic)
  else:enc.stdin.write(buf)
  i+=1
 assert dec.wait()==0
 if not preview:enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':
 if 'preview' in sys.argv:
  for f in ['s00-0.mp4','s05-2.mp4','s13-2.mp4']:render(f,True)
 else:
  for f in coords:render(f)
  open('lit.txt','w').writelines(line.replace('file s','file lit-s') if '-1.' not in line else line for line in open('shots.txt'))
PY
set -eu
ffmpeg -loglevel error -y -i mix.wav -i music.m4a -filter_complex "[0:a]pan=stereo|c0=c0|c1=c0,asplit=2[dialogue][key];[1:a]atrim=duration=47,aresample=48000,highpass=f=43,equalizer=f=1600:width_type=o:width=2.2:g=-3,volume=0.36,afade=t=in:d=0.32,afade=t=out:st=45.7:d=1.3[bed];[bed][key]sidechaincompress=threshold=0.063:ratio=2.2:attack=28:release=340:level_sc=1.0[duck];[dialogue][duck]amix=inputs=2:duration=first:normalize=0,volume=0.92,alimiter=limit=0.845:level=false:latency=true,atrim=duration=47" -c:a pcm_s24le v2.wav
ffmpeg -loglevel error -y -f concat -safe 0 -i lit.txt -i v2.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 224k -movflags +faststart Sakinah-VID-001-V2.mp4
ffmpeg -loglevel error -y -i Sakinah-VID-001-V2.mp4 -c:v libx264 -crf 21 -preset veryfast -threads 6 -maxrate 4600k -bufsize 7000k -c:a copy -movflags +faststart Sakinah-VID-001-V2-mobile.mp4
