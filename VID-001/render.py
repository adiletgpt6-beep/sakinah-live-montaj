"""Sakinah VID-001. Run with source.mp4, FFmpeg, Python 3, numpy, Pillow and scipy. Provide Inter TTF directory as the first argument."""
import subprocess as sp, numpy as np, math, os, sys
from scipy.io import wavfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
# source in/out seconds, crop width, horizontal center, start/end of graphic (relative), cue
cuts=[
(53.94,56.92,860,540,1.05,3,'budget'),
(67.70,70.99,910,540,0,0,''),
(139.15,143.05,796,540,1.65,4,'fine'),
(154.19,157.02,900,540,0,2.84,'guests'),
(167.91,170.93,866,540,0,0,''),
(185.27,187.29,748,538,0,0,''),
(209.22,213.36,904,455,1.20,4.14,'cash'),
(220.62,223.13,806,532,1.02,2.55,'bill'),
(264.32,267.12,904,536,0,0,''),
(285.62,289.01,836,540,0,3.41,'cost'),
(305.45,307.78,764,543,0,0,''),
(332.80,335.49,908,540,1.14,2.75,'write'),
(336.15,338.08,900,540,0,1.94,'link'),
(389.25,396.06,830,540,1.35,5.69,'choice'),
(409.29,411.62,930,540,0,0,'')]
rate=48000
def run(*args):
 sp.run(['ffmpeg','-nostdin','-loglevel','error','-y',*map(str,args)],check=True)
def timeline():
 p=0
 for i,(a,b,w,x,start,end,name) in enumerate(cuts):
  n=round((b-a)*30);l=round(start*30);h=min(n,round(end*30))
  yield i,p,n,a,w,x,l,h,name
  p+=n
def prep():
 if not Path('raw.wav').exists():run('-i','source.mp4','-vn','-af','highpass=f=75','-ar',rate,'-ac',1,'-c:a','pcm_f32le','raw.wav')
 sr,raw=wavfile.read('raw.wav');assert sr==rate
 parts=[];sfx=[]
 for i,p,n,a,w,x,l,h,name in timeline():
  y=raw[round(a*rate):round(a*rate)+n*1600].copy()
  y[:960]*=np.linspace(0,1,960);y[-2400:]*=np.linspace(1,0,2400)
  y*=np.clip(.16/np.sqrt(np.mean(y*y)),.52,1.6)
  parts.append(y)
  if name:sfx.append(((p+l)/30,name))
  print(i,round(p/30,2),a,n,name,flush=True)
 voice=np.concatenate(parts);wavfile.write('voice.wav',rate,voice)
 fx=np.zeros(len(voice));rng=np.random.default_rng(101)
 for cue,name in sfx:
  k=round((cue-.15)*rate);t=np.arange(48000)/rate-.15
  airy=np.convolve(rng.normal(size=len(t)),np.ones(15)/15,'same')*.044*np.exp(-((t+.02)/.081)**2)
  v=np.maximum(t-.09,0)
  tone=.071*np.sin(2*np.pi*(62*v+2.4*(1-np.exp(-45*v))))*np.exp(-13*v)*np.minimum(1,v*260)
  for j in range(2 if name in ['write','link','cost'] else 1):
   v=np.maximum(t-.21-.099*j,0)
   tone+=.016*np.sin(2*np.pi*(790+j*320)*v)*np.exp(-21*v)*np.minimum(1,v*320)
  fx[k:k+len(t)]+=airy+tone
 wavfile.write('fx.wav',rate,fx.astype('f'))
 run('-i','voice.wav','-i','fx.wav','-filter_complex','[0:a]adeclip=w=25:o=55,highpass=f=78,equalizer=f=240:t=q:w=1:g=-1.8,equalizer=f=3600:t=q:w=1:g=1.2,acompressor=threshold=0.17:ratio=2:attack=10:release=100[v];[v][1:a]amix=inputs=2:normalize=0,loudnorm=I=-15:TP=-1.6:LRA=7,aresample=48000','mix.wav')
 # Neutralize cool gray wall shadows while preserving hair, shirt and skin.
 with open('grade.cube','w') as f:
  f.write('LUT_3D_SIZE 33\n')
  for b in np.linspace(0,1,33):
   for g in np.linspace(0,1,33):
    for r in np.linspace(0,1,33):
     y=.2126*r+.7152*g+.0722*b
     mask=math.exp(-((y-.26)/.138)**2-((r-g+.04)/.069)**2-((b-g)/.08)**2)
     rgb=np.array([r,g,b]);rgb=y+(rgb-y)*.96
     rgb=rgb*1.047-.018+.025*math.sin(math.pi*y)+mask*np.array([.085,.052,.047])
     f.write('%.5f %.5f %.5f\n'%tuple(np.clip(rgb,0,1)))
def camera():
 for i,p,n,a,w,x,l,h,name in timeline():
  for branch,(start,stop) in enumerate([(0,l),(h,n)]):
   if stop<=start:continue
   left=max(0,min(1080-w,x-w//2));height=round(w*16/18)*2;top=min(1920-height,round(865-height*.377))
   vf=f'fps=30,crop={w}:{height}:{left}:{top},scale=1080:1920:flags=lanczos:in_color_matrix=bt709,setsar=1,lut3d=grade.cube,format=yuv420p,unsharp=5:5:0.26:5:5:0'
   run('-threads',3,'-ss',a+start/30,'-i','source.mp4','-an','-frames:v',stop-start,'-vf',vf,*enc,f's{i:02d}-{branch*2}.mp4')
enc=['-c:v','libx264','-threads','4','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-video_track_timescale','90000']



import numpy as np, subprocess as sp, sys, math, tempfile, wave
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
fonts=Path(sys.argv[1] if len(sys.argv)>1 else '/usr/share/fonts/truetype/artifacts/inter')
W,H=1080,1920
fps=30
rng=np.random.default_rng(3)
yellow='#f5ff39'
def ease(t):
    return 1-(1-min(1,max(0,t)))**4
def backdrop():
    y,x=np.mgrid[:H,:W].astype('f')
    r=((x-540)/520)**2+((y-890)/620)**2
    lum=3+14*np.exp(-r)+21*np.exp(-((x-490)/300)**2-((y-938)/145)**2)
    lum+=rng.normal(0,1,lum.shape)
    return Image.fromarray(np.clip(lum[:,:,None]*[1,1,.76],0,255).astype('uint8'))
bg=backdrop()
stars=rng.uniform([0,0,1],[W,H,3],(128,3))
def label(s,size,bold=False):
    f=ImageFont.truetype(str(fonts/('Inter_700Bold.ttf' if bold else 'Inter_400Regular.ttf')),size)
    x,y,w,h=f.getbbox(s)
    mask=Image.new('L',(w-x+8,h-y+8))
    ImageDraw.Draw(mask).text((4-x,4-y),s,font=f,fill=255)
    return mask


from functools import lru_cache
yellow="#f5ff39"
fonts=Path('/usr/share/fonts/truetype/artifacts/inter')
W,H=1080,1920
rng=np.random.default_rng(47)

label=lru_cache(None)(label)
# Main line, context, bottom line, icon
cards={
 'budget':('Жыл сайын','2 млрд','доллар','money'),
 'fine':('Сунушталган айып','300 000','сомго чейин','law'),
 'guests':('Мыйзам долбоорунда','250','конокко чейин','people'),
 'cash':('Тойго берген акчаны','кайра','алуу үчүнбү?','cycle'),
 'bill':('Той','эсеп','болуп калды','receipt'),
 'cost':('Көйнөк   ·   сүрөт   ·   тамак','40 000','сом','mountain'),
 'write':('WhatsApp аркылуу','Жазыңыз','','chat'),
 'link':('Шилтеме','профилде','','link'),
 'choice':('Чоң той','500','конок','people'),
 'small':('Тоодо жакындар менен','40 000','сом','mountain')}
def emblem(kind,u):
 s=3
 im=Image.new('RGBA',(260*s,260*s)); d=ImageDraw.Draw(im)
 def xy(x,y):return (int((x+130)*s),int((y+130)*s))
 def box(x,y,a,b):return (*xy(x,y),*xy(a,b))
 c='#f6ff5b';w='#ffffff'
 def line(points,col=c,k=5): d.line([xy(x,y) for x,y in points],fill=col,width=k*s,joint='curve')
 def oval(x,y,r,col=c,k=5):d.ellipse(box(x-r,y-r,x+r,y+r),outline=col,width=k*s)
 def arc(x,y,r,a,b,col=c,k=5):d.arc(box(x-r,y-r,x+r,y+r),a,b,fill=col,width=k*s)
 def rect(x,y,a,b,r,col=c,k=5):d.rounded_rectangle(box(x,y,a,b),r*s,outline=col,width=k*s)
 d.rounded_rectangle(box(-91,-91,91,91),52*s,fill=(34,34,31,255),outline=(86,86,77,255),width=s*2)
 if kind=='money':
  oval(0,0,57);d.text(xy(0,-3),'$',font=ImageFont.truetype(str(fonts/'Inter_700Bold.ttf'),76*s),anchor='mm',fill=w)
 elif kind=='people':
  for x in [-40,40]:oval(x,-13,15,w,4);arc(x,30,24,180,360,w,4)
  oval(0,-24,22);arc(0,41,33,180,360);line([(-33,41),(33,41)])
 elif kind=='mountain':
  oval(30,-32,12,w);line([(-60,36),(-12,-44),(40,36),(-60,36)]);line([(14,-2),(31,-19),(64,36),(36,36)],w,4);line([(-30,-14),(-13,-5),(-2,-15),(12,-6)])
 elif kind=='law':
  line([(0,-50),(0,47),(-32,47),(32,47)],w);line([(-56,-29),(56,-29)])
  for x in [-40,40]:line([(x-21,14),(x,-29),(x+21,14),(x-21,14)],c,4);arc(x,13,22,0,180)
 elif kind=='cycle':
  for a in (0,180):
   arc(0,0,52,a+15,a+155);k=1 if a==0 else -1;line([(-50*k,44*k),(-47*k,21*k),(-25*k,25*k)])
  oval(0,0,19,w)
 elif kind=='receipt':
  line([(-40,51),(-40,-50),(40,-50),(40,51),(20,34),(0,51),(-20,34),(-40,51)])
  for y in [-25,-5,15]:line([(-21,y),(20 if y!=15 else 4,y)],w,4)
 elif kind=='chat':
  arc(0,0,52,132,461);line([(-35,38),(-46,59),(-9,50)])
  for j in (-1,0,1):d.ellipse(box(j*21-5,-5,j*21+5,5),fill=w)
 else:
  for j in [-1,1]:rect(-21,j*23-32,21,j*23+32,21,c,6)
  im=im.rotate(-42,Image.Resampling.BICUBIC)
 return im.resize((260,260),Image.Resampling.LANCZOS)
icons={v[-1]:emblem(v[-1],0) for v in cards.values()}
def paint(name,u,duration):
 if name=='choice' and u>=1.57:name='small';u-=1.57;duration-=1.57
 elif name=='choice':duration=1.57
 im=bg.copy();d=ImageDraw.Draw(im);title,num,unit,kind=cards[name]
 leave=ease((u-duration+.14)/.19)
 for x,y,r in stars:
  c=int(49+26*math.sin(u*3+x));d.circle((x,(y-u*r*9)%1920),r*.68,(c,c,c))
 z=.96+.04*ease(u/.43)+.012*u
 cy=956-66*leave
 a=ease(u/.26);size=int(264*(.64+.36*a)*z)
 icon=icons[kind].resize((size,size),Image.Resampling.LANCZOS)
 im.paste(icon,(540-size//2,int(cy-385*z-size/2+62*(1-a)+6*math.sin(4*u))),icon)
 for x,y,angle in [(153,650,1),(943,1255,-1)]:
  for j in [0,1]:
   rad=u*angle*1.12+j*math.pi/2;dx=math.cos(rad)*22*a;dy=math.sin(rad)*22*a
   d.line((x-dx,y-dy,x+dx,y+dy),fill=yellow,width=9)
 for j,(lineText,dy,fs) in enumerate([(title,-184,71),(num,0,285),(unit,197,92)]):
  if not lineText:continue
  t=u-[.02,.09,.22][j];p=ease(t/.28)
  if p<=0:continue
  m=label(lineText,fs,j!=0)
  scale=min(1,(858 if j==1 else 772)/m.width)*z*(.73+.27*p+.04*math.sin(math.pi*min(1,t/.41)))
  ww,hh=round(m.width*scale),round(m.height*scale)
  mask=m.resize((ww,hh),Image.Resampling.LANCZOS)
  ink='white'
  if j==1:
   grad=np.clip((t-.05)*2.55-np.linspace(0,1,ww)+.36,0,1)
   arr=np.empty((hh,ww,3),'uint8');arr[:]=[248,248,248]+grad[:,None]*[-6,6,-189];ink=Image.fromarray(arr)
  im.paste(ink,((1080-ww)//2,int(cy+dy*z-hh*.5+(1-p)*70)),mask.point(lambda c:c*p))
 if name in ('fine','guests','budget'):
  note='Азаттык  ·  2013' if name=='budget' else 'Мыйзам долбоору  ·  2025'
  m=label(note,37);im.paste('#b5b5af',((1080-m.width)//2,1372),m)
 return im
if __name__=='__main__':
 prep();camera()
 for i,p,n,a,w,x,l,h,name in timeline():
  if not name:continue
  proc=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r','30','-i','-','-vf','scale=out_color_matrix=bt709',*enc,f's{i:02d}-1.mp4'],stdin=sp.PIPE)
  for j in range(h-l):
   im=paint(name,(j+1)/30,(h-l)/30)
   if j==24 or (name=='choice' and j==75):im.resize((200,356)).save(f'card{i}-{j}.jpg')
   proc.stdin.write(im.tobytes())
  proc.stdin.close();assert proc.wait()==0

 import json
 files=[]
 for i,p,n,a,w,x,l,h,name in timeline():
  for k,d in enumerate([l,h-l,n-h]):
   if not d:continue
   f=f's{i:02d}-{k}.mp4'
   count=int(sp.check_output(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=nb_frames','-of','csv=p=0',f]))
   assert count==d,(f,count,d)
   files.append('file '+f)
 Path('shots.txt').write_text('\n'.join(files)+'\n')
 run('-f','concat','-safe',0,'-i','shots.txt','-i','mix.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart','Sakinah-VID-001.mp4')
 run('-i','Sakinah-VID-001.mp4','-c:v','libx264','-crf','21','-preset','fast','-threads',6,'-maxrate','4700k','-bufsize','7000k','-c:a','copy','-movflags','+faststart','Sakinah-VID-001-mobile.mp4')
