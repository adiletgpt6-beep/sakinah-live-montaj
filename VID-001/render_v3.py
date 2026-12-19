# R2 master a35c4b3a-60f4-4d2b-8ed5-db647ccde382 | mobile 12f2bdc4-bad5-4cf7-b192-e730451ff485
# VID-001 V3. Python 3.12 with opencv-python-headless 4.11, scipy, numpy and Pillow 11, FFmpeg 7.
# Run from a clean directory containing source.mp4 and upload/1000236454.mp4.
# Pass directory with Inter_700Bold.ttf as argv[1]. The AAC stream is copied unchanged.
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
Path('v3').mkdir(exist_ok=True)
def grade():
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
  for branch,(start,stop) in enumerate([(0,n)]):
   if stop<=start:continue
   left=max(0,min(1080-w,x-w//2));height=round(w*16/18)*2;top=min(1920-height,round(865-height*.482))
   vf=f'fps=30,crop={w}:{height}:{left}:{top},scale=1080:1920:flags=lanczos:in_color_matrix=bt709,setsar=1,lut3d=grade.cube,format=yuv420p,unsharp=5:5:0.26:5:5:0'
   run('-threads',3,'-ss',a+start/30,'-i','source.mp4','-an','-frames:v',stop-start,'-vf',vf,*enc,f'v3/c{i:02d}.mp4')
enc=['-c:v','libx264','-threads','4','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-video_track_timescale','90000']
grade();camera()
import cv2 as c, numpy as np,json
c.setNumThreads(3)
cascade=c.CascadeClassifier(c.data.haarcascades+'haarcascade_frontalface_default.xml')
coords={}
for ix in range(15):
 f=f'v3/c{ix:02d}.mp4'
 if '-1.' in f:continue
 cap=c.VideoCapture(f);pts=[];i=0
 while cap.grab():
  if i%6==0:
   a=cap.retrieve()[1];im=c.cvtColor(c.resize(a,(360,640)),c.COLOR_BGR2GRAY)
   rec=cascade.detectMultiScale(im[65:525],1.09,5,minSize=(100,100),maxSize=(237,237))
   if len(rec):
    x,y,w,h=map(int,max(rec,key=lambda b:b[2]));pts.append([i,(x+w/2)*3,(y+65+h/2)*3,w*3])
  i+=1
 coords[f]=pts
 print(f,len(pts),np.median(pts,axis=0),flush=True)
json.dump(coords,open('v3faces.json','w'))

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

from functools import lru_cache
fonts=Path(sys.argv[1] if len(sys.argv)>1 else '/usr/share/fonts/truetype/artifacts/inter')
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
Path('subs.txt').write_text('0.03 Кыргыздар жыл сайын\n0.80 тойлорго эки миллиард\n1.93 доллар колдонот.\n3.04 Бирок аягында\n3.80 мындан да кызыктуу\n4.36 нерсе айтам.\n4.96 Аягына чейин көрүңүз.\n6.34 Депутаттар тойго\n7.55 штраф салалы дешкен.\n8.75 300 миң сомго чейин.\n10.19 Тойго 250дөн\n11.20 көп киши\n11.92 чакырбагыла деген.\n13.05 Демек, 500 кишилик\n14.34 тойго штраф\n15.13 төлөп калмакпыз.\n16.12 Анда эл эмне үчүн\n16.98 чоң той берет?\n18.12 Чынын айтам,\n18.96 көп адамдар\n19.70 тойго берген акчасын\n20.69 кайра алыш үчүн\n21.36 той берет.\n22.26 Той майрам эмес,\n23.39 эсеп болуп калды.\n24.78 Бир жаштар\n25.43 тойду Ак-Ташта,\n26.39 тоодо өткөрүшкөн.\n27.64 Көйнөк, сүрөт, тамак,\n29.56 баары кырк миң\n30.28 сом болгон.\n30.98 Чоң тойдо\n31.75 бир столдун баасы.\n33.29 Жакында тоюңуз болсо,\n34.45 төмөнкү WhatsApp’ка жазыңыз\n36.00 же профилдеги\n36.74 шилтемеге өтүңүз.\n37.94 Эми сизден сурайын,\n39.05 500 кишилик тойбу\n40.76 же тоодо\n41.48 жакындарыңыз менен\n42.65 кырк миң сомдук\n43.48 тойду тандайсызбы?\n44.76 Оюңузду комментарийге\n45.79 жаза кетиңиз.\n',encoding='utf8')
import re,math
gold='#F4FF43'
def font(n):return ImageFont.truetype(str(fonts/'Inter_700Bold.ttf'),n)
def fit(s,n,w):
 while font(n).getlength(s)>w:n-=1
 return font(n)
def txt(d,x,y,s,n,w,color='white'):
 f=fit(s,n,w);a,b,e,g=f.getbbox(s);d.text((x-(a+e)/2,y-(b+g)/2),s,font=f,fill=color)
def base(w,h):
 im=Image.new('RGBA',(w,h));d=ImageDraw.Draw(im)
 d.rounded_rectangle((0,0,w-1,h-1),44,fill=(10,12,15,201),outline=(246,246,234,105),width=2)
 return im,d
def panel(k):
 if k=='choice':
  out=Image.new('RGBA',(908,296))
  for j,(s,num,unit,icon) in enumerate([('Чоң той','500','конок','people'),('Тоодо','40 000','сом','mountain')]):
   im,d=base(423,296);im.alpha_composite(icons[icon].resize((87,87)),(58,11))
   txt(d,254,56,s,42,215);txt(d,212,148,num,109,360,gold);txt(d,212,244,unit,52,350)
   out.alpha_composite(im,(485*j,0))
  d=ImageDraw.Draw(out);d.ellipse((412,106,496,190),fill='#181919',outline='#81837a',width=2)
  txt(d,454,148,'же',37,70,gold);return out
 title,num,unit,icon=cards[k]
 im,d=base(852,292)
 im.alpha_composite(icons[icon].resize((178,178)),(15,57))
 d.line((203,58,203,234),fill=(245,245,245,80),width=2)
 if k in ("fine","guests"):txt(d,103,243,"2025",34,142)
 mid=518
 txt(d,mid,51 if unit else 76,title,44,578)
 txt(d,mid,146 if unit else 178,num,115 if unit else 100,580,gold)
 if unit:txt(d,mid,244,unit,52,580)
 return im
def subtitle(s):
 words=s.split();lines=[words]
 if font(72).getlength(s)>882:
  split=min(range(1,len(words)),key=lambda j:abs(font(72).getlength(' '.join(words[:j]))-font(72).getlength(' '.join(words[j:]))))
  lines=[words[:split],words[split:]]
 im=Image.new('RGBA',(960,206));d=ImageDraw.Draw(im)
 f=fit(max([' '.join(l) for l in lines],key=font(72).getlength),72,873)
 for j,line in enumerate(lines):
  x=480-f.getlength(' '.join(line))/2;y=158+(j-len(lines)+1)*87
  for t in line:
   col=gold if re.match(r'(?i)(той|тою|штраф|эки$|миллиард|кырк|миң|эсеп|whatsapp|\d)',t) else 'white'
   d.text((x,y),t,font=f,anchor='ls',stroke_width=6,stroke_fill='#080808',fill=col)
   x+=f.getlength(t+' ')
 return im
def layer(im):
 a=np.array(im);alpha=a[:,:,3].astype('f')/255
 rgb=a[:,:,:3].astype('f');y=rgb@np.array([.2126,.7152,.0722],'f')
 planes=[16+.858824*y,128+.47343*(rgb[:,:,2]-y),128+.55775*(rgb[:,:,0]-y)]
 return [(p*al,1-al) for p,al in [(planes[0],alpha)]+[(c.resize(p,None,fx=.5,fy=.5,interpolation=c.INTER_AREA),c.resize(alpha,None,fx=.5,fy=.5,interpolation=c.INTER_AREA)) for p in planes[1:]]]
def put(buf,lay,x,y):
 for i,(ch,(a,b)) in enumerate(zip([buf[:1920],*buf[1920:].reshape(2,960,540)],lay)):
  xx=x//(1 if i==0 else 2);yy=y//(1 if i==0 else 2)
  roi=ch[yy:yy+a.shape[0],xx:xx+a.shape[1]]
  roi[:]=c.convertScaleAbs(c.add(c.multiply(roi,b,dtype=c.CV_32F),a))
subs=[(round(float(t)*30),layer(subtitle(s))) for t,s in [l.strip().split(' ',1) for l in open('subs.txt')]]
panels=[(.70,2.93,'budget'),(7.63,10.13,'fine'),(10.17,12.99,'guests'),(19.05,22.14,'cash'),(22.69,24.67,'bill'),(28.25,30.89,'cost'),(34.04,35.91,'write'),(35.94,37.84,'link'),(38.94,44.62,'choice')]
layers={k:layer(panel(k)) for a,b,k in panels}
coords=json.load(open('v3faces.json'))
def draw(buf,pos,t,j,n):
 light(buf,pos)
 z=1+(.08 if n>=80 else .035)*(.5-.5*math.cos(math.pi*j/(n-1)))
 for i,ch in enumerate([buf[:1920],*buf[1920:].reshape(2,960,540)]):
  m=c.getRotationMatrix2D((540/(1 if not i else 2),940/(1 if not i else 2)),0,z)
  ch[:]=c.warpAffine(ch,m,(ch.shape[1],ch.shape[0]),flags=c.INTER_CUBIC,borderMode=c.BORDER_REPLICATE)
 for start,end,k in panels:
  if start<=t/30<end:
   u=t/30-start
   y=184+round(40*(1-min(1,u/.25))**3-6*math.sin(math.pi*min(1,u/.30)))
   put(buf,layers[k],86 if k=='choice' else 114,2*(y//2))
   break
 ix=max(0,sum(int(a<=t) for a,b in subs)-1)
 put(buf,subs[ix][1],46,1390)
 return buf
if __name__=='__main__':
 preview=False
 if not preview:enc=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','yuv420p','-s','1080x1920','-r','30','-i','-','-i','upload/1000236454.mp4','-map','0:v','-map','1:a','-c:v','libx264','-preset','veryfast','-threads','5','-crf','16','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:a','copy','-movflags','+faststart','Sakinah-V3.mp4'],stdin=sp.PIPE)
 for i,p,n,a,w,x,l,h,k in timeline():
  f=f'v3/c{i:02d}.mp4';pts=np.array(coords[f]);ps=gaussian_filter1d(pts[:,1:],1.05,axis=0)
  dec=sp.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',f,'-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=sp.PIPE)
  for j in range(n):
   data=dec.stdout.read(1080*2880)
   if preview and j!=int(.68*n):continue
   buf=draw(np.frombuffer(data,'uint8').reshape(2880,1080).copy(),[np.interp(j,pts[:,0],v) for v in ps.T],p+j,j,n)
   if preview:c.imwrite(f'v3/test{i:02}.jpg',c.resize(c.cvtColor(buf,c.COLOR_YUV2BGR_I420),(252,448),interpolation=c.INTER_AREA))
   else:enc.stdin.write(buf)
  assert dec.wait()==0
  print(i,flush=True)
 if not preview:enc.stdin.close();assert enc.wait()==0
