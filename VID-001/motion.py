"""VID-001. Full-screen Kyrgyz motion study. Python 3, Pillow, numpy, ffmpeg, Inter.
Run python motion.py [directory containing Inter_400Regular.ttf and Inter_700Bold.ttf].
Demo copy only. Adjust to the spoken line before conforming to interview.
"""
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
lines=[[label('Тоюңузга',80),label('канча',276,True),label('конок келет?',91)],
       [label('Жооптор',84),label('бир',260,True),label('жерде',163,True)]]
def frame(t):
    scene=int(t>=2.15)
    u=t-scene*2.15
    im=bg.copy()
    d=ImageDraw.Draw(im)
    for x,y,r in stars:
        c=int(54+30*math.sin(t*3+x))
        d.circle((x,(y-t*r*7)%H),r/2,(c,c,c))
    out=ease((u-(1.98 if not scene else 1.68))/.2)
    z=(.96+.04*ease(u/.42)+.024*u)*(1-.23*out)
    cy=921-420*out
    for i,(mask,dy) in enumerate(zip(lines[scene],[-179,0,201])):
        a=u-[0,.10,.26][i]
        p=ease(a/.34)
        if not p:continue
        scale=z*(.74+.26*p+.048*math.sin(min(1,a/.43)*math.pi))
        w,h=[int(n*scale) for n in mask.size]
        m=mask.resize((w,h),Image.Resampling.LANCZOS)
        if i==1:
            g=np.clip((u-.12)*2.3-np.linspace(0,1,w)+.28,0,1)
            arr=np.zeros((h,w,3),dtype='uint8')
            arr[:]=[251,251,249]+g[:,None]*np.array([-6,4,-192])
            ink=Image.fromarray(arr)
        else:ink='white'
        im.paste(ink,(540-w//2,int(cy+dy*z+100*(1-p)-h/2)),m.point(lambda c:c*p*(1-out)))
    if out<.1:
        p=ease((u-.19)/.44)
        if p:
            b=590+60*(1-p)-10*math.sin(u*3)
            col=tuple(int(c*p) for c in (245,255,57))
            if scene:
                d.arc((484,b-56,596,b+56),-90,-90+359*p,fill=col,width=6)
                if p>.8:d.line([(513,b),(534,b+20),(568,b-21)],fill=col,width=9,joint='curve')
            else:
                d.rounded_rectangle((479,b-42,601,b+42),radius=16,outline=col,width=6)
                d.line([(485,b-32),(540,b+6),(595,b-32)],fill=col,width=6,joint='curve')
            for x,y,k in [(167,733,1),(899,1116,-1)]:
                for j in range(2):
                    a=k*u*1.2+j*math.pi/2
                    dx,dy=22*p*math.cos(a),22*p*math.sin(a)
                    d.line((x-dx,y-dy,x+dx,y+dy),fill=col,width=8)
    return im
rate=48000
s=np.arange(4*rate)/rate
mix=np.zeros_like(s)
for start in (.10,2.25):
    v=np.maximum(0,s-start)
    mix+=.23*np.sin(2*np.pi*(62*v+3*(1-np.exp(-43*v))))*np.exp(-16*v)*np.minimum(v*400,1)
    for delay,hz in [(.18,880),(.26,1320)]:
        v=np.maximum(0,s-start-delay)
        mix+=.045*np.sin(2*np.pi*hz*v)*np.exp(-18*v)*np.minimum(v*300,1)
noise=np.convolve(rng.normal(0,1,len(s)),np.ones(24)/24,'same')
for a in [.06,2.11,3.86]:
    mix+=noise*.18*np.exp(-((s-a)/.085)**2)
with tempfile.TemporaryDirectory() as tmp:
    wav=tmp+'/fx.wav'
    with wave.open(wav,'wb') as f:
        f.setparams((1,2,rate,0,'NONE','NONE'))
        f.writeframes((mix*32767).astype('<i2').tobytes())
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r','30','-i','-','-i',wav,'-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart','VID-001-motion-preview.mp4']
    proc=sp.Popen(cmd,stdin=sp.PIPE)
    for i in range(120):
        proc.stdin.write(frame(i/fps).tobytes())
    proc.stdin.close()
    assert proc.wait()==0
