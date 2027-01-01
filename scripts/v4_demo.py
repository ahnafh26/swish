"""Silent 60 fps replay with held-out predictions and a ten-frame timing illustration."""
import subprocess
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from v2_data import ROOT,file

W,H = 1280,900
BG = (11,17,29)
white,soft,mint,red = "#F4F7FC","#A8B8CF","#52EBC3","#FF967A"
OUT = ROOT/"out"/"swish_v4.mp4"


@lru_cache(None)
def font(size,bold=True):
    return ImageFont.truetype("C:/Windows/Fonts/"+("segoeuib" if bold else "segoeui")+".ttf",size)


def label(d,pos,s,size,color=white,bold=True):
    d.text(pos,s,font=font(size,bold),fill=color,anchor="lm")


def card(title,lines):
    im = Image.new("RGB",(W,H),BG)
    d = ImageDraw.Draw(im)
    d.rectangle((78,160,161,169),fill=mint)
    label(d,(78,219),"SWISH   /   V4                                     BROADCAST LAB",26,mint)
    label(d,(74,329),title,58)
    for i,s in enumerate(lines):
        label(d,(78,441+65*i),s,31,soft,False)
    return im.tobytes()


def panel(j,player,p,y,phase):
    im = Image.new("RGB",(W,180),BG)
    d = ImageDraw.Draw(im)
    label(d,(36,35),f"SWISH   /   V4      {j:02d}  OF  08",20,mint)
    label(d,(36,87),player,35)
    label(d,(36,143),"Random draw" if j<=6 else "Selected IN example",21,soft,False)
    for x in (440,871):
        d.line((x,28,x,152),fill="#334053",width=2)
    label(d,(477,35),"PREDICTION",19,soft)
    call = p>=.5
    label(d,(476,90),["Waiting","Released",("IN" if call else "OUT"),("IN" if call else "OUT")][phase],40,mint if phase>=2 else white)
    label(d,(477,143),f"{100*p:.1f}% make estimate" if phase>=2 else "One call per shot",21,soft,False)
    label(d,(911,35),"RESULT" if phase==3 else "REPLAY   /   1× SPEED",19,soft)
    if phase==3:
        label(d,(910,90),"Made" if y else "Missed",39)
        label(d,(911,143),"Correct call" if call==y else "Wrong call",22,mint if call==y else red)
    else:
        label(d,(910,90),"10 frames",36)
        label(d,(911,143),"Illustrated delay · 167 ms",21,soft,False)
    return np.asarray(im)


def main():
    OUT.parent.mkdir(exist_ok=True)
    with np.load(ROOT/"data/v4/inputs.npz") as z:
        release,player,paths = z["release"],z["player"],z["clip"]
    with np.load(ROOT/"data/v4/oof.npz") as z:
        assert np.array_equal(paths,z["clip"])
        p,y = z["p"],z["y"]
    rng = np.random.default_rng(42)
    ids = np.r_[rng.choice(len(p),6,replace=False),rng.choice(np.where(p>=.5)[0],2,replace=False)]
    tmp = OUT.with_suffix(".tmp.mp4")
    cmd = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x900","-r","60","-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    def hold(frame,secs):
        for _ in range(60*secs):
            proc.stdin.write(frame)
    try:
        hold(card("One call, locked after release",[
            "Six random threes, then two selected IN calls.",
            "Held-out predictions replayed at normal speed.",
            "167 ms delay illustrates model processing only.",
            "Shot detection and tracking time are excluded."]),5)
        canvas = np.empty((H,W,3),np.uint8)
        for j,i in enumerate(ids,1):
            with np.load(file({"path":paths[i]},"track")) as z:
                arrival = round(float(z["arrival"])*60)
            at = round(release[i]*60)
            cap = cv2.VideoCapture(str(ROOT/"clips/bard"/paths[i]))
            assert abs(cap.get(cv2.CAP_PROP_FPS)-60)<.01
            start = max(0,at-90)
            cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            panels = [panel(j,player[i],p[i],y[i],s) for s in range(4)]
            last = start-1
            for k in range(start,arrival+72):
                ok,img = cap.read()
                if not ok:
                    break
                phase = int(k>=at)+int(k>=at+10)+int(k>=arrival+26)
                canvas[:720] = cv2.cvtColor(cv2.resize(img,(1280,720)),cv2.COLOR_BGR2RGB)
                canvas[720:] = panels[phase]
                cv2.line(canvas,(0,720),(round(W*(k-start)/(arrival+72-start)),720),(82,235,195),4)
                proc.stdin.write(canvas.tobytes())
                last = k
            cap.release()
            assert last>=arrival+26
            print(j,paths[i],at-start,last-start+1,flush=True)
        hold(card("How V4 scored",[
            "2,753 threes across 85 games   /   62.55% correct",
            "Always calling OUT scored 62.66%.",
            "Only 3 of 9 IN calls were correct.",
            "Experimental model   ·   Offline replay"]),5)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encode failed")
    tmp.replace(OUT)


if __name__=="__main__":
    main()
