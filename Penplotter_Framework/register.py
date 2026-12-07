import argparse, json
from pathlib import Path
import cv2 as cv
import numpy as np

W,H=297,210
M,S=8,10
POSITIONS=[(M,M),(W-M-S,M),(M,H-M-S),(W-M-S,H-M-S)]
DICT=cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)

def read(path):
    im=cv.imread(str(path))
    if im is None: raise ValueError(f'Bild nicht lesbar: {path}')
    return im

def register(im,dpi):
    scale=dpi/25.4
    params=cv.aruco.DetectorParameters()
    params.cornerRefinementMethod=cv.aruco.CORNER_REFINE_SUBPIX
    corners,ids,_=cv.aruco.ArucoDetector(DICT,params).detectMarkers(cv.cvtColor(im,cv.COLOR_BGR2GRAY))
    found={} if ids is None else {int(i):c.reshape(4,2) for i,c in zip(ids.ravel(),corners)}
    if not all(i in found for i in range(4)): raise ValueError(f'Marker fehlen: {sorted(set(range(4))-found.keys())}')
    src=np.concatenate([found[i] for i in range(4)])
    dst=np.float32([[p for p in [(x,y),(x+S,y),(x+S,y+S),(x,y+S)]] for x,y in POSITIONS]).reshape(-1,2)*scale
    mat,_=cv.findHomography(src,dst,0)
    if mat is None: raise ValueError('Homographie fehlgeschlagen')
    errors=np.linalg.norm(cv.perspectiveTransform(src[None],mat)[0]-dst,axis=1)/scale
    if errors.max()>0.5: raise ValueError(f'Markerfehler zu gross: {errors.max():.2f} mm')
    aligned=cv.warpPerspective(im,mat,(round(W*scale),round(H*scale)),borderValue=(255,255,255))
    clean=aligned.copy()
    for x,y in POSITIONS:
        clean[max(0,int((y-2)*scale)):int(np.ceil((y+S+2)*scale)),max(0,int((x-2)*scale)):int(np.ceil((x+S+2)*scale))]=255
    return aligned,clean,{'scan_to_page_px':mat.tolist(),'marker_rmse_mm':float(np.sqrt(np.mean(errors**2))),'dpi':dpi}

def ink(im):
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    return cv.threshold(gray,0,255,cv.THRESH_BINARY_INV|cv.THRESH_OTSU)[1]

def match(clean,ref,dpi,max_shift_mm):
    if clean.shape!=ref.shape: raise ValueError('Referenz muss dieselbe A4-Pixelgrösse haben')
    a,b=ink(clean),ink(ref)
    pts=cv.findNonZero(b)
    if pts is None or cv.countNonZero(a)==0: raise ValueError('Keine Schrift gefunden')
    x,y,w,h=cv.boundingRect(pts)
    pad=round(max_shift_mm*dpi/25.4)
    # Padded search permits displacement at page edges.
    search=cv.copyMakeBorder(a,pad,pad,pad,pad,cv.BORDER_CONSTANT,value=0)[y:y+h+2*pad,x:x+w+2*pad]
    scores=cv.matchTemplate(search,b[y:y+h,x:x+w],cv.TM_CCORR_NORMED)
    _,score,_,(u,v)=cv.minMaxLoc(scores)
    dx,dy=u-pad,v-pad
    corrected=cv.warpAffine(clean,np.float32([[1,0,-dx],[0,1,-dy]]),(clean.shape[1],clean.shape[0]),borderValue=(255,255,255))
    overlay=np.full_like(clean,255); overlay[b>0]=(0,0,255); c=ink(corrected)>0; overlay[c]=(255,0,0); overlay[c&(b>0)]=(0,0,0)
    return corrected,overlay,{'offset_mm':[dx*25.4/dpi,dy*25.4/dpi],'match_score':float(score),'at_search_boundary':abs(dx)==pad or abs(dy)==pad}

def main():
    p=argparse.ArgumentParser(); p.add_argument('input',type=Path); p.add_argument('--out',type=Path,default=Path('output')); p.add_argument('--dpi',type=int,default=300); p.add_argument('--reference',type=Path); p.add_argument('--max-shift-mm',type=float,default=15); args=p.parse_args()
    if args.dpi<=0 or args.max_shift_mm<=0: p.error('DPI und Suchradius müssen positiv sein')
    files=sorted(f for f in args.input.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}) if args.input.is_dir() else [args.input]
    if not files: p.error('Keine Bilder gefunden')
    args.out.mkdir(parents=True,exist_ok=True); failed=0
    ref=read(args.reference) if args.reference else None
    for f in files:
        try:
            aligned,clean,info=register(read(f),args.dpi)
            dest=args.out/f.name; dest.mkdir(exist_ok=True)
            cv.imwrite(str(dest/'registered.png'),aligned); cv.imwrite(str(dest/'clean.png'),clean)
            if ref is not None:
                corrected,overlay,metrics=match(clean,ref,args.dpi,args.max_shift_mm); info.update(metrics)
                cv.imwrite(str(dest/'corrected_candidate.png'),corrected); cv.imwrite(str(dest/'overlay.png'),overlay)
            (dest/'report.json').write_text(json.dumps(info,indent=2)); print(f'{f.name}: OK')
        except (ValueError,cv.error) as e: failed+=1; print(f'{f.name}: FEHLER: {e}')
    raise SystemExit(1 if failed else 0)
if __name__=='__main__': main()
