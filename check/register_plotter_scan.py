"""Prototype upright page registration/cropping from four corner crosses.

Requires numpy and Pillow. --simulate perturbs an exported page PNG instead
of using a real scan. Detection never receives the simulation transform.
"""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ORDER=('top_left','top_right','bottom_left','bottom_right')


def homography(source,target):
    matrix=[];values=[]
    for (x,y),(u,v) in zip(source,target):
        matrix.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        values.extend([u,v])
    return np.r_[np.linalg.solve(np.asarray(matrix),values),1].reshape(3,3)


def project(points,matrix):
    result=np.column_stack((points,np.ones(len(points))))@matrix.T
    return result[:,:2]/result[:,2:3]


def warp(image,source_to_output,size):
    inverse=np.linalg.inv(source_to_output);inverse/=inverse[2,2]
    return image.transform(size,Image.Transform.PERSPECTIVE,inverse.ravel()[:8],
                           resample=Image.Resampling.BICUBIC,fillcolor=(255,255,255))


def line_filter(mask,length,axis,erode):
    """Binary one-dimensional erosion/dilation using rolling sums."""
    radius=length//2;pads=[(0,0),(0,0)];pads[axis]=(radius,radius)
    padded=np.pad(mask,pads);zero_shape=list(padded.shape);zero_shape[axis]=1
    prefix=np.concatenate((np.zeros(zero_shape,dtype=np.int32),np.cumsum(padded,axis=axis,dtype=np.int32)),axis=axis)
    upper=[slice(None)]*2;lower=[slice(None)]*2;upper[axis]=slice(length,None);lower[axis]=slice(None,-length)
    sums=prefix[tuple(upper)]-prefix[tuple(lower)]
    return sums==length if erode else sums>0


def components(mask):
    height,width=mask.shape;remaining=set(np.flatnonzero(mask).tolist());found=[]
    while remaining:
        start=remaining.pop();queue=deque([start]);points=[]
        while queue:
            value=queue.popleft();y,x=divmod(value,width);points.append((x,y))
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    xx,yy=x+dx,y+dy
                    if 0<=xx<width and 0<=yy<height:
                        neighbor=yy*width+xx
                        if neighbor in remaining:remaining.remove(neighbor);queue.append(neighbor)
        found.append(points)
    return found


def detect_crosses(image):
    # Work at <=1800 px long edge so real high-DPI scans remain inexpensive.
    ratio=min(1,1800/max(image.size));small=image.resize(tuple(max(1,round(v*ratio)) for v in image.size))
    gray=np.asarray(small.convert('L'));ink=gray<160
    length=max(5,int(min(gray.shape)*.007)//2*2+1)
    horizontal=line_filter(line_filter(ink,length,1,True),length,1,False)
    vertical=line_filter(line_filter(ink,length,0,True),length,0,False)
    intersections=horizontal&vertical
    candidates=[np.mean(points,axis=0) for points in components(intersections) if len(points)>=2]
    h,w=gray.shape;corners=[(0,0),(w,0),(0,h),(w,h)];selected=[]
    for identifier,(cx,cy) in zip(ORDER,corners):
        eligible=[point for point in candidates if
                  (point[0]<w*.25 if cx==0 else point[0]>w*.75) and
                  (point[1]<h*.25 if cy==0 else point[1]>h*.75)]
        if not eligible:raise ValueError(f'Cannot detect {identifier} cross. Use an upright scan with all four marks visible.')
        point=min(eligible,key=lambda p:((p[0]-cx)/w)**2+((p[1]-cy)/h)**2)
        selected.append(point/ratio)
    points=np.asarray(selected)
    if len({tuple(p) for p in points})!=4:raise ValueError('Ambiguous calibration marks')
    sides=[np.linalg.norm(points[1]-points[0]),np.linalg.norm(points[3]-points[2]),
           np.linalg.norm(points[2]-points[0]),np.linalg.norm(points[3]-points[1])]
    if min(sides)<=0 or max(sides[:2])/min(sides[:2])>1.5 or max(sides[2:])/min(sides[2:])>1.5:
        raise ValueError('Detected marks form an implausible page; inspect the scan')
    return points,{'candidate_intersections':len(candidates),'detection_resize_ratio':ratio,
                   'method':'dark horizontal/vertical line intersections in four outer corner regions; upright page assumed'}


def simulate(image):
    width,height=image.size
    source=np.array([[0,0],[width-1,0],[0,height-1],[width-1,height-1]],float)
    # Perspective, rotation/skew, translation and extra white scanner border.
    target=np.array([[90,105],[width+65,45],[45,height+80],[width+120,height+125]],float)
    matrix=homography(source,target);warped=warp(image,matrix,(width+180,height+190)).filter(ImageFilter.GaussianBlur(.45))
    rng=np.random.default_rng(42);pixels=np.asarray(warped).astype(float)
    pixels+=rng.normal(0,1.8,pixels.shape[:2])[:,:,None]
    result=Image.fromarray(np.clip(pixels,0,255).astype(np.uint8))
    return result,matrix


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan',type=Path,required=True,help='Real scan, or reference PNG with --simulate')
    parser.add_argument('--layout',type=Path,required=True,help='Export directory containing metadata/calibration CSV and layout.json')
    parser.add_argument('--page-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--simulate',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Choose a new output directory')
    layout=json.loads((args.layout/'layout.json').read_text());width=float(layout['page_width_mm']);height=float(layout['page_height_mm'])
    with (args.layout/'calibration_points.csv').open(newline='') as f:cal={r['point_id']:[float(r['x_mm']),float(r['y_mm'])] for r in csv.DictReader(f) if r['page_id']==args.page_id}
    if set(cal)!=set(ORDER):raise ValueError('Page must have exactly four named calibration marks')
    with (args.layout/'metadata.csv').open(newline='') as f:rows=[r for r in csv.DictReader(f) if r['page_id']==args.page_id]
    if not rows:raise ValueError('No handwriting metadata for this page')
    original=Image.open(args.scan).convert('RGB');scan=original;simulation_matrix=None
    if args.simulate:scan,simulation_matrix=simulate(original)
    detected,diagnostic=detect_crosses(scan)
    known=np.array([cal[name] for name in ORDER],float)
    mm_to_scan=homography(known,detected);scan_to_mm=np.linalg.inv(mm_to_scan)
    ppm=float(np.median([np.linalg.norm(detected[b]-detected[a])/np.linalg.norm(known[b]-known[a]) for a,b in [(0,1),(2,3),(0,2),(1,3)]]))
    mm_to_rect=np.diag([ppm,ppm,1]);scan_to_rect=mm_to_rect@scan_to_mm
    size=(round(width*ppm),round(height*ppm));rectified=warp(scan,scan_to_rect,size)
    args.output.mkdir(parents=True);(args.output/'crops').mkdir()
    if args.simulate:scan.save(args.output/'simulated_scan.png')
    else:scan.save(args.output/'input_scan.png')
    debug=scan.copy();draw=ImageDraw.Draw(debug)
    for name,point in zip(ORDER,detected):
        x,y=point;draw.ellipse((x-12,y-12,x+12,y+12),outline='red',width=2);draw.text((x+15,y),name,fill='red')
    debug.save(args.output/'detected_marks.png');rectified.save(args.output/'rectified.png')
    overlay=rectified.copy();draw=ImageDraw.Draw(overlay);crop_rows=[];padding=1.5
    for r in rows:
        x,y,w,h=[float(r[k]) for k in ('x_mm','y_mm','width_mm','height_mm')]
        box=[max(0,int(np.floor((x-padding)*ppm))),max(0,int(np.floor((y-padding)*ppm))),
             min(size[0],int(np.ceil((x+w+padding)*ppm))),min(size[1],int(np.ceil((y+h+padding)*ppm)))]
        if box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Invalid crop bounds')
        filename='crops/'+r['sample_id']+'.png';rectified.crop(box).save(args.output/filename)
        draw.rectangle(box,outline='red',width=1)
        crop_rows.append({**r,'crop_file':filename,'crop_left_px':box[0],'crop_top_px':box[1],
                          'crop_right_px':box[2],'crop_bottom_px':box[3],'padding_mm':padding,
                          'simulated_scan':args.simulate})
    overlay.save(args.output/'crop_overlay.png')
    with (args.output/'crops.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(crop_rows[0]));writer.writeheader();writer.writerows(crop_rows)
    result={'page_id':args.page_id,'simulated':args.simulate,'source_image':str(args.scan),
            'source_layout':str(args.layout),'detected_scan_pixels':dict(zip(ORDER,detected.tolist())),
            'known_mm':cal,'scan_to_mm':scan_to_mm.tolist(),'mm_to_scan':mm_to_scan.tolist(),
            'rectified_pixels_per_mm':ppm,'rectified_size_px':size,'crop_count':len(crop_rows),
            'detection':diagnostic,'limitations':'Prototype for upright near-planar pages with all four marks visible. No handwriting content recognition or real-scanner validation.'}
    if args.simulate:
        # Independent check: true mark positions come from the known simulation, not the fitted transform.
        original_points=known*np.array([original.width/width,original.height/height])
        true_points=project(original_points,simulation_matrix)
        errors=np.linalg.norm(detected-true_points,axis=1)
        result['simulation_check']={'true_mark_pixels':dict(zip(ORDER,true_points.tolist())),
                                    'mark_detection_error_px':dict(zip(ORDER,errors.tolist())),
                                    'max_mark_detection_error_px':float(errors.max()),
                                    'true_mark_alignment_error_mm':np.linalg.norm(project(true_points,scan_to_mm)-known,axis=1).tolist()}
        # Evaluate mapping inside the page as well, using all crop box corners.
        mm_points=[]
        for r in rows:
            x,y,w,h=[float(r[k]) for k in ('x_mm','y_mm','width_mm','height_mm')]
            mm_points.extend([[x,y],[x+w,y],[x,y+h],[x+w,y+h]])
        mm_points=np.array(mm_points);true_scan=project(mm_points*np.array([original.width/width,original.height/height]),simulation_matrix)
        errors_mm=np.linalg.norm(project(true_scan,scan_to_mm)-mm_points,axis=1)
        result['simulation_check']['max_crop_corner_alignment_error_mm']=float(errors_mm.max())
    (args.output/'registration.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));print('Results:',args.output)


if __name__=='__main__':main()
