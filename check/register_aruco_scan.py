"""Register preprinted landscape ArUco pages and crop exported line boxes.

Install opencv-contrib-python>=4.8,<5, numpy and Pillow in a separate environment.
Geometry follows Marco's Penplotter_Framework; no import from that local folder.
Example: python -m check.register_aruco_scan --scan scan.png --layout export_dir
         --page-id page_001 --output output_dir
--simulate takes pages/page_NNN_combined.png for new exports (printed marks and
code plus handwriting), then adds perspective/noise. This is a geometry check, not physical validation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from check.register_plotter_scan import project, simulate

W,H=297,210
POSITIONS=[(8,8),(279,8),(8,192),(279,192)]


def register(image,dpi):
    import cv2 as cv
    dictionary=cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    params=cv.aruco.DetectorParameters()
    params.cornerRefinementMethod=cv.aruco.CORNER_REFINE_SUBPIX
    rgb=np.asarray(image.convert('RGB'))
    corners,ids,_=cv.aruco.ArucoDetector(dictionary,params).detectMarkers(cv.cvtColor(rgb,cv.COLOR_RGB2GRAY))
    found={}
    for identifier,corner in zip([] if ids is None else ids.ravel(),corners):
        identifier=int(identifier)
        if identifier in found:raise ValueError(f'Duplicate marker ID {identifier}')
        found[identifier]=corner.reshape(4,2)
    if not all(i in found for i in range(4)):raise ValueError('Missing ArUco IDs: '+str(sorted(set(range(4))-found.keys())))
    src=np.concatenate([found[i] for i in range(4)])
    known=np.float32([[(x,y),(x+10,y),(x+10,y+10),(x,y+10)] for x,y in POSITIONS]).reshape(-1,2)
    ppm=dpi/25.4
    matrix,_=cv.findHomography(src,known*ppm,0)
    if matrix is None:raise ValueError('Could not estimate page homography')
    errors=np.linalg.norm(project(src,matrix)/ppm-known,axis=1)
    if errors.max()>.5:raise ValueError(f'Marker fit error {errors.max():.3f} mm exceeds 0.5 mm')
    aligned=cv.warpPerspective(rgb,matrix,(round(W*ppm),round(H*ppm)),borderValue=(255,255,255))
    clean=aligned.copy()
    for x,y in POSITIONS:
        clean[int((y-2)*ppm):int(np.ceil((y+12)*ppm)),int((x-2)*ppm):int(np.ceil((x+12)*ppm))]=255
    return Image.fromarray(aligned),Image.fromarray(clean),matrix,{'marker_rmse_mm':float(np.sqrt(np.mean(errors**2))),'marker_max_error_mm':float(errors.max()),'detected_marker_ids':sorted(found)}


def add_markers(image):
    import cv2 as cv
    result=image.copy().convert('RGB')
    dictionary=cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    sx,sy=result.width/W,result.height/H
    for i,(x,y) in enumerate(POSITIONS):
        size=(round((x+10)*sx)-round(x*sx),round((y+10)*sy)-round(y*sy))
        marker=Image.fromarray(cv.aruco.generateImageMarker(dictionary,i,240)).resize(size,Image.Resampling.NEAREST).convert('RGB')
        result.paste(marker,(round(x*sx),round(y*sy)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scan',type=Path,required=True)
    p.add_argument('--layout',type=Path,required=True)
    p.add_argument('--page-id',help='Optional manual fallback; new exports default to automatic numeric OCR')
    p.add_argument('--tesseract',default='tesseract',help='Tesseract executable name or absolute path')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dpi',type=int,default=300)
    p.add_argument('--simulate',action='store_true')
    p.add_argument('--offset-mm',nargs=2,type=float,default=[0,0],metavar=('DX','DY'),help='Measured actual minus planned handwriting position on registered page; no automatic matching')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    if a.dpi<=0 or not np.isfinite(a.offset_mm).all():p.error('Invalid DPI or offset')
    layout=json.loads((a.layout/'layout.json').read_text())
    if layout.get('registration_mode')!='aruco' or (layout['page_width_mm'],layout['page_height_mm'])!=(W,H):
        raise ValueError('Expected an --aruco landscape export')
    image=Image.open(a.scan).convert('RGB');truth=None
    if a.simulate:
        if abs(image.width/image.height-W/H)>.01:raise ValueError('Simulation requires a full landscape A4 page image')
        # New exports supply pages/page_NNN_combined.png, with printed code and markers.
        # Legacy manual-page simulation still adds just the corner markers.
        original=image if layout.get('page_codes') else add_markers(image)
        image,truth=simulate(original)
    aligned,clean,matrix,info=register(image,a.dpi)
    code_crop=None
    if a.page_id is None:
        from check.plotter_page_ids import recognize
        if not layout.get('page_codes'):raise ValueError('Old export has no random page codes; supply --page-id')
        a.page_id,info['page_identification'],code_crop=recognize(aligned,a.dpi,layout['page_codes'],a.tesseract)
    else:
        info['page_identification']={'method':'manual override','page_id':a.page_id}
    with (a.layout/'metadata.csv').open(newline='') as f:rows=[r for r in csv.DictReader(f) if r['page_id']==a.page_id]
    if not rows:raise ValueError('Page ID not found in export metadata')
    ppm=a.dpi/25.4;overlay=clean.copy();draw=ImageDraw.Draw(overlay);crops=[]
    for r in rows:
        x,y,w,h=[float(r[k]) for k in ('x_mm','y_mm','width_mm','height_mm')]
        x+=a.offset_mm[0];y+=a.offset_mm[1];pad=1.5
        if not np.isfinite([x,y,w,h]).all() or w<=0 or h<0:raise ValueError('Invalid CSV box')
        box=[max(0,int(np.floor((x-pad)*ppm))),max(0,int(np.floor((y-pad)*ppm))),min(clean.width,int(np.ceil((x+w+pad)*ppm))),min(clean.height,int(np.ceil((y+h+pad)*ppm)))]
        if box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Crop is outside page')
        crops.append((r,box));draw.rectangle(box,outline='red',width=2)
    a.output.mkdir(parents=True);(a.output/'crops').mkdir()
    if code_crop is not None:code_crop.save(a.output/'page_code_crop.png')
    aligned.save(a.output/'registered.png');clean.save(a.output/'clean.png');overlay.save(a.output/'crop_overlay.png')
    if a.simulate:
        image.save(a.output/'simulated_scan.png');original.save(a.output/'simulated_printed_page.png')
        points=np.array([[float(r['x_mm'])+dx*float(r['width_mm']),float(r['y_mm'])+dy*float(r['height_mm'])] for r in rows for dx,dy in [(0,0),(1,0),(0,1),(1,1)]])
        scan_points=project(points*[original.width/W,original.height/H],truth)
        info['simulation_max_crop_corner_error_mm']=float(np.linalg.norm(project(scan_points,matrix)/ppm-points,axis=1).max())
    records=[]
    for r,box in crops:
        filename='crops/'+r['sample_id']+'.png'
        crop=clean.crop(box)
        rotation=int(r.get('crop_rotation_degrees') or 0)
        if rotation not in (0,90,180,270):raise ValueError('Invalid crop rotation')
        if rotation:crop=crop.rotate(rotation,expand=True)
        crop.save(a.output/filename)
        records.append({**r,'crop_file':filename,'crop_left_px':box[0],'crop_top_px':box[1],'crop_right_px':box[2],'crop_bottom_px':box[3],'padding_mm':1.5})
    with (a.output/'crops.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    info.update(page_id=a.page_id,simulated=a.simulate,dpi=a.dpi,scan_to_page_px=matrix.tolist(),crop_count=len(crops),offset_mm=a.offset_mm,source_image=str(a.scan),source_layout=str(a.layout),limitations='Page code requires exact checksum-valid OCR match unless manually overridden; marker fit does not establish plotter origin. Crops are lines, not words. Simulation does not validate real printing/scanning or OCR/style accuracy.')
    (a.output/'registration.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2));print('Results:',a.output)


if __name__=='__main__':main()
