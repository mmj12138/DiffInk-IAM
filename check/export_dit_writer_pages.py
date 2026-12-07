"""One portrait review page per writer, sampling the full DTW rank range.

Physical plotter SVGs remain landscape to match the preprinted ArUco template.
No trajectory jump filtering, smoothing, point removal or model inference.
"""
import argparse
import html
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image,ImageChops
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.units import mm

from check.export_vae_a4 import svg_document,write_pdf,write_csv
from check.plotter_page_ids import code_strokes,generate_codes,write_print_template


def strokes(seq):
    if seq.ndim!=2 or seq.shape[1]!=5 or not len(seq) or not np.isfinite(seq).all():raise ValueError('Invalid trajectory')
    if not np.all(np.isin(seq[:,2:],[0,1])) or not np.all(seq[:,2:].sum(1)==1):raise ValueError('Invalid pen states')
    runs=[];active=[];used=np.zeros(len(seq),bool)
    for i in range(len(seq)-1):
        if seq[i,2]==1:
            if not active:active=[i]
            active.append(i+1);used[i:i+2]=True
        elif active:runs.append(seq[active,:2]);active=[]
    if active:runs.append(seq[active,:2])
    runs.extend(seq[i:i+1,:2] for i in np.flatnonzero(~used))
    return runs


def physical(points):
    return np.column_stack((points[:,1],210-points[:,0]))


def write_page_mapping(output,metadata,codes):
    """Machine-readable physical crop boxes and one manifest row per plotted sheet."""
    (output/'csv').mkdir(exist_ok=True)
    mapping=[]
    for page,code in codes.items():
        rows=[r for r in metadata if r['page_id']==page]
        if not rows:raise ValueError('Page has no crop metadata')
        writers={r['writer_id'] for r in rows}
        if len(writers)!=1:raise ValueError('Expected one writer per page')
        write_csv(output/'csv'/f'{page}.csv',rows)
        mapping.append(dict(page_id=page,page_code=code,writer_id=next(iter(writers)),
                            svg_file=f'pages/{page}.svg',crop_csv=f'csv/{page}.csv',
                            preview_file=f'review/all_writers.pdf#page={int(page.split("_")[-1])}',pair_count=len({r['pair_id'] for r in rows}),
                            crop_count=len(rows),page_width_mm=297,page_height_mm=210,
                            coordinate_origin='top-left',x_direction='right',y_direction='down',
                            crop_rotation_degrees=270))
    write_csv(output/'pages.csv',mapping)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='DiT source export with NPYs and report.json')
    p.add_argument('--metrics',type=Path,required=True,help='Independent image evaluation report directory')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-writer',type=int,default=7)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    if not 1<=a.per_writer<=10:p.error('Choose 1 to 10 pairs per writer')
    raw=json.loads((a.input/'report.json').read_text());metric=json.loads((a.metrics/'report.json').read_text())
    scores={r['key']:r for r in metric['samples']};writers=defaultdict(list)
    for r in raw['samples']:
        if r['key'] not in scores or scores[r['key']]['text']!=r['text']:raise ValueError('Mismatching evaluation')
        r={**r,'whole_line_dtw':scores[r['key']]['whole_line_dtw']}
        writers[str(r['writer_id'])].append(r)
    for sub in ['pages','review','print']:(a.output/sub).mkdir(parents=True,exist_ok=True)
    codes=generate_codes([f'page_{i:03d}' for i in range(1,len(writers)+1)])
    write_print_template(a.output/'print/aruco_template.pdf',a.output/'print/aruco_template.svg')
    subprocess.run(['pdftoppm','-singlefile','-scale-to','1800','-png',str(a.output/'print/aruco_template.pdf'),str(a.output/'print/aruco_template')],check=True)
    metadata=[];selections=[];links=[]
    combined=Canvas(str(a.output/'review/all_writers.pdf'),pagesize=(210*mm,297*mm),pageCompression=1)
    for page_number,(writer,items) in enumerate(sorted(writers.items()),1):
        items.sort(key=lambda r:(r['whole_line_dtw']['normalized'],r['key']))
        ranks=np.unique(np.rint(np.linspace(0,len(items)-1,min(a.per_writer,len(items)))).astype(int))
        page=f'page_{page_number:03d}';groups=[]
        canvases=[combined]
        for c in canvases:
            c.setFont('Helvetica-Bold',11);c.drawString(15*mm,282*mm,f'Writer {writer} | {page} | ID {codes[page]}')
            c.setFont('Helvetica',8);c.drawString(15*mm,276*mm,f'{len(ranks)} pairs across {len(items)} lines, ascending DTW; GT above / DiT below')
        slot=(297-28-22)/len(ranks)
        for order,rank in enumerate(ranks,1):
            r=items[int(rank)];gt=np.load(a.input/r['gt_npy']);pred=np.load(a.input/r['recon_npy'])
            if len(gt)!=r['points'] or gt.shape!=pred.shape:raise ValueError('Truncated or mismatching arrays')
            runs=[strokes(gt),strokes(pred)];xy=np.concatenate([s for ss in runs for s in ss]);lo=xy.min(0);hi=xy.max(0);span=np.maximum(hi-lo,1e-6)
            scale=min(8/max(np.ptp(gt[:,1]),1e-6),165.5/span[0],(slot-11)/2/span[1])
            if scale<=0:raise ValueError('Page too dense')
            y=28+(order-1)*slot
            ocr=scores[r['key']]['regions']['whole_line']['generated_ocr']['normalized'];cer=ocr['character_errors']/ocr['reference_characters']
            dtw=r['whole_line_dtw']['normalized']
            for c in canvases:
                c.setFont('Helvetica',7);c.drawString(15*mm,(297-y)*mm,f'{order}. rank {int(rank)+1}/{len(items)} | {r["key"]} | DTW {dtw:.4f} | CER {cer:.1%}')
            for j,kind in enumerate(['GT','DIT_GENERATED']):
                origin=np.array([22,y+3+j*(span[1]*scale+3)])
                placed=[np.column_stack(((s[:,0]-lo[0])*scale,(hi[1]-s[:,1])*scale))+origin for s in runs[j]]
                placed=[np.vstack((s,s+[.02,0])) if len(s)==1 else s for s in placed]
                ident=f'{page}_pair_{order:02d}_{kind.lower()}'
                pos=[physical(s) for s in placed];groups.append((ident,pos))
                bounds=np.concatenate(pos);low=bounds.min(0);high=bounds.max(0)
                assert low[0]>20 and low[1]>20 and high[0]<277 and high[1]<190
                for c in canvases:
                    c.setFont('Helvetica',6);c.drawString(15*mm,(297-origin[1]-2)*mm,'GT' if j==0 else 'DiT')
                    c.setLineWidth(.3*mm);c.setLineCap(1);c.setLineJoin(1)
                    for s in placed:
                        path=c.beginPath();path.moveTo(s[0,0]*mm,(297-s[0,1])*mm)
                        for x,yy in s[1:]:path.lineTo(x*mm,(297-yy)*mm)
                        c.drawPath(path,stroke=1,fill=0)
                metadata.append(dict(page_id=page,page_code=codes[page],sample_id=ident,pair_id=f'{page}_{order}',sample_type=kind,writer_id=writer,text=r['text'],source_line_id=r['key'],x_mm=low[0],y_mm=low[1],width_mm=high[0]-low[0],height_mm=high[1]-low[1],crop_rotation_degrees=270,scale_factor=scale,dtw=dtw,normalized_cer=cer,writer_rank=int(rank)+1,writer_total=len(items),svg_file=f'pages/{page}.svg'))
            selections.append(dict(page_id=page,writer_id=writer,key=r['key'],rank=int(rank)+1,total=len(items),dtw=dtw,cer=cer))
        groups.append(('page_code',code_strokes(codes[page])))
        (a.output/'pages'/f'{page}.svg').write_text(svg_document(297,210,groups,.3))
        write_pdf(a.output/'pages'/f'{page}.pdf',297,210,groups,.3)
        combined.showPage()
        for sub in ['pages']:
            stem=a.output/sub/page
            subprocess.run(['pdftoppm','-singlefile','-scale-to','1600','-png',str(stem.with_suffix('.pdf')),str(stem)],check=True)
        with Image.open(a.output/'print/aruco_template.png') as paper,Image.open(a.output/'pages'/f'{page}.png') as ink:
            paper=paper.convert('RGB').resize(ink.size)
            ImageChops.darker(paper,ink.convert('RGB')).save(a.output/'pages'/f'{page}_combined.png')
        links.append(f'<article><h2>{page}: writer {writer}</h2><a href="pages/{page}.svg">绘图 SVG（横向设备坐标）</a> | <a href="csv/{page}.csv">本页裁剪 CSV</a> | ID {codes[page]} | <a href="review/all_writers.pdf#page={page_number}">竖版对比 PDF</a><img loading="lazy" src="pages/{page}_combined.png"></article>')
        print(page,writer,len(ranks),'pairs',flush=True)
    combined.save();write_csv(a.output/'metadata.csv',metadata)
    write_page_mapping(a.output,metadata,codes)
    layout={'registration_mode':'aruco','page_width_mm':297,'page_height_mm':210,'page_codes':codes,'page_writer_ids':{f'page_{i:03d}':[w] for i,w in enumerate(sorted(writers),1)},'pages':len(writers),'pairs':len(selections),'selection_policy':'Per-writer ascending whole-line DTW, evenly spaced ranks including best and worst; not top-K only or a representative evaluation. CER is diagnostic, not ranking.','coordinate_policy':'Portrait reading coordinates (u,v) map to physical landscape (x,y)=(v,210-u). Crop images rotate 270 degrees back to readable text.','scale_policy':'Per-pair isotropic fit to width and row height; GT and generation share scale/origin. Target GT height at most 8 mm; sizes differ between pairs.','trajectory_policy':'All points retained, no jump filtering or smoothing. Existing long connector defects remain.','input':str(a.input),'metrics':str(a.metrics)}
    (a.output/'layout.json').write_text(json.dumps(layout,indent=2));(a.output/'selection.json').write_text(json.dumps(selections,indent=2))
    header='<!doctype html><meta charset="utf-8"><title>Validation writers: GT vs DiT</title><style>body{font-family:system-ui;margin:24px}img{display:block;max-width:850px;width:100%}article{border-top:1px solid #ccc;margin-top:25px}</style><h1>验证集所有作者：GT / DiT</h1><p><a href="pages.csv">页码与文件总表</a> | <a href="metadata.csv">全部裁剪坐标</a></p><p>每作者一页；每页7组（GT在上、DiT在下），按 DTW 从低到高覆盖整个排名。不是只选最好的7条。每组等比例适配，共享GT/DiT尺度，不修复长连线。</p><p>review/ 为带说明的竖版审阅稿；pages/ 为旋转到设备坐标的绘图路径，坐标已写入 CSV。打印机只打印 print/ 的相同 ArUco 模板。</p><a href="review/all_writers.pdf">全部作者合并 PDF</a>'
    (a.output/'index.html').write_text(header+'\n'.join(links));print('Results:',a.output)


if __name__=='__main__':main()
