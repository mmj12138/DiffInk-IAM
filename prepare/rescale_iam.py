"""Rescale existing prepared IAM H5 XY only, preserving splits and every point."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def rescale(source, destination, multiplier):
    source=source.resolve();destination=destination.resolve()
    if destination.exists():raise FileExistsError('Choose a new output directory: '+str(destination))
    if not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Multiplier must be finite and positive')
    h5_files=sorted(source.glob('*.h5'))
    if not h5_files:raise ValueError('No prepared H5 files')
    metadata=['text.json','writers.json','splits.json','report.json']
    if any(not (source/name).is_file() for name in metadata):raise ValueError('Missing prepared metadata')
    destination.parent.mkdir(parents=True,exist_ok=True)
    stats={};source_scales=set();hashes={}
    with tempfile.TemporaryDirectory(prefix='iam-rescale-',dir=str(destination.parent)) as temporary:
        output=Path(temporary)/'data';output.mkdir()
        for name in metadata:shutil.copy2(source/name,output/name)
        for file in h5_files:
            hashes[file.name]=sha256(file);shutil.copy2(file,output/file.name)
            with h5py.File(file,'r') as original,h5py.File(output/file.name,'r+') as converted:
                old_scale=float(original.attrs.get('coordinate_multiplier',1))
                if not np.isfinite(old_scale) or old_scale<=0:raise ValueError('Invalid source scale')
                source_scales.add(old_scale);ratio=multiplier/old_scale
                converted.attrs['coordinate_multiplier']=multiplier
                converted.attrs['rescaled_from_coordinate_multiplier']=old_scale
                maximum=0.;points=0
                for key in original:
                    seq=original[key]['point_seq'][:]
                    if seq.ndim!=2 or seq.shape[1]!=5 or not np.isfinite(seq).all():raise ValueError('Invalid source trajectory: '+key)
                    expected=seq.copy();expected[:,:2]*=ratio
                    converted[key]['point_seq'][:]=expected
                    actual=converted[key]['point_seq'][:]
                    if not np.array_equal(actual,expected):raise ValueError('Coordinate verification failed')
                    if not np.array_equal(actual[:,2:],seq[:,2:]):raise ValueError('Pen states changed')
                    for field in original[key]:
                        if field!='point_seq' and not np.array_equal(original[key][field][()],converted[key][field][()]):
                            raise ValueError('Annotation changed: '+field)
                    maximum=max(maximum,float(np.abs(actual[:,:2]).max()));points+=len(seq)
                stats[file.stem]={'lines':len(original),'points':points,'max_abs_xy':maximum}
        if len(source_scales)!=1:raise ValueError('Source splits have different scales')
        report=json.loads((output/'report.json').read_text())
        report['coordinate_multiplier']=multiplier
        report['rescaling']={'source_directory':str(source),'source_coordinate_multiplier':source_scales.pop(),
                             'source_h5_sha256':hashes,'written_splits':stats,
                             'checks':'All H5 records reread; only XY rescaled. Point order/count, pen states, character boundaries, text, writers and split metadata unchanged.'}
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        output.rename(destination)
    print(json.dumps({'output':str(destination),'coordinate_multiplier':multiplier,'splits':stats},indent=2))
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--coordinate-multiplier',type=float,required=True,help='Absolute target multiplier, not another relative scale')
    args=parser.parse_args();rescale(args.input,args.output,args.coordinate_multiplier)


if __name__=='__main__':main()
