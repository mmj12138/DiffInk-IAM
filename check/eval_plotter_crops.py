"""Run the existing frozen TrOCR evaluator on registered scan line crops.

Install requirements-evaluation.txt in the evaluation environment first.
Use --input scan_output [scan_output ...] --output new_directory.
GT and reconstruction crops are scored separately, with no image rerendering.
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from check.text_metrics import TEXT_PROTOCOL, aggregate_text, text_score


def evaluate(inputs,ocr):
    results=[]
    for directory in inputs:
        registration=json.loads((directory/'registration.json').read_text())
        with (directory/'crops.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        # Process one crop at a time to avoid holding many scan-resolution pages.
        for row in rows:
            with Image.open(directory/row['crop_file']) as im:
                prediction=ocr.recognize([im.convert('RGB')])[0]
            results.append({**row,'input':str(directory),'simulated':registration['simulated'],
                            'ocr':text_score(row['text'],prediction)})
    return {'summary':{kind:aggregate_text([r['ocr'] for r in results if r['sample_type']==kind])
                       for kind in sorted({r['sample_type'] for r in results})},
            'text_protocol':TEXT_PROTOCOL,'samples':results,
            'scope':'OCR on actual registered crop pixels. Simulated crops are geometry diagnostics, not physical evaluation. Writer retrieval is not evaluated here.'}


def main():
    import torch
    import yaml
    from check.pretrained_metrics import TrOCR
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/pretrained_iam_eval.yaml'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    config=yaml.safe_load(a.config.read_text())
    report=evaluate(a.input,TrOCR(config,torch.device(a.device)))
    report['evaluation']={'config':config,'device':a.device,'recognizer':'Frozen image TrOCR; same model revision and text normalization as digital evaluation'}
    a.output.mkdir(parents=True);(a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report['summary'],indent=2));print('Results:',a.output)


if __name__=='__main__':main()
