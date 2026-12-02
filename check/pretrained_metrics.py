"""Frozen image OCR and writer retrieval on complete exported DiT trajectories.

Sources: microsoft/trocr-base-handwritten and koninik/DiffusionPen (MIT).
DiffusionPen: mobilenetv2_100, RGB [-1,1], 64x256 word images, max pooling
as in its train.py inference. Aspect-preserving word fitting and GT-boundary
word cuts are explicit adaptations, not the paper's original benchmark.
"""
import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import yaml


def load_exports(directory, reference=None):
    """Adapt existing deterministic VAE exports, without re-running reconstruction."""
    directory = Path(directory)
    if (directory/'source_samples.json').exists():
        manifest = json.loads((directory/'source_samples.json').read_text())
        if (directory/'report.json').exists():
            report = json.loads((directory/'report.json').read_text())
            geometry = {r['key']: r.get('regions', {}).get('whole_line', {}).get('dtw')
                        for r in report.get('samples', [])}
            for row in manifest['samples']:
                if geometry.get(row['key']):
                    row['whole_line_dtw'] = geometry[row['key']]
        return manifest
    report = json.loads((directory/'report.json').read_text())
    metadata = report.get('evaluation', {})
    if not metadata.get('decode', '').startswith('posterior mean mu'):
        raise ValueError('Expected deterministic mu/argmax VAE exports')
    reference_rows = {r['key']: r for r in reference['samples']} if reference else {}
    rows = []
    for item in report['samples']:
        source = reference_rows.get(item['key'])
        if reference and source is None:
            raise ValueError('VAE sample missing from reference: ' + item['key'])
        for field in ('writer_id', 'text', 'points'):
            if source is not None and source[field] != item[field]:
                raise ValueError('VAE/reference metadata mismatch: ' + item['key'])
        ends = source['char_points_idx'] if source else item.get('char_points_idx')
        if ends is None:
            raise ValueError('Old VAE report needs --reference-input for character boundaries')
        index = item['index']
        rows.append({'index': index, 'key': item['key'], 'writer_id': item['writer_id'],
                     'text': item['text'], 'points': item['points'], 'char_points_idx': ends,
                     'gt_npy': f'{index:03d}_gt.npy', 'recon_npy': f'{index:03d}_mu_argmax.npy',
                     'recon_svg': f'{index:03d}_mu_argmax.svg',
                     'whole_line_dtw': item['metrics']['mu_argmax']['dtw']})
    if reference:
        order = {r['key']: i for i,r in enumerate(reference['samples'])}
        rows.sort(key=lambda r: order[r['key']])
    return {'generation': 'VAE deterministic mu/argmax reconstruction',
            'prefix_ratio': reference.get('prefix_ratio', .3) if reference else .3,
            'geometry_units': metadata.get('geometry_units'), 'vae_checkpoint': metadata['checkpoint'],
            'samples': rows}


def audit_exports(directory, manifest):
    """Structural validity only; this is not a handwriting quality score."""
    results = []
    for source in manifest['samples']:
        errors = []
        try:
            gt = np.load(directory/source['gt_npy'], allow_pickle=False)
            curve = np.load(directory/source['recon_npy'], allow_pickle=False)
            validate(source, gt, curve)
            for name, seq in [('gt', gt), ('prediction', curve)]:
                states = seq[:,2:]
                if not np.all((states == 0) | (states == 1)) or not np.all(states.sum(1) == 1):
                    raise ValueError(name + ': pen states are not one-hot')
        except (OSError, ValueError, KeyError) as error:
            errors.append(str(error))
        svg_error = None
        svg = directory/source.get('recon_svg', '')
        try:
            root = ET.parse(svg).getroot()
            if root.tag.split('}')[-1] != 'svg':
                raise ValueError('Root element is not SVG')
            if not any(e.tag.split('}')[-1] in ('path','polyline','line','circle') for e in root.iter()):
                raise ValueError('SVG has no drawing primitives')
        except (OSError, ValueError, ET.ParseError) as error:
            svg_error = str(error)
        results.append({'key': source['key'], 'trajectory_valid': not errors,
                        'trajectory_errors': errors, 'svg_syntax_valid': svg_error is None,
                        'svg_error': svg_error})
    n = len(results)
    return {'samples': n, 'trajectory_valid_fraction': sum(r['trajectory_valid'] for r in results)/n if n else None,
            'svg_syntax_valid_fraction': sum(r['svg_syntax_valid'] for r in results)/n if n else None,
            'scope': 'Finite nonempty matching NPY arrays, valid character endpoints and one-hot pen states; SVG parses and contains primitives. Not semantic quality, continuity, or plotter safety.',
            'samples_detail': results}


from check.text_metrics import text_score, aggregate_text, TEXT_PROTOCOL


def validate(row, gt, generated):
    if gt.shape != generated.shape or gt.shape != (row['points'], 5):
        raise ValueError('Incomplete or mismatched trajectory: ' + row['key'])
    if not np.isfinite(gt).all() or not np.isfinite(generated).all():
        raise ValueError('Non-finite trajectory: ' + row['key'])
    ends = np.asarray(row['char_points_idx'])
    if (len(ends) != len(row['text']) or not len(ends) or ends[0] < 0
            or ends[-1] != len(gt) or np.any(np.diff(ends) < 0)):
        raise ValueError('Invalid character boundaries: ' + row['key'])


def suffix_start(row, ratio):
    # Skip retained latent blocks, then start at a complete whitespace word.
    if not 0 < ratio < 1:
        raise ValueError('Expected a prefix ratio strictly between 0 and 1')
    ends = row['char_points_idx']
    count = max(1, round(len(row['text']) * ratio))
    effective = min(((int(ends[count-1])+7)//8)*8, row['points'])
    starts = [0] + ends[:-1]
    for word in re.finditer(r'\S+', row['text']):
        if starts[word.start()] >= effective:
            return word.start(), int(starts[word.start()])
    return len(row['text']), row['points']


def render(sequence, scale=None, height=96, margin=8):
    """Black strokes, y-up -> image y-down; all points retained, no jump filter."""
    if not len(sequence):
        raise ValueError('Cannot render an empty trajectory')
    xy = np.asarray(sequence[:, :2], dtype=float)
    lo, hi = xy.min(0), xy.max(0)
    span = np.maximum(hi-lo, 1e-6)
    scale = (height-2*margin)/span[1] if scale is None else scale
    # Isotropic fit only, never clip a long or deformed trajectory.
    scale = min(scale, 4080/span[0], 1008/span[1])
    size = tuple(np.maximum(2*margin+1, np.ceil(span*scale+2*margin)).astype(int))
    zoom = 3
    image = Image.new('RGB', (size[0]*zoom, size[1]*zoom), 'white')
    draw = ImageDraw.Draw(image)
    points = np.column_stack((margin+(xy[:,0]-lo[0])*scale, margin+(hi[1]-xy[:,1])*scale))*zoom
    width = 2*zoom
    for i, point in enumerate(points):
        x,y = point
        if i+1 < len(points) and np.argmax(sequence[i,2:]) == 0:
            draw.line([tuple(point), tuple(points[i+1])], fill='black', width=width)
        else:
            draw.ellipse((x-width/2,y-width/2,x+width/2,y+width/2),fill='black')
    return image.resize(size, Image.Resampling.LANCZOS)


def render_pair(gt, generated):
    scale = 80/max(float(np.ptp(gt[:,1])), 1e-6)
    for curve in (gt, generated):
        span = np.maximum(np.ptp(curve[:,:2], axis=0), 1e-6)
        scale = min(scale, 4080/span[0], 1008/span[1])
    return render(gt, scale), render(generated, scale)


def style_word_images(sequence, row, start_character, minimum):
    starts = [0] + row['char_points_idx'][:-1]
    images = []
    for word in re.finditer(r'\S+', row['text']):
        if word.start() < start_character or sum(c.isalnum() for c in word.group()) < minimum:
            continue
        a,b = int(starts[word.start()]), int(row['char_points_idx'][word.end()-1])
        if b <= a:
            continue
        image = render(sequence[a:b], height=64, margin=4)
        fit = min(224/image.width, 48/image.height)
        size = (max(1, round(image.width*fit)), max(1, round(image.height*fit)))
        image = image.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (256,64), 'white')
        canvas.paste(image, ((256-size[0])//2,(64-size[1])//2))
        images.append(canvas)
    return images


class TrOCR:
    def __init__(self, config, device):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.config, self.device = config, device
        self.processor = TrOCRProcessor.from_pretrained(
            config['ocr_model'], revision=config['ocr_revision'], clean_up_tokenization_spaces=False)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            config['ocr_model'], revision=config['ocr_revision']).to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def recognize(self, images):
        results = []
        for start in range(0,len(images),self.config['batch_size']):
            pixels = self.processor(images=images[start:start+self.config['batch_size']], return_tensors='pt').pixel_values.to(self.device)
            ids = self.model.generate(pixels, num_beams=self.config['num_beams'],
                                      max_new_tokens=self.config['max_new_tokens'], use_cache=True)
            eos = self.model.generation_config.eos_token_id
            eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
            for output in ids:
                # TrOCR starts with EOS as decoder-start: only inspect tokens after it.
                if not eos_ids.intersection(output[1:].tolist()):
                    raise ValueError('TrOCR output hit token limit; increase max_new_tokens before scoring')
            results.extend(self.processor.batch_decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        return results


class DiffusionPenStyle:
    def __init__(self, config, device):
        from huggingface_hub import hf_hub_download
        import timm
        self.device, self.config = device, config
        self.model = timm.create_model('mobilenetv2_100', pretrained=False,
                                      num_classes=0, global_pool='max')
        path = hf_hub_download(config['style_repo'], config['style_file'], revision=config['style_revision'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        unexpected = set(state) - {'classifier.weight','classifier.bias'} - {'model.'+k for k in self.model.state_dict()}
        if unexpected:
            raise ValueError('Unexpected style checkpoint keys: ' + str(unexpected))
        backbone = {k[len('model.'):]:v for k,v in state.items() if k.startswith('model.')}
        self.model.load_state_dict(backbone, strict=True)  # no random unmatched backbone
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def embed(self, images):
        if not images:
            return None
        features = []
        for start in range(0,len(images),self.config['batch_size']):
            data = np.stack([np.asarray(im,dtype=np.float32).transpose(2,0,1)/127.5-1
                             for im in images[start:start+self.config['batch_size']]])
            x = torch.from_numpy(data).to(self.device)
            features.append(F.normalize(self.model(x),dim=1).cpu())
        value = F.normalize(torch.cat(features).mean(0),dim=0)
        if not torch.isfinite(value).all() or value.norm() < 1e-8:
            raise ValueError('Invalid style embedding')
        return value


def retrieval(query, candidates, target):
    if query is None:
        return {'status':'no_complete_style_words'}
    if target not in candidates or len(candidates)<2:
        return {'status':'insufficient_reference_gallery','candidate_writers':len(candidates)}
    labels = sorted(candidates)
    similarities = torch.stack([torch.dot(query,candidates[w]) for w in labels])
    order = similarities.argsort(descending=True).tolist()
    rank = next(i+1 for i,j in enumerate(order) if labels[j]==target)
    return {'status':'ok','candidate_writers':len(labels),'rank':rank,
            'top1_correct':rank==1,'top5_correct':rank<=min(5,len(labels)),
            'target_cosine':float(similarities[labels.index(target)]),
            'top5_writers':[labels[j] for j in order[:5]]}


def summarize(rows):
    result = {'samples':len(rows),
              'no_complete_generated_word_samples':sum(r['regions']['generated_region'] is None for r in rows)}
    for region in ('whole_line','generated_region'):
        values = [a['regions'][region] for a in rows if a['regions'][region] is not None]
        summary = {'samples':len(values)}
        for name in ('gt_ocr','generated_ocr'):
            summary[name] = aggregate_text([v[name] for v in values])
        for name in ('gt_style','generated_style'):
            valid = [v[name] for v in values if v[name]['status']=='ok']
            summary[name] = {'evaluated_samples':len(valid),'skipped_samples':len(values)-len(valid),
                'top1_accuracy':sum(v['top1_correct'] for v in valid)/len(valid) if valid else None,
                'top5_accuracy':sum(v['top5_correct'] for v in valid)/len(valid) if valid else None,
                'target_cosine_mean':sum(v['target_cosine'] for v in valid)/len(valid) if valid else None}
        result[region] = summary
    return result


def evaluate(directory, manifest, config, output, ocr=None, style=None, limit=None,
             reference_directory=None, reference_manifest=None):
    sources = manifest['samples']
    if len({r['key'] for r in sources}) != len(sources):
        raise ValueError('Duplicate manifest keys')
    reference_directory = reference_directory or directory
    reference_manifest = reference_manifest or manifest
    reference_rows = {r['key']: r for r in reference_manifest['samples']}
    grouped = defaultdict(list)
    for source in reference_manifest['samples']:
        grouped[source['writer_id']].append(source)
    for items in grouped.values():
        items.sort(key=lambda a:a['key'])
    cached = {}
    def read(source):
        gt = np.load(directory/source['gt_npy'], allow_pickle=False)
        generated = np.load(directory/source['recon_npy'], allow_pickle=False)
        validate(source,gt,generated)
        return gt, generated
    def gt_feature(source):
        if source['key'] not in cached:
            gt = np.load(reference_directory/source['gt_npy'], allow_pickle=False)
            cached[source['key']] = style.embed(style_word_images(gt,source,0,config['min_style_word_characters']))
        return cached[source['key']]
    output.mkdir(parents=True,exist_ok=True)
    images_dir = output/'images'; images_dir.mkdir(exist_ok=True)
    rows = []
    for source in sources[:limit] if limit is not None else sources:
        gt,generated = read(source)
        if reference_manifest is not manifest:
            ref = reference_rows.get(source['key'])
            if ref is None or any(ref[k] != source[k] for k in ('writer_id','text','points','char_points_idx')):
                raise ValueError('Query/reference mismatch: ' + source['key'])
            ref_gt = np.load(reference_directory/ref['gt_npy'], allow_pickle=False)
            if gt.shape != ref_gt.shape or not np.allclose(gt, ref_gt, rtol=0, atol=1e-5):
                raise ValueError('GT coordinates differ from reference: ' + source['key'])
        char_start, point_start = suffix_start(source,manifest.get('prefix_ratio',.3))
        candidates, reference_keys = {}, {}
        if style is not None:
            for writer,items in grouped.items():
                selected,keys = [],[]
                for item in items:
                    if item['key']==source['key'] or item['text']==source['text']:
                        continue
                    feature = gt_feature(item)
                    if feature is not None:
                        selected.append(feature);keys.append(item['key'])
                    if len(selected)>=config['reference_lines_per_writer']:
                        break
                if selected:
                    candidates[writer] = F.normalize(torch.stack(selected).mean(0),dim=0)
                    reference_keys[writer] = keys
        regions = {}
        for region,start,text_start in [('whole_line',0,0),('generated_region',point_start,char_start)]:
            if start >= len(gt):
                regions[region] = None
                continue
            pictures = render_pair(gt[start:],generated[start:])
            value = {'point_start':start,'character_start':text_start,'reference':source['text'][text_start:]}
            for kind,picture in zip(('gt','generated'),pictures):
                name = '{}_{}_{}.png'.format(source['index'],region,kind)
                picture.save(images_dir/name);value[kind+'_image']='images/'+name
            if ocr is not None:
                recognized = ocr.recognize(pictures)
                for kind,text in zip(('gt','generated'),recognized):
                    value[kind+'_ocr']=text_score(value['reference'],text)
            if style is not None:
                for kind,curve in [('gt',gt),('generated',generated)]:
                    images = style_word_images(curve,source,text_start,config['min_style_word_characters'])
                    value[kind+'_style']=retrieval(style.embed(images),candidates,source['writer_id'])
                    value[kind+'_style']['words']=len(images)
            regions[region]=value
        row={'key':source['key'],'writer_id':source['writer_id'],'text':source['text'],
             'regions':regions,'reference_keys':reference_keys}
        if 'whole_line_dtw' in source:
            row['whole_line_dtw'] = source['whole_line_dtw']
        rows.append(row)
        print('Evaluation {}/{} {}'.format(len(rows), min(limit,len(sources)) if limit else len(sources),source['key']),flush=True)
    return rows


def save_report(output, rows, metadata, render_only=False, validity=None):
    metadata = {**metadata,
                'content': 'Primary normalized CER; normalized WER and original strict CER/WER are secondary. Spaces between words are preserved.',
                'text_scoring': TEXT_PROTOCOL}
    for row in rows:
        for region in row['regions'].values():
            if region is not None:
                for kind in ('gt_ocr', 'generated_ocr'):
                    if kind in region:
                        old = region[kind]
                        region[kind] = {**old, **text_score(old['reference'], old['prediction'])}
    summary = {'samples':len(rows),'status':'render_only'} if render_only else summarize(rows)
    if validity is not None:
        summary['validity'] = {k:v for k,v in validity.items() if k != 'samples_detail'}
    geometry = [r['whole_line_dtw']['normalized'] for r in rows if 'whole_line_dtw' in r]
    if geometry:
        summary['existing_whole_line_dtw_mean'] = float(np.mean(geometry))
    report = {'summary':summary,'evaluation':metadata,'samples':rows}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    page=['<!doctype html><meta charset="utf-8"><title>Frozen image evaluation</title>',
          '<style>body{font-family:system-ui;margin:24px}img{display:block;max-width:100%;max-height:180px}pre{white-space:pre-wrap}article{border-top:1px solid #aaa;padding:15px 0}</style>',
          '<h1>Frozen image evaluation</h1>',
          '<h2>主要内容指标：归一化 CER</h2><p>忽略大小写、标点，合并多余空格；保留词间边界。严格 CER/WER 保留在完整报告中。</p>',
          '<table border="1" cellpadding="8"><tr><th>区域</th><th>GT 归一化 CER</th><th>输出归一化 CER</th></tr>'+''.join(
              '<tr><td>'+name+'</td>'+''.join('<td>'+('{:.2%}'.format(summary[name][kind]['normalized_cer']) if summary[name][kind]['normalized_cer'] is not None else 'N/A')+'</td>' for kind in ('gt_ocr','generated_ocr'))+'</tr>'
              for name in ('whole_line','generated_region') if name in summary)+'</table>',
          '<details><summary>完整统计（含严格指标、风格和有效性）</summary><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre></details>',
          '<p>Prediction: '+html.escape(metadata.get('generation', 'exported trajectory'))+
          '. The generated_* fields refer to this prediction type.</p>',
          '<details><summary>Evaluation protocol</summary><pre>'+html.escape(json.dumps(metadata,indent=2))+'</pre></details>']
    for row in rows:
        page.append('<article><h2>'+html.escape(row['key']+' — '+row['text'])+'</h2>')
        for name,region in row['regions'].items():
            if region is None:continue
            page.append('<h3>'+name+'</h3>')
            for kind in ('gt','generated'):
                page.append('<p>'+kind+'</p><img src="'+region[kind+'_image']+'">')
            page.append('<pre>'+html.escape(json.dumps(region,ensure_ascii=False,indent=2))+'</pre>')
        page.append('</article>')
    (output/'index.html').write_text('\n'.join(page))
    print(json.dumps(summary,indent=2),flush=True)
    print('Results: '+str(output),flush=True)


def rescore_report(directory):
    """Reuse saved predictions; no model loading, images, GPU or network needed."""
    report = json.loads((directory/'report.json').read_text())
    if not report.get('samples') or 'regions' not in report['samples'][0]:
        raise ValueError('Expected a completed pretrained-image evaluation report')
    validity = report.get('summary', {}).get('validity')
    save_report(directory, report['samples'], report['evaluation'], validity=validity)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Existing DiT or deterministic VAE export directory')
    parser.add_argument('--reference-input',type=Path,help='DiT exports defining identical GT, boundaries, query order and real reference gallery')
    parser.add_argument('--config',type=Path,default=Path('configs/pretrained_iam_eval.yaml'))
    parser.add_argument('--limit',type=int,help='Smoke test: evaluate only the first N queries; retain the full reference gallery')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--render-only',action='store_true',help='CPU preview without downloading models')
    parser.add_argument('--rescore-only',action='store_true',help='Update saved OCR predictions with normalized CER; CPU only, no model inference')
    args=parser.parse_args(argv)
    if args.limit is not None and args.limit<1:parser.error('--limit must be positive')
    if args.rescore_only:
        if args.render_only or args.limit is not None or args.reference_input:
            parser.error('--rescore-only updates the entire saved report; omit render/limit/reference arguments')
        rescore_report(args.input)
        return
    config=yaml.safe_load(args.config.read_text())
    if any(config[k]<1 for k in ['batch_size','reference_lines_per_writer','min_style_word_characters','max_new_tokens','num_beams']):
        raise ValueError('Configuration counts must be positive')
    reference_manifest = load_exports(args.reference_input) if args.reference_input else None
    manifest = load_exports(args.input, reference_manifest)
    if reference_manifest and manifest.get('prefix_ratio',.3) != reference_manifest.get('prefix_ratio',.3):
        raise ValueError('Different prefix ratios')
    base=Path(config['output_base']);base.mkdir(parents=True,exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix='run_',dir=str(base)))
    (output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    print('Output: '+str(output),flush=True)
    validity = audit_exports(args.input, manifest)
    (output/'validity.json').write_text(json.dumps(validity,ensure_ascii=False,indent=2))
    if validity['trajectory_valid_fraction'] != 1:
        raise ValueError('Invalid/incomplete trajectories; see ' + str(output/'validity.json'))
    started = time.perf_counter()
    ocr=style=None
    if not args.render_only:
        device=torch.device(args.device)
        if device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('Submit a CUDA job, or explicitly use --device cpu')
        print('Loading frozen TrOCR (first run may download weights)...',flush=True)
        ocr=TrOCR(config,device)
        print('Loading frozen DiffusionPen style encoder...',flush=True)
        style=DiffusionPenStyle(config,device)
        print('Models loaded. Building real reference features and evaluating images...',flush=True)
    rows=evaluate(args.input,manifest,config,output,ocr,style,args.limit,
                  args.reference_input,reference_manifest)
    manifest_path = args.input/('source_samples.json' if (args.input/'source_samples.json').exists() else 'report.json')
    metadata={'input':str(args.input.resolve()),'config':config,'generation':manifest.get('generation'),
        'source_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'reference_input':str(args.reference_input.resolve()) if args.reference_input else str(args.input.resolve()),
        'evaluation_wall_seconds_including_model_loading':time.perf_counter()-started,
        'timing_scope':'Evaluation only; not generation latency or throughput',
        'recognizers':'Frozen pretrained image models; no VAE encoder or internal heads',
        'content':'Case/punctuation preserved; CER includes spaces; WER whitespace tokens',
        'suffix':'Begins at next whole word after retained prefix latent blocks; scores exclude prefix',
        'rendering':'Black/white antialiased full strokes; joint GT/generated isotropic scale based on GT height; no distance filter or last-character crop',
        'style':'Experimental adaptation: GT-provided word boundaries (also for generated trajectories); aspect fit to 224x48 then centered 256x64; RGB [-1,1]; MobileNetV2 max pool; normalized mean word features then line features',
        'gallery':'Up to 5 real lines per writer (configured); excludes current key and identical full transcription; deterministic key order. Candidate count and reference keys recorded per query',
        'scope':'Candidate writers are those in this exported dataset, not all IAM writers. GT retrieval baseline uses identical gallery',
        'limitations':'Not a reproduction of DiffusionPen benchmark. Pretraining IAM offline vs IAM-OnDB writer/text overlap not audited. GT-boundary word cutting is unavailable for scans; scans require separate word segmentation. No claim of overlap-free benchmark.',
        'style_weights_sha256':getattr(style,'sha256',None),
        'sources':['https://huggingface.co/microsoft/trocr-base-handwritten','https://github.com/koninik/DiffusionPen']}
    save_report(output,rows,metadata,args.render_only,validity)


if __name__=='__main__':main()
