"""Evaluate exported DiT trajectories; VAE-head scores are internal diagnostics only."""
import html
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from check.iam_prefix import trajectory_svg
from utils.mask import downsample_mask
from val_vae_iam import dtw_distance, text_errors, ctc_eligibility, recognize_latent


def region_boundaries(ends,text,points,ratio=.3):
    ends=np.asarray(ends,dtype=np.int64)
    if len(ends)!=len(text) or not len(ends) or ends[-1]!=points or np.any(np.diff(ends)<0) or ends[0]<0:
        raise ValueError('Invalid character endpoints for DiT evaluation')
    prefix_characters=max(1,round(len(text)*ratio))
    exact=int(ends[min(prefix_characters,len(ends))-1])
    effective=min(((exact+7)//8)*8,points)
    # A latent block can cover part of the next character. OCR excludes that
    # partial character, instead of assigning its points an incorrect label.
    starts=np.r_[0,ends[:-1]]
    text_start=int(np.searchsorted(starts,effective,side='left'))
    ocr_start=int(starts[text_start]) if text_start<len(starts) else points
    return {'prefix_characters':prefix_characters,'prefix_end_exclusive':exact,
            'effective_prefix_end_exclusive':effective,'suffix_ocr_character_start':text_start,
            'suffix_ocr_point_start':ocr_start,'suffix_ocr_reference':text[text_start:]}


def aggregate_text(results):
    keys=('character_errors','reference_characters','word_errors','reference_words')
    counts={key:sum(r[key] for r in results) for key in keys}
    return {'cer':counts['character_errors']/counts['reference_characters'] if counts['reference_characters'] else None,
            'wer':counts['word_errors']/counts['reference_words'] if counts['reference_words'] else None,**counts}


def summarize_region(rows,name):
    regions=[row['regions'][name] for row in rows if row['regions'][name] is not None]
    decoded=[r['internal_ocr'] for r in regions if r['internal_ocr'] is not None]
    eligible=[r for r in decoded if r['ctc_eligible']]
    baseline=[r['gt_internal_ocr'] for r in regions if r['gt_internal_ocr'] is not None and r['gt_internal_ocr']['ctc_eligible']]
    classified=[r['known_writer_classification'] for r in regions if r['known_writer_classification'] is not None]
    cosine=[r['paired_internal_style_cosine'] for r in regions if r['paired_internal_style_cosine'] is not None]
    primary=aggregate_text(eligible)
    return {'samples':len(regions),'dtw_mean_normalized':float(np.mean([r['dtw']['normalized'] for r in regions])) if regions else None,
            'internal_ocr_decoded_samples':len(decoded),'internal_ocr_evaluated_samples':len(eligible),
            'ctc_ineligible_ocr_samples':len(decoded)-len(eligible),
            'ctc_eligible_fraction':len(eligible)/len(decoded) if decoded else None,
            'internal_ocr_cer':primary['cer'],'internal_ocr_wer':primary['wer'],
            'internal_ocr_counts':{key:value for key,value in primary.items() if key not in ('cer','wer')},
            'all_samples_internal_ocr':aggregate_text(decoded),'gt_internal_ocr_baseline':aggregate_text(baseline),
            'known_writer_classification_accuracy':sum(r['correct'] for r in classified)/len(classified) if classified else None,
            'known_writer_evaluated_samples':len(classified),
            'paired_internal_style_cosine_mean':float(np.mean(cosine)) if cosine else None,
            'paired_internal_style_samples':len(cosine)}


def evaluate_outputs(model,directory,manifest,characters,writer_ids,device,ocr_available=True,style_available=True,ocr_resolution='latent'):
    directory=Path(directory);multiplier=float(manifest.get('coordinate_multiplier',1.0))
    if not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Invalid input coordinate multiplier')
    writer_labels={writer:i for i,writer in enumerate(writer_ids)};rows=[]
    page=['<!doctype html><meta charset="utf-8"><title>DiT evaluation</title>',
          '<style>body{font-family:system-ui;margin:24px}img{display:block;width:100%;max-width:1140px}article{border-bottom:1px solid #bbb;padding:12px 0}pre{white-space:pre-wrap}</style>',
          '<h1>DiT generation evaluation</h1><p>Primary geometry metrics exclude retained prefix latent blocks. Internal OCR re-encodes generated coordinates, not GT latents. It is NOT an independent OCR/HTR benchmark. Paired style similarity uses the VAE style head and same-content GT; it is NOT open-set writer retrieval. Full SVG previews retain the final character.</p>']
    model.eval()
    with torch.inference_mode():
        for source in manifest['samples']:
            gt=np.load(directory/source['gt_npy'],allow_pickle=False)
            prediction=np.load(directory/source['recon_npy'],allow_pickle=False)
            if gt.shape!=prediction.shape or gt.shape!=(source['points'],5) or not np.isfinite(prediction).all():
                raise ValueError(f'{source["key"]}: missing, non-finite or mismatched complete trajectories')
            boundaries=region_boundaries(source['char_points_idx'],source['text'],len(gt),manifest.get('prefix_ratio',.3))
            cache={}
            def encode(kind,start):
                key=(kind,start)
                if key not in cache:
                    seq=(gt if kind=='gt' else prediction)[start:];n=len(seq);padded=((n+7)//8)*8
                    data=np.tile(np.array([0,0,0,0,1],np.float32),(padded,1));data[:n]=seq;data[:n,:2]*=multiplier
                    x=torch.from_numpy(data).T.unsqueeze(0).to(device)
                    mask=(torch.arange(padded,device=device)<n).unsqueeze(0)
                    mu=model.encode(x)[1]
                    cache[key]=(mu,mask,n)
                return cache[key]
            def ocr(kind,start,reference):
                if not ocr_available or start>=len(gt) or not reference:return None
                mu,mask,n=encode(kind,start)
                value=recognize_latent(model,mu,mask,characters,n,resolution=ocr_resolution)
                return {'prediction':value,'reference':reference,**text_errors(reference,value),
                        **ctc_eligibility(reference,n,ocr_resolution)}
            def region(start,ocr_start,reference):
                if start>=len(gt):return None
                result={'point_start':start,'points':len(gt)-start,'ocr_point_start':ocr_start,
                        'ocr_reference':reference,'dtw':dtw_distance(gt[start:],prediction[start:]),
                        'internal_ocr':ocr('generated',ocr_start,reference),
                        'gt_internal_ocr':ocr('gt',ocr_start,reference),
                        'paired_internal_style_cosine':None,'known_writer_classification':None}
                if style_available:
                    generated_mu,generated_mask,_=encode('generated',start);gt_mu,gt_mask,_=encode('gt',start)
                    generated_mask=downsample_mask(generated_mask,8);gt_mask=downsample_mask(gt_mask,8)
                    a=model.style_classifier.extract_style_feature(generated_mu,generated_mask)
                    b=model.style_classifier.extract_style_feature(gt_mu,gt_mask)
                    result['paired_internal_style_cosine']=float(F.cosine_similarity(a,b,dim=1).item())
                    if source['writer_id'] in writer_labels:
                        index=int(model.style_classifier(generated_mu,generated_mask).argmax(1).item())
                        result['known_writer_classification']={'prediction':writer_ids[index],
                                                              'correct':index==writer_labels[source['writer_id']]}
                return result
            regions={'generated':region(boundaries['effective_prefix_end_exclusive'],boundaries['suffix_ocr_point_start'],boundaries['suffix_ocr_reference']),
                     'whole_line':region(0,0,source['text'])}
            row={**source,**boundaries,'regions':regions};rows.append(row)
            lo=np.minimum(gt[:,:2].min(0),prediction[:,:2].min(0));hi=np.maximum(gt[:,:2].max(0),prediction[:,:2].max(0))
            page.append(f'<article><h2>{source["index"]}: {html.escape(source["key"])} — {html.escape(source["text"])}</h2>')
            for name,curve in [('gt',gt),('generated',prediction)]:
                filename=f'{source["index"]:03d}_{name}_full.svg'
                (directory/filename).write_text(trajectory_svg(curve,boundaries['prefix_end_exclusive'],boundaries['effective_prefix_end_exclusive'],bounds=(lo,hi)))
                page.append(f'<h3>{name}</h3><img src="{filename}">')
            page.append('<pre>'+html.escape(json.dumps(regions,ensure_ascii=False,indent=2))+'</pre></article>')
            dtw=regions['generated']['dtw']['normalized'] if regions['generated'] else None
            print(f'Evaluation {len(rows)}/{len(manifest["samples"])} {source["key"]} generated DTW={dtw}',flush=True)
    summary={'samples':len(rows),'generated_region':summarize_region(rows,'generated'),
             'whole_line':summarize_region(rows,'whole_line'),'no_generated_region_samples':sum(r['regions']['generated'] is None for r in rows)}
    evaluation={'generation':'DiT prefix continuation','geometry_units':'Original normalized XY; no per-curve alignment or rescaling',
                'dtw':'Exact Euclidean XY minimum-total-cost path divided by path length; same implementation as VAE evaluation',
                'primary_region':'DTW starts after retained latent blocks; suffix OCR starts at the next complete character boundary',
                'ocr':'Internal VAE OCR on RE-ENCODED GENERATED COORDINATES; not an independent final recognizer. Native CTC eligibility filters primary rates; full decoded rates are also reported.',
                'text_scoring':'Case/punctuation preserved; CER includes spaces. WER uses whitespace tokens; a suffix can start mid-word, and Chinese WER is not a segmented-word benchmark.',
                'style':'Internal VAE features; paired same-content cosine diagnostic and known-training-writer classification only; not independent retrieval',
                'prefix_ratio':manifest.get('prefix_ratio',.3),'coordinate_multiplier':multiplier,
                'ocr_available':ocr_available,'style_available':style_available,'ocr_resolution':ocr_resolution,
                'vae_checkpoint':manifest['vae_checkpoint'],'dit_checkpoint':manifest['dit_checkpoint'],
                'independent_content_evaluation':'not_implemented','independent_writer_retrieval':'not_implemented'}
    (directory/'report.json').write_text(json.dumps({'summary':summary,'evaluation':evaluation,'samples':rows},ensure_ascii=False,indent=2))
    page.insert(3,'<h2>Summary</h2><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>')
    (directory/'index.html').write_text('\n'.join(page))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary
