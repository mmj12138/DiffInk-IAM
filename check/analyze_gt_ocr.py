"""Separate GT OCR formatting differences from normalized recognition errors.

This is diagnostic categorization, not manual ground truth or a replacement for
case/punctuation-preserving CER/WER. Uses only Python's standard library.
"""
import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path


try:
    from .text_metrics import distance, normalize_text
except ImportError:  # python check/analyze_gt_ocr.py
    from text_metrics import distance, normalize_text


def classify(reference, prediction):
    raw = distance(reference, prediction)
    a, b = normalize_text(reference), normalize_text(prediction)
    errors = distance(a, b)
    rate = errors/len(a) if a else None
    if not raw:
        category = 'exact'
    elif not errors:
        category = 'formatting_only'
    elif errors <= 2 and rate is not None and rate <= .1:
        category = 'few_normalized_errors'
    else:
        category = 'more_normalized_errors'
    return {'category': category, 'raw_character_errors': raw,
            'raw_cer': raw/len(reference) if reference else None,
            'normalized_reference': a, 'normalized_prediction': b,
            'normalized_errors': errors, 'normalized_characters': len(a),
            'normalized_cer': rate}


LABELS = {'exact': '完全一致', 'formatting_only': '仅格式差异',
          'few_normalized_errors': '少量内容错误',
          'more_normalized_errors': '较多内容错误'}


def analyze(path, output):
    report = json.loads(path.read_text())
    rows = []
    for source in report['samples']:
        region = source['regions']['whole_line']
        score = region['gt_ocr']
        result = classify(score['reference'], score['prediction'])
        if result['raw_character_errors'] != score['character_errors']:
            raise ValueError('Stored CER does not match prediction: ' + source['key'])
        rows.append({'key': source['key'], 'writer_id': source['writer_id'],
                     'reference': score['reference'], 'prediction': score['prediction'],
                     'image': region['gt_image'], **result})
    counts = Counter(r['category'] for r in rows)
    total_chars = sum(len(r['reference']) for r in rows)
    normalized_chars = sum(r['normalized_characters'] for r in rows)
    summary = {'samples': len(rows), 'categories': {k: counts[k] for k in LABELS},
               'raw_inexact_lines': sum(r['raw_character_errors'] > 0 for r in rows),
               'raw_character_errors': sum(r['raw_character_errors'] for r in rows),
               'raw_cer': sum(r['raw_character_errors'] for r in rows)/total_chars if total_chars else None,
               'normalized_errors': sum(r['normalized_errors'] for r in rows),
               'normalized_cer': sum(r['normalized_errors'] for r in rows)/normalized_chars if normalized_chars else None}
    protocol = {'scope': 'GT whole-line OCR only; diagnostic bins are not confirmed human judgments',
                'formatting_only': 'Raw strings differ, but normalized strings match; word boundaries are preserved',
                'few_normalized_errors': 'After casefold, punctuation deletion and whitespace collapse: 1-2 edits AND CER <= 10%',
                'more_normalized_errors': 'Other nonzero normalized edits; does not automatically mean the whole line is unreadable',
                'metrics': 'Normalized CER is primary; strict CER/WER remain unchanged. No samples removed.'}
    output.mkdir(parents=True, exist_ok=True)
    (output/'report.json').write_text(json.dumps({'summary': summary, 'protocol': protocol,
                                                'samples': rows}, ensure_ascii=False, indent=2))
    page = ['<!doctype html><meta charset="utf-8"><title>GT OCR error review</title>',
            '<style>body{font-family:system-ui;margin:24px}article{border-top:1px solid #aaa;padding:15px 0}img{max-width:100%;max-height:150px}pre{white-space:pre-wrap}</style>',
            '<h1>GT OCR 错误分组</h1><pre>'+html.escape(json.dumps(summary, ensure_ascii=False, indent=2))+'</pre>',
            '<p>仅格式差异仍可能包含有意义的空格、大小写和标点差异。词间边界保留。以下分类不是人工确认结果，也未从正式评估中排除样本。</p>',
            '<details><summary>分类标准</summary><pre>'+html.escape(json.dumps(protocol,ensure_ascii=False,indent=2))+'</pre></details>',
            '<label>筛选 <select id="filter"><option value="all">全部</option>'+''.join(
                '<option value="'+k+'">'+v+' ('+str(counts[k])+')</option>' for k,v in LABELS.items())+'</select></label>']
    order = {'more_normalized_errors': 0, 'few_normalized_errors': 1, 'formatting_only': 2, 'exact': 3}
    for r in sorted(rows, key=lambda r:(order[r['category']],-r['normalized_errors'],-r['raw_character_errors'])):
        image = os.path.relpath(path.parent/r['image'], output)
        page.append('<article data-category="'+r['category']+'"><h2>'+html.escape(r['key'])+' — '+LABELS[r['category']]+'</h2><img loading="lazy" src="'+html.escape(image,quote=True)+'"><p>标注：'+html.escape(r['reference'])+'</p><p>OCR：'+html.escape(r['prediction'])+'</p><p>原始字符错误：'+str(r['raw_character_errors'])+'；归一化后字符错误：'+str(r['normalized_errors'])+'</p></article>')
    page.append('<script>document.getElementById("filter").onchange=function(){document.querySelectorAll("article").forEach(a=>a.hidden=this.value!=="all"&&a.dataset.category!==this.value)}</script>')
    (output/'index.html').write_text('\n'.join(page))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('Results: '+str(output/'index.html'))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Pretrained evaluation report.json (with local GT images)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    analyze(args.input, args.output or args.input.parent/'gt_ocr_review')


if __name__ == '__main__':
    main()
