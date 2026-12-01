"""Shared independent OCR/writer training, with a reproducible within-writer split."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import tempfile

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import yaml

from model.recognizer import TrajectoryRecognizer


IMPLEMENTATION = 'independent_trajectory_recognizer_v1'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_split(config):
    characters = list(json.loads(Path(config['text_file']).read_text()))
    if len(set(characters)) != len(characters) or any(len(c) != 1 for c in characters):
        raise ValueError('Expected a character dictionary')
    rows, seen, digest = [], set(), hashlib.sha256()
    for filename in config['data_files']:
        # Hash data, not just filenames, to detect changed input on resume.
        with Path(filename).open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        with h5py.File(filename, 'r') as hf:
            multiplier = float(hf.attrs.get('coordinate_multiplier', 1.0))
            if not np.isclose(multiplier, config['coordinate_multiplier']):
                raise ValueError('Input coordinate multiplier mismatch: ' + filename)
            for key in sorted(hf):
                if key in seen:
                    raise ValueError('Duplicate sample key: ' + key)
                seen.add(key)
                g = hf[key]
                text = g['line_text'].asstr()[()]
                points = len(g['point_seq'])
                if points < 1 or not text:
                    raise ValueError('Empty sample: ' + key)
                if set(text) - set(characters):
                    raise ValueError('Unknown character: ' + key)
                rows.append({'file': filename, 'key': key,
                             'writer_id': g['writer_id'].asstr()[()],
                             'text': text, 'points': points})
    by_writer = defaultdict(list)
    for row in rows:
        by_writer[row['writer_id']].append(row)
    if not 0 < config['val_fraction'] < 1:
        raise ValueError('val_fraction must be between zero and one')
    rng = random.Random(config['seed'])
    train, val = [], []
    for writer in sorted(by_writer):
        items = by_writer[writer]
        if len(items) < 2:
            raise ValueError('Cannot split writer with fewer than two lines: ' + writer)
        rng.shuffle(items)
        n = max(1, min(len(items) - 1, round(len(items) * config['val_fraction'])))
        val.extend(items[:n])
        train.extend(items[n:])
    split = {'seed': config['seed'], 'val_fraction': config['val_fraction'],
             'coordinate_multiplier': config['coordinate_multiplier'],
             'data_sha256': digest.hexdigest(), 'characters': characters,
             'writers': sorted(by_writer), 'train': train, 'val': val}
    signature = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    return split, signature


class Lines(Dataset):
    def __init__(self, rows, augmentation=None):
        self.rows = rows
        self.handles = {}
        self.augmentation = augmentation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if row['file'] not in self.handles:
            self.handles[row['file']] = h5py.File(row['file'], 'r')
        x = np.asarray(self.handles[row['file']][row['key']]['point_seq'], dtype=np.float32)
        if x.shape != (row['points'], 5) or not np.isfinite(x).all():
            raise ValueError('Invalid trajectory: ' + row['key'])
        if self.augmentation:
            # Tiny whole-line transforms only: preserve order, strokes and
            # local smoothness. Bounds are in the input coordinate units.
            x = x.copy()
            scale = np.random.uniform(*self.augmentation['scale_range'])
            shift = np.random.uniform(-self.augmentation['translation'],
                                      self.augmentation['translation'], size=2)
            x[:, :2] = x[:, :2] * scale + shift
        return torch.from_numpy(x), row

    def close(self):
        for handle in self.handles.values():
            handle.close()


def collate(rows):
    return list(zip(*rows))


def make_loaders(config, split, task):
    augmentation = config.get('writer_augmentation') if task == 'writer' else None
    datasets = {part: Lines(split[part], augmentation if part == 'train' else None)
                for part in ('train', 'val')}
    sampler = None
    if task == 'writer' and config.get('balance_writers', False):
        counts = Counter(row['writer_id'] for row in split['train'])
        weights = [1.0 / counts[row['writer_id']] for row in split['train']]
        # Equal expected probability per writer, not a guarantee per batch.
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    loaders = {part: DataLoader(data, batch_size=config['batch_size'],
                               shuffle=part == 'train' and sampler is None,
                               sampler=sampler if part == 'train' else None,
                               num_workers=0, collate_fn=collate)
               for part, data in datasets.items()}
    return datasets, loaders


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j-1] + (left != right)))
        previous = current
    return previous[-1]


def run_epoch(model, loader, device, characters, writers, optimizer=None, label_smoothing=0.0):
    training = optimizer is not None
    model.train(training)
    char_ids = {c: i + 1 for i, c in enumerate(characters)}
    writer_ids = {w: i for i, w in enumerate(writers)}
    total_loss = used = invalid = correct = char_errors = word_errors = chars = words = 0
    predictions = []
    writer_totals, writer_correct = Counter(), Counter()
    top5_correct = 0
    with torch.set_grad_enabled(training):
        for step, (sequences, rows) in enumerate(loader, 1):
            sequences = [x.to(device) for x in sequences]
            logits, lengths = model(sequences)
            if model.task == 'ocr':
                targets = [torch.tensor([char_ids[c] for c in r['text']], device=device) for r in rows]
                minimum = [len(t) + int((t[1:] == t[:-1]).sum()) for t in targets]
                eligible = [i for i, n in enumerate(minimum) if n <= int(lengths[i])]
                invalid += len(rows) - len(eligible)
                if eligible:
                    target_lengths = torch.tensor([len(targets[i]) for i in eligible], dtype=torch.long)
                    loss = nn.functional.ctc_loss(
                        logits[:, eligible].log_softmax(2),
                        torch.cat([targets[i] for i in eligible]), lengths[eligible].cpu(),
                        target_lengths, blank=0, zero_infinity=False)
                else:
                    loss = None
                if not training:
                    decoded = logits.argmax(2).T.cpu()
                    for i, row in enumerate(rows):
                        ids = torch.unique_consecutive(decoded[i, :int(lengths[i])]).tolist()
                        text = ''.join(characters[k-1] for k in ids if k)
                        reference = row['text']
                        ce = edit_distance(reference, text)
                        we = edit_distance(reference.split(), text.split())
                        char_errors += ce; word_errors += we
                        chars += len(reference); words += len(reference.split())
                        predictions.append({'key': row['key'], 'writer_id': row['writer_id'],
                                            'reference': reference, 'prediction': text,
                                            'ctc_eligible': i in eligible,
                                            'character_errors': ce, 'word_errors': we})
                count = len(eligible)
            else:
                labels = torch.tensor([writer_ids[r['writer_id']] for r in rows], device=device)
                loss = nn.functional.cross_entropy(
                    logits, labels, label_smoothing=label_smoothing if training else 0.0)
                correct += int((logits.argmax(1) == labels).sum())
                top5 = logits.topk(min(5, len(writers)), dim=1).indices
                top5_correct += int((top5 == labels[:, None]).any(1).sum())
                count = len(rows)
                if not training:
                    for row, index in zip(rows, logits.argmax(1).tolist()):
                        writer_totals[row['writer_id']] += 1
                        writer_correct[row['writer_id']] += writers[index] == row['writer_id']
                        predictions.append({'key': row['key'], 'writer_id': row['writer_id'],
                                            'prediction': writers[index]})
            if loss is not None:
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss; no checkpoint overwritten')
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                total_loss += loss.item() * count
                used += count
            if training and (step == 1 or step % 20 == 0):
                print('  step {}/{} loss={}'.format(step, len(loader), loss.item() if loss is not None else None), flush=True)
    if not used:
        raise ValueError('No samples eligible for the training objective')
    metrics = {'loss': total_loss / used, 'objective_samples': used,
               'samples': len(loader.dataset)}
    if model.task == 'ocr':
        metrics['ctc_ineligible_samples'] = invalid
        if not training:
            metrics.update(cer=char_errors/chars if chars else None,
                           wer=word_errors/words if words else None,
                           character_errors=char_errors, reference_characters=chars,
                           word_errors=word_errors, reference_words=words)
    else:
        metrics['accuracy'] = correct / used
        metrics['top5_accuracy'] = top5_correct / used
        if not training:
            metrics['macro_accuracy'] = sum(writer_correct[w] / n for w, n in writer_totals.items()) / len(writer_totals)
    return metrics, predictions


def atomic_save(payload, path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main(task):
    parser = argparse.ArgumentParser(description='Train an independent IAM ' + task + ' evaluator')
    parser.add_argument('--config', type=Path, default=Path('configs/iam_recognizers.yaml'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check-data', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config.get('task', task) != task:
        raise ValueError('This configuration is for task=' + config['task'])
    split, signature = build_split(config)
    for part in ('train', 'val'):
        rows = split[part]
        ineligible = sum((r['points']+7)//8 < len(r['text']) + sum(a == b for a,b in zip(r['text'],r['text'][1:])) for r in rows)
        print('{}: {} lines, {} writers, CTC-ineligible {}'.format(part, len(rows), len({r['writer_id'] for r in rows}), ineligible), flush=True)
    print('Split signature: ' + signature, flush=True)
    if args.check_data:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA GPU job; --check-data works on CPU')
    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    seed_all(config['seed'])
    model = TrajectoryRecognizer(config, task, split['characters'], split['writers']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['num_epochs'], eta_min=config['min_lr'])
    datasets, loaders = make_loaders(config, split, task)
    start = 0; best = float('inf'); stale = 0
    if args.resume:
        ckpt = torch.load(str(args.resume), map_location='cpu', weights_only=False)
        if (ckpt.get('implementation') != IMPLEMENTATION or ckpt['task'] != task
                or ckpt['config'] != config or ckpt['split_signature'] != signature):
            raise ValueError('Resume task/config/data mismatch')
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start, best, stale = ckpt['epoch'], ckpt['best_score'], ckpt['stale_epochs']
        torch.set_rng_state(ckpt['torch_rng']); torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
        np.random.set_state(ckpt['numpy_rng']); random.setstate(ckpt['python_rng'])
        output = args.resume.resolve().parent.parent
    else:
        base = Path(config['output_base']) / task
        base.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='run_', dir=str(base)))
    (output/'ckpt').mkdir(exist_ok=True)
    (output/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (output/'split.json').write_text(json.dumps(split, ensure_ascii=False, indent=2))
    print('Output: ' + str(output), flush=True)
    try:
        for epoch in range(start, config['num_epochs']):
            print('Epoch {}/{}'.format(epoch+1, config['num_epochs']), flush=True)
            training, _ = run_epoch(model, loaders['train'], device, split['characters'], split['writers'], optimizer,
                                    label_smoothing=config.get('label_smoothing', 0.0) if task == 'writer' else 0.0)
            validation, predictions = run_epoch(model, loaders['val'], device, split['characters'], split['writers'])
            score = validation['cer'] if task == 'ocr' else 1-validation['accuracy']
            improved = score < best
            best = min(best, score); stale = 0 if improved else stale+1
            record = {'epoch': epoch+1, 'train': training, 'val': validation,
                      'lr': optimizer.param_groups[0]['lr']}
            scheduler.step()
            with (output/'history.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            print(json.dumps(record), flush=True)
            payload = {'implementation': IMPLEMENTATION, 'task': task, 'config': config,
                       'split_signature': signature, 'characters': split['characters'],
                       'writers': split['writers'], 'epoch': epoch+1, 'best_score': best,
                       'stale_epochs': stale, 'model_state_dict': model.state_dict(),
                       'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                       'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                       'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}
            atomic_save(payload, output/'ckpt/latest.pt')
            if improved:
                atomic_save(payload, output/'ckpt/best.pt')
                (output/'best_validation.json').write_text(json.dumps({'epoch': epoch+1, 'metrics': validation,
                    'samples': predictions}, ensure_ascii=False, indent=2))
            if stale >= config['patience']:
                print('Early stopping', flush=True)
                break
    finally:
        for data in datasets.values():
            data.close()
