"""Same-writer, different-text pairs; no prefix concatenation or new data split."""
import hashlib
import json
from collections import defaultdict

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from check.text_metrics import normalize_text


class IAMReferenceDataset(Dataset):
    def __init__(self,path,text_file,seed=42,training=True):
        self.path=str(path);self.seed=seed;self.training=training;self.epoch=0;self.hf=None
        self.vocabulary=list(json.load(open(text_file)))
        self.char_to_id={c:i for i,c in enumerate(self.vocabulary)}
        self.records=[];by_writer=defaultdict(list)
        with h5py.File(self.path) as hf:
            self.coordinate_multiplier=float(hf.attrs.get('coordinate_multiplier',1.))
            for key in sorted(hf):
                g=hf[key];text=g['line_text'][()].decode('utf-8')
                if len(text)<2:continue
                if set(text)-set(self.vocabulary):raise ValueError('Unknown characters in '+key)
                writer=g['writer_id'][()].decode('utf-8')
                index=len(self.records)
                self.records.append({'key':key,'text':text,'normalized_text':normalize_text(text),'writer_id':writer,'points':len(g['point_seq'])})
                by_writer[writer].append(index)
        self.other_writer=[]
        self.candidates=[]
        for i,r in enumerate(self.records):
            choices=[j for j in by_writer[r['writer_id']] if j!=i and self.records[j]['normalized_text']!=r['normalized_text']]
            if not choices:raise ValueError('No same-writer/different-text reference for '+r['key'])
            self.candidates.append(choices)
            other=next((j for j,v in enumerate(self.records) if v['writer_id']!=r['writer_id']),None)
            if other is None:raise ValueError('Need more than one writer for reference diagnostics')
            self.other_writer.append(other)

    def __len__(self):return len(self.records)
    def set_epoch(self,epoch):self.epoch=epoch

    def reference_index(self,index):
        epoch=self.epoch if self.training else 0
        key=f'{self.seed}:{epoch}:{self.records[index]["key"]}'.encode()
        return self.candidates[index][int.from_bytes(hashlib.sha256(key).digest()[:8],'big')%len(self.candidates[index])]

    def __getitem__(self,index):
        if self.hf is None:self.hf=h5py.File(self.path,'r')
        ref_index=self.reference_index(index);row=self.records[index];ref=self.records[ref_index]
        target=self.hf[row['key']]['point_seq'][:].astype(np.float32)
        reference=self.hf[ref['key']]['point_seq'][:].astype(np.float32)
        result={'row':row,'reference_row':ref,'target':target,'reference':reference,
                'text_ids':np.array([self.char_to_id[c] for c in row['text']],np.int64),
                'char_points_idx':self.hf[row['key']]['char_points_idx'][:].tolist()}
        if not self.training:
            wrong=self.records[self.other_writer[index]]
            result['wrong_reference']=self.hf[wrong['key']]['point_seq'][:].astype(np.float32)
        return result

    def close(self):
        if self.hf is not None:self.hf.close();self.hf=None

    @staticmethod
    def collate(batch):
        def pad(field):
            lengths=torch.tensor([len(x[field]) for x in batch]);n=int((lengths.max().item()+7)//8*8)
            seq=torch.zeros(len(batch),n,5);seq[:,:,4]=1
            for i,x in enumerate(batch):seq[i,:len(x[field])]=torch.from_numpy(x[field])
            mask=torch.arange(n)[None,:]<lengths[:,None]
            return seq,mask
        target,mask=pad('target');reference,refmask=pad('reference')
        text=torch.full((len(batch),max(len(x['text_ids']) for x in batch)),-1,dtype=torch.long)
        for i,x in enumerate(batch):text[i,:len(x['text_ids'])]=torch.from_numpy(x['text_ids'])
        result={'target':target,'target_mask':mask,'reference':reference,'reference_mask':refmask,
                'text':text,'rows':[x['row'] for x in batch],
                'reference_rows':[x['reference_row'] for x in batch],
                'char_points_idx':[x['char_points_idx'] for x in batch]}
        if 'wrong_reference' in batch[0]:
            result['wrong_reference'],result['wrong_reference_mask']=pad('wrong_reference')
        return result
