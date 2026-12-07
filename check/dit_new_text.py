"""Plan prefix-only new-text experiments without model imports or target trajectories."""
import hashlib
import math
import re

import numpy as np


def choose_prefix(text,ratio=.3):
    wanted=max(1,round(len(text)*ratio))
    ends=[m.end() for m in re.finditer(r'\s+',text) if text[m.end():].strip()]
    if not ends:raise ValueError('Reference needs at least two words')
    return min(ends,key=lambda end:(abs(end-wanted),end))


def plan_case(group,key,target,vocabulary,length_scale=1.,max_points=4096):
    if not isinstance(target,str) or not target.strip() or '\n' in target or '\r' in target:
        raise ValueError('Target must be a nonempty single line')
    if target!=target.strip():raise ValueError('Target must not have leading/trailing whitespace')
    text=group['line_text'][()].decode('utf-8')
    count=choose_prefix(text)
    prefix_text=text[:count]
    # Endpoint annotations are exclusive. Spaces may share the preceding endpoint.
    ends=group['char_points_idx'][:]
    if len(ends)!=len(text) or np.any(np.diff(ends)<0):raise ValueError('Invalid character endpoints')
    prefix_end=int(ends[count-1])
    if prefix_end<=0:raise ValueError('Empty prefix trajectory')
    prefix=group['point_seq'][:prefix_end].astype(np.float32)
    if len(prefix)!=prefix_end or prefix.shape[1]!=5 or not np.isfinite(prefix).all():raise ValueError('Invalid reference prefix')
    if not np.all(np.isin(prefix[:,2:],[0,1])) or not np.all(prefix[:,2:].sum(1)==1):raise ValueError('Invalid prefix pen states')
    full_text=prefix_text+target
    unknown=sorted(set(full_text)-set(vocabulary))
    if unknown:raise ValueError('Characters outside trained vocabulary: '+repr(unknown))
    if not math.isfinite(length_scale) or length_scale<=0:raise ValueError('Invalid length scale')
    prefix_nonspace=sum(not c.isspace() for c in prefix_text)
    target_nonspace=sum(not c.isspace() for c in target)
    prefix_blocks=math.ceil(prefix_end/8)
    suffix_points=max(8,round(prefix_end/max(prefix_nonspace,1)*target_nonspace*length_scale))
    suffix_blocks=math.ceil(suffix_points/8)
    total_blocks=prefix_blocks+suffix_blocks
    # TextEmbedding silently truncates tokens longer than the latent sequence.
    if total_blocks<len(full_text):raise ValueError('Estimated latent length would truncate target text')
    if total_blocks*8>max_points:raise ValueError('Estimated line exceeds max_points; shorten target or adjust length_scale')
    meta={'reference_key':key,'writer_id':group['writer_id'][()].decode('utf-8'),
          'reference_text':text,'prefix_text':prefix_text,'target_text':target,'conditioning_text':full_text,
          'prefix_characters':count,'prefix_character_fraction':count/len(full_text),
          'reference_prefix_points':prefix_end,'retained_prefix_latent_blocks':prefix_blocks,
          'output_prefix_points':prefix_blocks*8,'estimated_suffix_points':suffix_blocks*8,
          'estimated_total_points':total_blocks*8,'length_scale':length_scale,
          'prefix_sha256':hashlib.sha256(prefix.tobytes()).hexdigest(),
          'length_policy':'Only supplied prefix points per non-whitespace character; fixed 8x latent alignment. Not learned duration prediction or target GT length.',
          'conditioning_policy':'Encode only supplied prefix, with <=7 EOS padding points, then zero-pad latent condition. No suffix trajectory enters encoder or diffusion condition.',
          'vocabulary_status':'All characters seen in trained vocabulary; new text does not mean new character embeddings.'}
    return meta,prefix


def trajectory_strokes(seq):
    """Complete trajectory paths; no distance filtering or smoothing."""
    runs=[];active=[];used=np.zeros(len(seq),bool)
    for i in range(len(seq)-1):
        if seq[i,2]==1:
            if not active:active=[i]
            active.append(i+1);used[i:i+2]=True
        elif active:runs.append(seq[active,:2]);active=[]
    if active:runs.append(seq[active,:2])
    runs.extend(seq[i:i+1,:2] for i in np.flatnonzero(~used))
    return runs
