import argparse
import json
from functools import partial
from pathlib import Path
import h5py
import numpy as np

import os
import torch
import wandb
import copy
from datetime import datetime
from torch.nn.parallel import DataParallel

from model.vae import VAE
from dataset.vae_dataset import ValDataset
from torch.utils.data import DataLoader
from utils.optim import dit_build_optimizer_and_scheduler
from utils.utils import ModelConfig, save_checkpoint, load_config_from_yaml, set_seed
from trainer.dit_trainer import infer_diffink
from check.dit_metrics import evaluate_outputs

from model.dit import TextEmbedding, InputEmbedding, DiT

def strip_module_prefix(state_dict):
        return {k.replace("module.", ""): v for k, v in state_dict.items()}

def val_diffink(config_path="./configs/dit_val_iam.yaml", checkpoint=None):
    # === 加载配置 ===
    config_dict = load_config_from_yaml(config_path)
    if checkpoint is not None:config_dict['dit_resume_ckpt']=str(checkpoint)

    for field in ('vae_model_path', 'dit_resume_ckpt'):
        if not os.path.isfile(config_dict.get(field) or ''):
            raise FileNotFoundError(f"Missing {field}: {config_dict.get(field)}")

    # === 构建数据集与加载器，并更新类别数 ===
    dataset = ValDataset(config_dict['val_file'], config_dict['text_file'], None)
    if not len(dataset):
        raise ValueError('No validation samples pass the existing length filter')
    config_dict['num_text_embedding'] = len(dataset.text_cache) + 1
    val_loader = DataLoader(dataset, batch_size=config_dict.get('val_batch_size', 1),
                            shuffle=False, num_workers=config_dict.get('val_num_workers', 0),
                            collate_fn=partial(ValDataset.collate_fn,append_sentinel=config_dict.get('append_val_sentinel',True)))
    config = ModelConfig(config_dict)
    with h5py.File(config_dict['val_file']) as hf:
        coordinate_multiplier=float(hf.attrs.get('coordinate_multiplier',1.0))
    if not np.isfinite(coordinate_multiplier) or coordinate_multiplier<=0:
        raise ValueError('Invalid data coordinate multiplier')
    if not np.isclose(coordinate_multiplier,float(config_dict.get('coordinate_multiplier',1.0))):
        raise ValueError('Validation data/config coordinate multiplier mismatch')

    # === set devices===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")

    # === init ===
    set_seed(42)
    vae = VAE(config).to(device)
    dit = DiT(config).to(device)

    # === load vae ====
    vae_model_path = config_dict.get("vae_model_path")
    if vae_model_path and os.path.exists(vae_model_path):
        print(f"Resuming VAE from checkpoint: {vae_model_path}")
        ckpt = torch.load(vae_model_path, map_location='cpu')
        if not np.isclose(coordinate_multiplier,float(ckpt.get('config',{}).get('coordinate_multiplier',1.0))):
            raise ValueError('Validation data/VAE coordinate multiplier mismatch')
        state_dict = ckpt["model_state_dict"]
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = strip_module_prefix(state_dict)
        model_state = vae.state_dict()
        filtered_state = {
            k: v for k, v in state_dict.items()
            if k in model_state and v.shape == model_state[k].shape
        }
        ocr_keys=[key for key in model_state if key.startswith('ocr_model.')]
        style_keys=[key for key in model_state if key.startswith('style_classifier.')]
        ocr_available=bool(ocr_keys) and all(key in filtered_state for key in ocr_keys)
        style_available=bool(style_keys) and all(key in filtered_state for key in style_keys)
        ocr_resolution='points' if ckpt.get('training_impl') is None and 'dataset_signature' in ckpt else 'latent'
        required_prefixes = ('encoder.', 'conv_mu.', 'conv_logvar.', 'decoder.', 'transformer_decoder.')
        missing_required = [k for k in model_state if k.startswith(required_prefixes) and k not in filtered_state]
        if missing_required:
            raise ValueError(f'Incomplete VAE generation weights: {missing_required}')
        # 加载
        missing_keys, unexpected_keys = vae.load_state_dict(filtered_state, strict=False)
        print(f"Loaded VAE with {len(filtered_state)} parameters.")
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
    
    # Load checkpoint if provided
    dit_ckpt_path = config_dict.get("dit_resume_ckpt", None)
    if dit_ckpt_path and os.path.exists(dit_ckpt_path):
        print(f"Resuming DIT from checkpoint: {dit_ckpt_path}")
        ckpt = torch.load(dit_ckpt_path, map_location='cpu')
        trained_config=ckpt.get('config')
        if trained_config is not None:
            for field,default in [('coordinate_multiplier',1.0),('append_val_sentinel',True),('reference_mode','prefix')]:
                if trained_config.get(field,default)!=config_dict.get(field,default):
                    raise ValueError(f'DiT checkpoint/validation config mismatch: {field}')
            if Path(trained_config['vae_model_path']).resolve()!=Path(config_dict['vae_model_path']).resolve():
                raise ValueError('Use the frozen VAE associated with this DiT checkpoint')
        state_dict = ckpt["model_state_dict"]

        # 自动处理 DDP 保存的模型（含 module. 前缀）
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = strip_module_prefix(state_dict)

        dit.load_state_dict(state_dict)
        del ckpt,state_dict
    else:
        print("No valid dit checkpoint found. Starting from scratch.")

    # 开始测试
    output_path = config_dict.get("output_base", './')
    result_path = Path(infer_diffink(dit, vae, val_loader, device, f'{output_path}/step_20_cfg_1',
                                   coordinate_multiplier=coordinate_multiplier))
    # This loader is sequential; preserve exact H5 identity rather than guessing from writer order.
    samples=[]
    for index, sorted_index in enumerate(dataset.sorted_indices):
        key=dataset.keys[int(sorted_index)];group=dataset.hf[key]
        seq=group['point_seq'][:].copy();seq[:,:2]/=coordinate_multiplier
        np.save(result_path/f'gt_{index}.npy',seq)
        samples.append({'index':index,'key':key,'writer_id':group['writer_id'][()].decode('utf-8'),
                        'text':group['line_text'][()].decode('utf-8'),'points':len(seq),
                        'char_points_idx':group['char_points_idx'][:].tolist(),
                        'gt_npy':f'gt_{index}.npy','recon_npy':f'recon_{index}.npy',
                        'recon_svg':f'recon_{index}.svg'})
    manifest={'generation':'DiT prefix continuation, not VAE reconstruction',
        'prefix_ratio':0.3,'sampling_timesteps':20,'cfg_scale':1.0,'source_h5':config_dict['val_file'],
        'coordinate_multiplier':coordinate_multiplier,'geometry_units':'Original normalized coordinates; model input multiplier inverted before export',
        'vae_checkpoint':config_dict['vae_model_path'],'dit_checkpoint':config_dict['dit_resume_ckpt'],
        'config':config_dict,'samples':samples}
    (result_path/'source_samples.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    writer_path=config_dict.get('writer_file')
    writer_ids=json.loads(Path(writer_path).read_text())['train'] if writer_path else []
    style_available=style_available and len(writer_ids)==config_dict['num_writer']
    evaluate_outputs(vae,result_path,manifest,list(dataset.text_cache),writer_ids,device,
                     ocr_available=ocr_available,style_available=style_available,ocr_resolution=ocr_resolution)
    dataset.hf.close()
    print('Results:',result_path,flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/dit_val_iam.yaml')
    parser.add_argument('--checkpoint',type=Path,help='Override the trained DiT checkpoint')
    args = parser.parse_args()
    val_diffink(args.config,args.checkpoint)
