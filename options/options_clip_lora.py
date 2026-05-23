import numpy as np
import os
import glob
import torch
import argparse


def parse_args(script):
    parser = argparse.ArgumentParser(description= 'few-shot script %s' %(script))
    parser.add_argument('-dataset', default='multi', help='miniImagenet/CropDisease/EuroSAT/ISIC2018/ChestX, specify multi for training with multiple domains')
    parser.add_argument('-test_n_way', default=5, type=int,    help='class num to classify for testing (validation) ')
    parser.add_argument('-n_shot', default=5, type=int,    help='number of labeled data in each class, same as n_support')
    parser.add_argument('-aug', action='store_true',  help='perform data augmentation or not during training ')
    

    parser.add_argument('-split', default='novel', help='base/val/novel')
    
    ### clip_lora ###
    parser.add_argument('-data_path', default='/home/yxz/cdfsl_dataset', type=str, help='')
    parser.add_argument('-save_path', default='./output/CLIP-LoRA', type=str, help='')
    parser.add_argument('-backbone', default='ViT-B/16', type=str)
    parser.add_argument('-encoder', type=str, choices=['text', 'vision', 'both'], default='both')
    parser.add_argument('-position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'])
    parser.add_argument('-params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA')
    parser.add_argument('-r', default=16, type=int, help='the rank of the low-rank matrices')
    parser.add_argument('-alpha', default=8, type=int, help='scaling (see LoRA paper)')
    parser.add_argument('-dropout_rate', default=0.25, type=float, help='dropout rate applied before the LoRA module') 
    
    parser.add_argument('-lr', default=2e-4, type=float)
    parser.add_argument('-seed', default=1, type=int)
    parser.add_argument('-total_epoch', default=100, type=int)
    parser.add_argument('-test_iter_num', default=None, type=int, help='Number of test iterations (default: 100 for 1-shot, 400 for 5-shot)')

    ### CovCLIP suppression ###
    parser.add_argument('-covclip_mean_net', default='', type=str, help='path to CovCLIP mean.pth')
    parser.add_argument('-covclip_std_net', default='', type=str, help='path to CovCLIP std.pth')
    parser.add_argument('-covclip_text_feats', default='', type=str, help='path to clip_b16 text features .pt file')
    parser.add_argument('-suppress_alpha', default=0.1, type=float, help='weight of suppression loss')
    parser.add_argument('-minor_ratio', default=0.2, type=float, help='fraction of minor (low-variance) dims to suppress')
    parser.add_argument('-covclip_gate_min_logstd', default=0.15, type=float,
                        help='enable suppress only when std(log lambda_text) >= this threshold')
    parser.add_argument('-covclip_gate_use_ema', action='store_true',
                        help='use EMA-smoothed text anisotropy for gating')
    parser.add_argument('-covclip_diag_ema', default=0.9, type=float,
                        help='EMA decay for diagnostic stats (used when -covclip_gate_use_ema is set)')
    parser.add_argument('-covclip_mix_support', action='store_true',
                        help='mix support-set variance into text variance when selecting minor dims')
    parser.add_argument('-covclip_mix_gamma', default=0.5, type=float,
                        help='support variance weight in mixed variance used for minor-dim selection')
    parser.add_argument('-covclip_use_support_pca', action='store_true',
                        help='use support-set PCA subspace instead of minor-mask suppression')
    parser.add_argument('-covclip_support_pca_energy', default=0.9, type=float,
                        help='support PCA energy ratio used to define the principal subspace')
    parser.add_argument('-covclip_query_diag', action='store_true',
                        help='report query shortcut-score stats for correct vs wrong predictions')
    parser.add_argument('-save_lora', default=False, type=bool)
    parser.add_argument('-filename', default="clip-lora", type=str)
    parser.add_argument('-lora_type', type=str, default='linear')
    parser.add_argument('-score_mode', type=str, default='sum', choices=['sum', 'margin', 'margin_rank'],
                        help='Token scoring method: sum (paper), margin (pos-maxneg), margin_rank (ranking+neg suppression)')
    parser.add_argument('-test_use_tir', action='store_true',
                        help='Apply TIR during testing (default: False, only during training)')
    parser.add_argument('-tir_alpha', default=3.0, type=float,
                        help='TIR alpha parameter (importance threshold)')
    parser.add_argument('-tir_beta', default=0.5, type=float,
                        help='TIR beta parameter (weight penalty strength)')
    parser.add_argument('-tir_topk_ratio', default=0.3, type=float,
                        help='TIR top-k ratio for sum mode')
    parser.add_argument('-tir_layers', metavar='N', type=int, nargs='+', default=[8, 10],
                        help='Layer indices to apply TIR (default: 8 10)')
    parser.add_argument('-tir_temperature', default=1.0, type=float,
                        help='Temperature for margin scaling (default: 1.0, <1 amplifies margin)')
    parser.add_argument('-tir_topk_neg_k', default=1, type=int,
                        help='Number of top-k negative samples to average (default: 1, use >1 for topk_neg_avg)')
    # parser.add_argument('-ctx_init', default="a photo of a ", type=str)
    
    # ##### coop #######
    # parser.add_argument('-model_name', type=str, default="ViT-B/16")
    # parser.add_argument('-n_ctx', type=int, default=4)
    parser.add_argument('-ctx_init', type=str, default="a photo of a")
    parser.add_argument('-img_size', type=int, default=224)
    # parser.add_argument('-layer', type=int, default=0)
    # parser.add_argument('-csc', type=bool, default=False, help="class-specific context")
    # parser.add_argument('-ctp', type=str, default="end", help="class_token_position")
    # parser.add_argument('-init_weights', type=str, default="")
    # parser.add_argument('-use_cuda', type=bool, default=True)
    # # parser.add_argument('-aug', type=bool, default=False)
    
    ##### test-time tuning #####
    # parser.add_argument('-ttt', action='store_true',  help='perform data augmentation or not during training ')
    # parser.add_argument('-ttt_lr', default=2e-4, type=float)
    # parser.add_argument('-tta_steps', default=1, type=int)
    # parser.add_argument('-n_views', default=10, type=int)
    # parser.add_argument('-selection_p', default=0.1, type=float, help='confidence selection percentile')



    return parser.parse_args()


def get_assigned_file(checkpoint_dir,num):
    assign_file = os.path.join(checkpoint_dir, '{:d}.tar'.format(num))
    return assign_file

def get_resume_file(checkpoint_dir, resume_epoch=-1):
    filelist = glob.glob(os.path.join(checkpoint_dir, '*.tar'))
    if len(filelist) == 0:
        return None

    filelist =  [ x  for x in filelist if os.path.basename(x) != 'best_model.tar' ]
    epochs = np.array([int(os.path.splitext(os.path.basename(x))[0]) for x in filelist])
    max_epoch = np.max(epochs)
    epoch = max_epoch if resume_epoch == -1 else resume_epoch
    resume_file = os.path.join(checkpoint_dir, '{:d}.tar'.format(epoch))
    return resume_file

def get_best_file(checkpoint_dir):
    best_file = os.path.join(checkpoint_dir, 'best_model.tar')
    if os.path.isfile(best_file):
        return best_file
    else:
        return get_resume_file(checkpoint_dir)

def load_warmup_state(filename, method):
    print('  load pre-trained model file: {}'.format(filename))
    warmup_resume_file = get_resume_file(filename)
    print(' warmup_resume_file:', warmup_resume_file)
    tmp = torch.load(warmup_resume_file)
    if tmp is not None:
        state = tmp['state']
        state_keys = list(state.keys())
        print(state_keys)
        for i, key in enumerate(state_keys):
            if 'relationnet' in method and "feature." in key:
                newkey = key.replace("feature.","")
                state[newkey] = state.pop(key)
            elif method == 'gnnnet' and 'feature.' in key:
                newkey = key.replace("feature.","")
                state[newkey] = state.pop(key)
            elif method == 'matchingnet' and 'feature.' in key and '.7.' not in key:
                newkey = key.replace("feature.","")
                state[newkey] = state.pop(key)
            elif('VAE_model.' in key):
                newkey = key.replace("VAE_model.","")
                state[newkey] = state.pop(key)

            else:
                state.pop(key)
    else:
        raise ValueError(' No pre-trained encoder file found!')
    return state



def load_warmup_state_speci(filename, method):
    print('  load pre-trained model file: {}'.format(filename))
    #warmup_resume_file = get_resume_file(filename)
    warmup_resume_file = filename
    print(' warmup_resume_file:', warmup_resume_file)
    tmp = torch.load(warmup_resume_file)
    if tmp is not None:
        state = tmp['state']
        state_keys = list(state.keys())
        print(state_keys)
        for i, key in enumerate(state_keys):
            if 'relationnet' in method and "feature." in key:
                newkey = key.replace("feature.","")
                state[newkey] = state.pop(key)
            elif method == 'gnnnet' and 'feature.' in key:
                newkey = key.replace("feature.","")
                state[newkey] = state.pop(key)
            elif method == 'matchingnet' and 'feature.' in key and '.7.' not in key:
                newkey = key.replace("feature.","")
                state[newkey] = state.pop(key)
            elif('VAE_model.' in key):
                newkey = key.replace("VAE_model.","")
                state[newkey] = state.pop(key)
            else:
                state.pop(key)
    else:
        raise ValueError(' No pre-trained encoder file found!')
    return state
