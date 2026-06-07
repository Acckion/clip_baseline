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
    parser.add_argument('-ckp_path', default=None, help='source-domain-trained checkpoint')
    
    ### clip_lora ###
    parser.add_argument('-data_path', default='/home/liuyuhan/fangbohan/cdfsl_dataset', type=str, help='')
    parser.add_argument('-save_path', default='./output/CLIP-LoRA', type=str, help='')
    parser.add_argument('-backbone', default='ViT-B/16', type=str)
    parser.add_argument('-encoder', type=str, choices=['text', 'vision', 'both'], default='both')
    parser.add_argument('-position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'])
    parser.add_argument('-params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA')
    parser.add_argument('-r', default=16, type=int, help='the rank of the low-rank matrices')
    parser.add_argument('-alpha', default=8, type=int, help='scaling (see LoRA paper)')
    parser.add_argument('-dropout_rate', default=0.25, type=float, help='dropout rate applied before the LoRA module') 
    
    parser.add_argument('-base_lr', default=2e-4, type=float)   
    parser.add_argument('-lora_lr', default=2e-4, type=float)
    parser.add_argument('-coop_lr', default=2e-3, type=float)
    parser.add_argument('-seed', default=1, type=int)
    parser.add_argument('-total_epoch', default=100, type=int)
    parser.add_argument('-save_lora', default=False, type=bool)
    parser.add_argument('-filename', default="clip-lora", type=str)
    parser.add_argument('-lora_type', type=str, default='linear')
    # parser.add_argument('-ctx_init', default="a photo of a ", type=str)

    parser.add_argument('-aux_param', default=0.0, type=float)   #7
    parser.add_argument('-aux_param2', default=0.0, type=float)  #8
    parser.add_argument('-pos_rate', default=1.0, type=float)  #8  
    parser.add_argument('-aux_container', default={}, type=dict) 
    parser.add_argument('-beta_a', type=float, default=0.0)
    parser.add_argument('-beta_b', type=float, default=0.0)
  
   
    # ##### coop #######
    # parser.add_argument('-model_name', type=str, default="ViT-B/16")
    parser.add_argument('-n_ctx', type=int, default=4)
    parser.add_argument('-ctx_init', type=str, default="a photo of a")
    parser.add_argument('-img_size', type=int, default=224)
    # parser.add_argument('-layer', type=int, default=0)
    # parser.add_argument('-csc', type=bool, default=False, help="class-specific context")
    parser.add_argument('-ctp', type=str, default="end", help="class_token_position")
    # parser.add_argument('-init_weights', type=str, default="")
    # parser.add_argument('-use_cuda', type=bool, default=True)
    # # parser.add_argument('-aug', type=bool, default=False)

    parser.add_argument('-test_bs', default=64, type=int, help ='test batch size')
    parser.add_argument('-visual_attn_drop_rate', default=0.0, type=float)#0.2
    parser.add_argument('-text_attn_drop_rate', default=0.0, type=float)#0.1

    parser.add_argument('-score_mode', type=str, default='sum', choices=['sum', 'margin', 'margin_rank', 'margin_rank_v2', 'margin_tier', 'competition', 'consistency'],
                        help='Token scoring method: sum (paper), margin (pos-maxneg), margin_rank (ranking+neg suppression), margin_rank_v2 (rank-based margin), margin_tier (percentile-based tiered scoring), competition (gap * structure metric), consistency (cross-sample class-profile alignment)')
    parser.add_argument('-tir_high_ratio', default=0.33, type=float,
                        help='High-tier token ratio for margin_tier mode (default: 0.33)')
    parser.add_argument('-tir_low_ratio', default=0.33, type=float,
                        help='Low-tier token ratio for margin_tier mode (default: 0.33)')
    parser.add_argument('-tir_tier_scale', default=1.0, type=float,
                        help='Weight scaling factor for tiered tokens (default: 1.0)')

    parser.add_argument('-test_iter_num', default=None, type=int, help='Number of test iterations (default: 100 for 1-shot, 400 for 5-shot)')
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
    parser.add_argument('-tir_weight_map', type=str, default='linear',
                        choices=['linear', 'sigmoid', 'softplus', 'relu_norm', 'exp_norm'],
                        help='Weight mapping function for margin mode (default: linear)')
    parser.add_argument('-tir_competition_metric', type=str, default='dominant',
                        choices=['dominant', 'gini', 'entropy'],
                        help='Competition structure metric for competition score_mode: '
                             'dominant (gap * max/sum), gini (gap * gini coefficient), '
                             'entropy (gap * (1 - normalized entropy))')
    parser.add_argument('-tir_consistency_mode', type=str, default='alone',
                        choices=['alone', 'times_margin'],
                        help='Consistency scoring mode: alone (pairwise cos-sim of K-dim profile only) '
                             'or times_margin (consistency * margin)')
    parser.add_argument('-tir_consistency_alpha', type=float, default=0.5,
                        help='Alpha threshold for consistency_alone mode (consistency is in [0,1] range, '
                             'default 0.5; only used when score_mode=consistency and consistency_mode=alone)')
    parser.add_argument('-tir_probe', type=int, default=0,
                        help='Enable diagnostic probe (txt_margin / proto_margin / flip_rate) '
                             'after the test loop. 0=off, 1=on. (default: 0)')

    parser.add_argument('-run_diagnostics', type=int, default=0,
                        help='Enable comprehensive diagnostic experiments. 0=off, 1=on. (default: 0)')
    parser.add_argument('-diagnostic_save_dir', type=str, default='./output/diagnostics',
                        help='Directory to save diagnostic results (default: ./output/diagnostics)')
    parser.add_argument('-diagnostic_iterations', type=int, default=20,
                        help='Number of episodes for diagnostic evaluation (default: 20). '
                             'Warning: 20 is for debugging only. Final conclusions require at least 200.')
    parser.add_argument('-diag1_token_topk', type=int, default=10,
                        help='Top-k tokens for patch score aggregation in Diagnostic 1 (default: 10)')
    parser.add_argument('-diag3_top_r', type=int, default=20,
                        help='Top-r patches per class in support evidence bank for Diagnostic 3 (default: 20)')
    parser.add_argument('-diag3_match_topk', type=int, default=5,
                        help='Top-k for query-bank matching in Diagnostic 3 (default: 5)')
    parser.add_argument('-diag3_token_topk', type=int, default=10,
                        help='Top-k tokens for query-bank aggregation in Diagnostic 3 (default: 10)')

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
