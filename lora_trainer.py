import numpy as np
import torch
from torch.autograd import Variable
import torch.optim
import random
import os

from data.datamgr import SetDataManager
from options.options_clip_lora import parse_args

from utils import *
from lora_utils import *
import torch.nn.functional as F

from datetime import datetime

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from loralib.utils import mark_only_lora_as_trainable, apply_lora, get_lora_parameters, save_lora

import os

##### CLIP-LoRA #####

_tokenizer = _Tokenizer()

def load_clip_to_cpu(args):
    backbone_name = args.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model

def log(out, log_str):
    out.write(log_str + '\n')
    out.flush()
    print(log_str)

def evaluate(args, clip_model, classnames, images):
    clip_model.eval()
    with torch.no_grad():
        template = args.ctx_init
        texts = [template+(classname.replace('_', ' ')) for classname in classnames]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
        text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_features = clip_model.encode_image(images)
        image_features = image_features/image_features.norm(dim=-1, keepdim=True)
                
    logit_scale = clip_model.logit_scale.exp()
    logits = logit_scale * image_features @ text_features.t()
    return logits

def forward(args, clip_model, classnames, images):
    
    template = args.ctx_init
    texts = [template+(classname.replace('_', ' ')) for classname in classnames]
    if args.encoder == 'text' or args.encoder == 'both':
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                texts = clip.tokenize(texts).cuda()
                class_embeddings = clip_model.encode_text(texts)
    text_features = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)
    
    if args.encoder == 'vision' or args.encoder == 'both':
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_features = clip_model.encode_image(images)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                image_features = clip_model.encode_image(images)
    image_features = image_features/image_features.norm(dim=-1, keepdim=True)
                
    logit_scale = clip_model.logit_scale.exp()
    cosine_similarity = logit_scale * image_features @ text_features.t()

    return cosine_similarity

def finetune(args, dataset):
    
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    out_file = 'output/log/'+dataset + '/lora/'
    if os.path.exists(out_file):
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    else:
        os.makedirs('output/log/'+dataset + '/lora')
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    
    n_way = args.test_n_way
    n_support = args.n_shot
    n_query = 15

    total_num = 0
    iter_num = args.test_iter_num
    acc_all = []

    image_size = 224
    split = args.split
    loadfile = os.path.join(args.data_path, dataset, split + '.json')
    datamgr = SetDataManager(image_size, n_way, n_support, n_query, n_eposide = iter_num)
    data_loader = datamgr.get_data_loader(loadfile, aug = args.aug,
                                           transform_kind=args.transform_kind)

    if dataset == "CropDiseases":
        label_names=["Apple___Apple_scab",
                    "Apple___Black_rot",
                    "Apple___Cedar_apple_rust",
                    "Apple___healthy",
                    "Blueberry___healthy",
                    "Cherry_(including_sour)___Powdery_mildew",
                    "Cherry_(including_sour)___healthy",
                    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
                    "Corn_(maize)___Common_rust_",
                    "Corn_(maize)___Northern_Leaf_Blight",
                    "Corn_(maize)___healthy",
                    "Grape___Black_rot",
                    "Grape___Esca_(Black_Measles)",
                    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
                    "Grape___healthy",
                    "Orange___Haunglongbing_(Citrus_greening)",
                    "Peach___Bacterial_spot",
                    "Peach___healthy",
                    "Pepper,_bell___Bacterial_spot",
                    "Pepper,_bell___healthy",
                    "Potato___Early_blight",
                    "Potato___Late_blight",
                    "Potato___healthy",
                    "Raspberry___healthy",
                    "Soybean___healthy",
                    "Squash___Powdery_mildew",
                    "Strawberry___Leaf_scorch",
                    "Strawberry___healthy",
                    "Tomato___Bacterial_spot",
                    "Tomato___Early_blight",
                    "Tomato___Late_blight",
                    "Tomato___Leaf_Mold",
                    "Tomato___Septoria_leaf_spot",
                    "Tomato___Spider_mites Two-spotted_spider_mite",
                    "Tomato___Target_Spot",
                    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
                    "Tomato___Tomato_mosaic_virus",
                    "Tomato___healthy"]
    elif dataset == "EuroSAT":
        label_names=["Annual Crop Land",
                    "Forest",
                    "Herbaceous Vegetation Land",
                    "Highway or Road",
                    "Industrial Buildings",
                    "Pasture Land",
                    "Permanent Crop Land",
                    "Residential Buildings",
                    "River",
                    "Sea or Lake",]
    elif dataset == "ISIC" or dataset == "ISIC2018":
        label_names=["Melanoma",
                     "Melanocytic Nevus",
                     "Basal Cell Carcinoma",
                     "Actinic Keratosis",
                     "Benign Keratosis",
                     "Dermatofibroma",
                     "Vascular Lesion"]
    elif dataset == "ChestX":
        label_names=["Atelectasis",
                     "Cardiomegaly",
                     "Effusion",
                     "Infiltration",
                     "Mass",
                     "Nodule",
                     "Pneumothorax"]

    # classname_file = args.data_path + "/" + dataset + "/classname.txt"
    # label_names = []
    # for name in open(classname_file):
    #     label_names.append(name)

    for i, (x, y) in enumerate(data_loader):

        idxs = [row[0].item() for row in y]
        batch_classnames = [label_names[idx] for idx in idxs]
        
        model = load_clip_to_cpu(args)
        list_lora_layers = apply_lora(args, model) # 添加lora层
        mark_only_lora_as_trainable(model) # 仅lora参数可训练
        
        total_epoch = args.total_epoch
        # Mini-batch SGD over support set (CLIP-LoRA original uses batch_size=32).
        batch_size = max(1, min(args.mini_batch_size, n_way * n_support))

        params = get_lora_parameters(model)
        optimizer = torch.optim.AdamW(params, lr=args.lr,
                                     betas=(0.9, 0.999),
                                     weight_decay=args.weight_decay)
        # CosineAnnealingLR over total iters (CLIP-LoRA original).
        # Per episode: total_epoch * ceil(support_size / batch_size) steps.
        if args.cosine_lr:
            steps_per_episode = total_epoch * ((n_way * n_support + batch_size - 1) // batch_size)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=steps_per_episode, eta_min=1e-6)
        else:
            scheduler = None
        scaler = torch.cuda.amp.GradScaler() if args.use_amp else None
        model = model.cuda()

        ##### few shot data #####
        n_query = x.size(1) - n_support
        x = x.cuda()
        x_var = Variable(x)

        support_size = n_way * n_support

        # [0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4]
        y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda()
        x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:])
        x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:]) # (25, 3, 224, 224)

        epoch_loss = []
        for epoch in range(total_epoch):
            rand_id = np.random.permutation(support_size)

            for j in range(0, support_size, batch_size):
                optimizer.zero_grad()
                selected_id = torch.from_numpy(rand_id[j: min(j+batch_size, support_size)]).cuda()

                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]

                logits = forward(args, model, batch_classnames, z_batch)
                loss = F.cross_entropy(logits, y_batch)

                epoch_loss.append(loss.cpu().detach().numpy())
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        if args.save_lora:
            save_lora(args, list_lora_layers)
        
        output = evaluate(args, model, batch_classnames, x_b_i.cuda())
        # [0,0,0,....,1,1,1,......4,4,4,...]
        y_query = np.repeat(range(n_way), n_query)
        topk_scores, topk_labels = output.data.topk(1, 1, True, True)
        topk_ind = topk_labels.cpu().numpy()
        
        log_str = dataset + ' iteration %d/%d :'%(i, iter_num)

        top1_correct = np.sum(topk_ind[:,0] == y_query)
        correct_this, count_this = float(top1_correct), len(y_query)
        acc_all.append((correct_this/ count_this *100))
        
        acc_all_np = np.asarray(acc_all)
        log_str = log_str + ' Query Acc = %4.2f, Avg Acc = %4.2f%% +- %4.2f%%' % (
            correct_this / count_this * 100,
            np.mean(acc_all_np),
            1.96 * np.std(acc_all_np) / np.sqrt(len(acc_all_np)))
        log(out, log_str)

        
        if total_num % 100 == 0:
            acc_all_np = np.asarray(acc_all)
            acc_mean = np.mean(acc_all_np)
            acc_std = np.std(acc_all_np)
            print(dataset, '|', total_num, '/', iter_num, ' Acc = %4.2f%% +- %4.2f%%' %(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)))

        total_num = total_num + 1
        ####################

    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    log_str = dataset + ' %d Test Acc = %4.2f%% +- %4.2f%%' %(iter_num,  acc_mean, 1.96* acc_std/np.sqrt(iter_num))
    log(out, log_str)

# --- main ---
if __name__ == '__main__':

    # parse argument
    params = parse_args('test')
    
    seed = params.seed
    print("set seed = %d" % seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print('FineTune! {} shots on {} dataset'.format(params.n_shot, params.dataset))

    if(params.dataset == 'multi'):
        all_dataset = ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']#, 'cub', 'cars', 'places', 'plantae']
        # all_dataset = ['cub', 'cars', 'places', 'plantae']
        for test_dataset in all_dataset:
            params.dataset = test_dataset
            acc = finetune(params, test_dataset)

    else:
        acc = finetune(params, params.dataset)
