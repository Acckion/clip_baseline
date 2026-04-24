import os
import random
import numpy as np
import torch
import torch.optim


from data.datamgr import SimpleDataManager
from options.options_source_train_coop_lora import parse_args

import time
import torch.nn


from find_name import return_label_names
from find_name_novel import return_novel_label_names
import torch.nn.functional as F
from coop_lora_trainer import load_clip_to_cpu, apply_lora, CustomCLIP

def log(out, log_str):
    out.write(log_str + '\n')
    out.flush()
    print(log_str)
    
def train_loop(epoch, params, model, train_loader, lora_optimizer, coop_optimizer, other_optimizer, total_it):
        
        print_freq = len(train_loader) // 10
        avg_loss=0
        
        for i, (x,y) in enumerate(train_loader):  # batch
            x = x.cuda()
            y = y.cuda()
            lora_optimizer.zero_grad()
            coop_optimizer.zero_grad()
            #other_optimizer.zero_grad()

            #if i == 0:
            #    torch.nn.init.constant_(model.text_encoder.alphas, -4.6)
            
            logits = model(x, y, params) # [b, num_class]

            #margin = F.one_hot(y, logits.shape[1]).half().cuda() * params.aux_param
            #logits = logits - margin

            loss = F.cross_entropy(logits, y)

            loss.backward()
            #print(model.cross_w.grad); exit()
            lora_optimizer.step()
            coop_optimizer.step()
            #other_optimizer.step()

            avg_loss = avg_loss+loss.item()#data[0]

            #if (i + 1) % print_freq==0:
            #    print('Epoch {:d} | Batch {:d}/{:d} | Loss {:f}'.format(epoch, i + 1, len(train_loader), avg_loss/float(i+1)))
            #if (total_it + 1) % 10 == 0:
            #    self.tf_writer.add_scalar('loss', loss.item(), total_it + 1)
            total_it += 1

        return total_it
    
def test_loop(self, params):
        
        import network_test_coop_lora as network_test_coop_lora
        params.ckp_path = params.checkpoint_dir + '/last_model.tar'
        train_dataset = params.dataset
        acc_dict = {}
        novel_accs = []
        for d in params.eval_datasets:
            if d == 'ave':
                continue

            params.dataset = d
            # print(params.dataset)
            
            if params.dataset == "CropDiseases":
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
            elif params.dataset == "EuroSAT":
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
            elif params.dataset == "ISIC":
                label_names=["Melanoma",
                            "Melanocytic Nevus",
                            "Basal Cell Carcinoma",
                            "Actinic Keratosis",
                            "Benign Keratosis",
                            "Dermatofibroma",
                            "Vascular Lesion"]
            elif params.dataset == "ChestX":
                label_names=["Atelectasis",
                            "Cardiomegaly",
                            "Effusion",
                            "Infiltration",
                            "Mass",
                            "Nodule",
                            "Pneumothorax"]
            elif params.dataset == "miniImagenet":
                label_names=return_novel_label_names()
                # print(label_names)
                # exit()
            
            output = network_test_coop_lora.test_single_ckp(params, label_names, True)
            acc = float(output.split('Acc = ')[-1].split('%')[0])
            acc_dict[d] = acc

            if d != 'miniImagenet':
                novel_accs.append(acc)


        acc_dict['ave'] = sum(novel_accs) / len(novel_accs)

        params.dataset = train_dataset
        
        return acc_dict

def train(base_loader, val_loader, model, start_epoch, stop_epoch, params, out, labeled_target_loader=None):
    
    for name, param in model.named_parameters():
            # param = param.to(torch.float32)
        param = param.type(torch.float16)
        # param.requires_grad_(True)
    for name, param in model.named_parameters():
        '''
        if "prompt_learner" not in name and "lora" not in name:# and "alphas" not in name and "txt2visual_proj" not in name and "vpt" not in name:
            # prompt_learner.ctx is learnable
            param.requires_grad_(False)
        '''
        if "prompt_learner" in name:# or "txt2visual_proj" in name:# or ('image' in name and 'lora' in name):
            # prompt_learner.ctx is learnable
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)
        
    # lora_params = get_lora_parameters(model)
    coop_params=[]
    lora_params=[]
    other_params=[]
    for name, param in model.named_parameters():
        if "lora" in name:
            lora_params.append(param)
        elif "prompt_learner" in name:
            coop_params.append(param)
        else:
            other_params.append(param)

    lora_optimizer = torch.optim.AdamW(
                                    lora_params, lr=params.lora_lr,
                                    )          
    coop_optimizer = torch.optim.SGD(
            coop_params,lr=params.coop_lr,momentum=0.9,weight_decay=5e-4
        )
    other_optimizer = torch.optim.SGD(
            other_params,lr=params.base_lr,momentum=0.9,weight_decay=5e-4
        )
    model = model.cuda()

    if not os.path.isdir(params.checkpoint_dir):
        os.makedirs(params.checkpoint_dir)

    # for validation
    max_acc = {}
    params.eval_datasets.append('ave')
    for key in params.eval_datasets:
        max_acc[key] = -9999.0
    total_it = 0

    # start
    earliest_time = time.time()
    for epoch in range(start_epoch, stop_epoch):
        
        #outfile = os.path.join('/home/yxz/cdfsl/clip-cdfsl/zero-shot_model.tar')
        #torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile); exit()
        
        start_time = time.time()
        
        model.train()
        total_it = train_loop(epoch, params, model, base_loader,  lora_optimizer, coop_optimizer, other_optimizer, total_it) #model are called by reference, no need to return
        model.eval()

        outfile_epoch = os.path.join(params.checkpoint_dir, '{:d}.tar'.format(epoch))
        #torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile_epoch)

        outfile = os.path.join(params.checkpoint_dir, 'last_model.tar')
        torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)       

        log_str = 'epoch: %d, '%epoch

        if ((epoch + 1) % params.eval_freq==0) or (epoch==stop_epoch-1):
            acc = test_loop(val_loader, params)
            for key in params.eval_datasets:
                if acc[key] > max_acc[key]:
                    max_acc[key] = acc[key]
                    outfile = os.path.join(params.checkpoint_dir, 'best_%s_model.tar'%key)
                    torch.save({'epoch': epoch, 'state': model.state_dict()}, outfile)

                log_str = log_str + '%s: '%key[:4] + '{:.2f}, '.format(acc[key])

            log_str = log_str[:-2] + ' | max acc: '
            for key in params.eval_datasets:
                log_str = log_str + '%s: '%key[:4] + '{:.2f}, '.format(max_acc[key])
        
        log(out, log_str[:-2]) # the last two characters is a comma and a space
        #exit()

        if ((epoch + 1) % params.save_freq==0):# or (epoch==stop_epoch-1):
            outfile = os.path.join(params.checkpoint_dir, '{:d}.tar'.format(epoch))
            torch.save({'epoch':epoch, 'state':model.state_dict()}, outfile)
        
        # scheduler.step()
        print('This epoch takes %d seconds' % (time.time() - start_time), 'still need around %.2f mins' % ((time.time() - start_time) * (stop_epoch - epoch) / 60))

    total_time = (time.time() - earliest_time) / 60
    print('Total time used %.2f mins' % total_time)

    return model


# --- main function ---
if __name__=='__main__':
    # output and tensorboard dir
    params = parse_args('train')
    params.tf_dir = '%s/log/%s'%(params.save_dir, params.name)
    params.checkpoint_dir = '%s/checkpoints/%s'%(params.save_dir, params.name)
    if not os.path.isdir(params.checkpoint_dir):
        os.makedirs(params.checkpoint_dir)

    out = open(params.checkpoint_dir + '/log.txt', 'a')


    # set random seed
    seed = 0
    log(out, "set seed = %d" % seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


    log(out, '--- baseline training: {} ---\n'.format(params.name))
    log(out, str(params))


    # dataloader
    log(out, '\n--- prepare source dataloader ---')
    source_base_file = os.path.join(params.data_path, 'miniImagenet', 'base.json')
    source_val_file = os.path.join(params.data_path, 'miniImagenet', 'val.json')

    # model
    log(out, '\n--- build model ---')
    image_size = 224
    
    log(out, '  pre-training the model using only the miniImagenet source data')
    base_datamgr = SimpleDataManager(image_size, batch_size=params.train_base_bs)
    base_loader = base_datamgr.get_data_loader(source_base_file, aug=params.train_aug)
    val_datamgr = SimpleDataManager(image_size, batch_size=64)
    val_loader = val_datamgr.get_data_loader(source_val_file, aug=False)
    
    train_label_names=return_label_names()
    # print(train_label_names)
    # exit()
        
    # build model
    clip_model = load_clip_to_cpu(params)
    list_lora_layers = apply_lora(params, clip_model)  # add lora
    model = CustomCLIP(params, train_label_names, clip_model, params) # add coop

    model = model.cuda()

    # load model
    start_epoch = params.start_epoch
    stop_epoch = params.stop_epoch
    
    # training
    log(out, '\n--- start the training ---')
    model = train(base_loader, val_loader, model, start_epoch, stop_epoch, params, out)
