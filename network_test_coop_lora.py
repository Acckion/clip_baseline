import os
import random
import h5py
import torch
import numpy as np
import torch.nn.functional as F

from methods.metric_base_clip import MetaCLIP

from data.datamgr import SimpleDataManager
import data.feature_loader_clip as feat_loader
#from options.options_source_train_coop_lora import parse_args
from options.options_coop_lora import parse_args

from coop_lora_trainer import load_clip_to_cpu, apply_lora, CustomCLIP



# extract and save image features
def save_features(model, data_loader, featurefile, params):
    f = h5py.File(featurefile, 'w')
    max_count = len(data_loader)*data_loader.batch_size
    # print(max_count)
    all_labels = f.create_dataset('all_labels',(max_count,), dtype='i')
    all_vision_feats=None
    
    ## all label names features
    all_text_feats=None
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        prompts = model.prompt_learner()
        tokenized_prompts = model.tokenized_prompts
        text_feats = model.text_encoder(prompts, tokenized_prompts, params)
    # print(text_feats.size())
    
    if all_text_feats is None:
        all_text_feats = f.create_dataset('all_text_feats', [text_feats.size(0)] + list( text_feats.size()[1:]) , dtype='f')
        all_text_feats[0:text_feats.size(0)] = text_feats.data.cpu().numpy()
    # print(all_text_feats)
    
    count=0
    for i, (x,y) in enumerate(data_loader):
        #if (i % 10) == 0:
        #    print('{:d}/{:d}'.format(i, len(data_loader)))
        x = x.cuda()
        
        ## vision features
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            vision_feats = model.image_encoder(x.type(model.dtype), params)

        if all_vision_feats is None:
            all_vision_feats = f.create_dataset('all_vision_feats', [max_count] + list( vision_feats.size()[1:]) , dtype='f')
        all_vision_feats[count:count+vision_feats.size(0)] = vision_feats.data.cpu().numpy()
        all_labels[count:count+vision_feats.size(0)] = y.cpu().numpy()
        count = count + vision_feats.size(0)
        #exit()
    # print(all_labels)
    # print(all_vision_feats)
    count_var = f.create_dataset('count', (1,), dtype='i')
    count_var[0] = count
    f.close()


# evaluate using features
def feature_evaluation(cl_data_file, labels_feats, model, params = None, n_way = 5, n_support = 5, n_query = 15):
    class_list = cl_data_file.keys() # [0,1,2,...]
    select_class = random.sample(class_list,n_way) #[3,1,0,2,5]
    v_all = []
    t_all = []
    for cl in select_class:
        ## text_feats
        t_all.append(labels_feats[cl])
        
        ## vision_feats [n_way, feat_dim]
        img_feat = cl_data_file[cl]
        perm_ids = np.random.permutation(len(img_feat)).tolist()
        v_all.append( [ np.squeeze( img_feat[perm_ids[i]]) for i in range(n_support+n_query) ] )
        
    v_all = torch.from_numpy(np.array(v_all) )
    t_all = torch.from_numpy(np.array(t_all))
    # print(v_all.size())
    # print(t_all.size())
    # exit()
       

    model.n_query = n_query
    scores  = model.set_forward(v_all, t_all, select_class, params)
    
    pred = scores.data.cpu().numpy().argmax(axis = 1)
    y = np.repeat(range( n_way ), n_query )
    acc = np.mean(pred == y)*100
    '''
    y = torch.tensor(np.repeat(range( n_way ), n_query )).cuda()
    acc = (F.one_hot(scores.max(dim=1)[1], n_way) * F.one_hot(y, n_way)).sum() / y.shape[0] * 100
    '''   
    return acc



def test_single_ckp(params, label_names, remove_featurefile):
    #print('\nStage 1: saving features')
    # dataset
    #print('build dataset')
    image_size = 224
    split = params.split
    loadfile = os.path.join(params.data_path, params.dataset, split + '.json')
    datamgr = SimpleDataManager(image_size, batch_size=params.test_bs)
    data_loader = datamgr.get_data_loader(loadfile, aug = False)

    ## build model
    clip_model = load_clip_to_cpu(params)
    list_lora_layers = apply_lora(params, clip_model) # add lora
    test_model = CustomCLIP(params, label_names, clip_model, params) # add coop
    
    for name, param in test_model.named_parameters():
        param = param.type(torch.float16)
    
    ## load mdoel parameters
    test_model = test_model.cuda()
    train_model_state_dict = torch.load(params.ckp_path)
    test_model_state_dict = test_model.state_dict()
    # for key in train_model_state_dict.keys():
    #     print(key)
    # print("--"*30)
    # for key in test_model_state_dict.keys():
    #     print(key)
    # exit()
    
    number = 0
    for name in train_model_state_dict['state'].keys():
        if name in test_model_state_dict.keys() and "prompt_learner.token_" not in name:# and "lora" not in name and 'prompt_learner.ctx' not in name:
            # prompt_learner.token_prefix and prompt_learner.token_suffix are in checkpoint but are not learnable, the learnable param is prompt_learner.ctx
            number+=1
            test_model_state_dict[name] = train_model_state_dict['state'][name]
    # print(number)
    # exit()
            
    test_model.load_state_dict(test_model_state_dict, strict=True)

    test_model.eval()

    #params.aux_container['cross_w'] = test_model.cross_w
    
    ## save feature file
    featurefile = params.ckp_path.replace('checkpoints','features').replace('tar', 'hdf5')
    dirname = os.path.dirname(featurefile)
    if not os.path.isdir(dirname):
        os.makedirs(dirname)
    save_features(test_model, data_loader, featurefile, params)

    #print('\nStage 2: evaluate')
    acc_all = []
    iter_num = 16000
    few_shot_params = dict(n_way = params.test_n_way , n_support = params.n_shot)
    # model
    #print('  build metric-based model')
    model = MetaCLIP(clip_model, **few_shot_params)

    model = model.cuda()
    model.eval()

    # load feature file
    #print('  load saved feature file')
    cl_data_file, labels_feats = feat_loader.init_loader(featurefile)

    # start evaluate
    #print('  evaluate')
    for i in range(iter_num):
        acc = feature_evaluation(cl_data_file, labels_feats, model, params=params, n_query=15, **few_shot_params)
        acc_all.append(acc)

    # statics
    #print('  get statics')
    
    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    '''
    acc_all = torch.stack(acc_all)
    acc_mean = torch.mean(acc_all)
    acc_std = torch.std(acc_all)
    '''
    #print('  %d test iterations: Acc = %4.2f%% +- %4.2f%%' %(iter_num, acc_mean, 1.96* acc_std/np.sqrt(iter_num)))

    # remove feature files [optional]
    if remove_featurefile:
        os.remove(featurefile)

    return 'Acc = %4.2f%% +- %4.2f%%'%(acc_mean, 1.96* acc_std/np.sqrt(iter_num))



# --- main ---
if __name__ == '__main__':
    # random seed
    #import time
    #bt = time.time()
    seed = 0
    print("set seed = %d" % seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # parse argument
    params = parse_args('test')
    print('Testing! {} shots on {} dataset with ckp:{})'.format(params.n_shot, params.dataset, params.ckp_path))
    remove_featurefile = True

    dataset = params.dataset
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
    elif dataset == "ISIC":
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

    output = test_single_ckp(params, label_names, remove_featurefile)
    print(output)
    #print(time.time() - bt)
    
