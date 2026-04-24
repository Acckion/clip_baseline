import subprocess as cmd
import sys
from multiprocessing import Process
import time

#time.sleep(8 * 3600)
process_per_gpu = 1

#cmd_reg = "python network_train_coop_lora.py -name source_train_coop=lr2e-5_txtFeat=DiriBlock%sTo11_normed_alphaLearnFromSoftplusAs0.01_lr%s_again -train_aug -lora_lr 2e-6 -coop_lr 2e-5 -aux_param %s -base_lr %s"
#cmd_reg = "python network_train_coop_lora.py -name source_train_coop=lr2e-5_txtFeat=AvgBlock%sTo11_normed -train_aug -lora_lr 2e-6 -coop_lr 2e-5 -aux_param %s"
#cmd_reg = "python network_train_coop_lora.py -name source_train_coop=lr2e-5_txtFeat=DiriBlock3To11+randnxalphasx%s_normed_alphaLearnFromSoftplusAs0.01_lr%s -train_aug -lora_lr 2e-6 -coop_lr 2e-5 -aux_param %s -base_lr %s"
#cmd_reg = "python network_train_coop_lora.py -name source_train_coop=lr2e-5_txtFeat=block%s_imgFeat=block%s -train_aug -lora_lr 2e-6 -coop_lr 2e-5 -aux_param %s -aux_param2 %s"
cmd_reg = "python network_train_coop_lora.py -name source_train_trainCtx_coop=lr2e-5_txtAsVisualPromptInBlockAfterEq%s_lr1e-3 -train_aug -base_lr 1e-3 -coop_lr 2e-5 -aux_param %s"

params = [6, 7, 8, 9, 10, 11]
#params = ['1e-1', '1e-2', '1e-3', '1e-4', '1e-5', '1e-6']
mid_params = None
mid2_params = None
#end_params = ['1e-4', '1e-5', '1e-6']
#end_params = [8, 7, 6, 5, 4, 3, 2, 1, 0]
end_params = None

cmd_strs = []
if end_params is not None:
    for p in params:
        if mid_params is not None:
            for mp in mid_params:
                #for mp2 in mid2_params:
                for ep in end_params:
                    if mp == 0.5 and p == 0.5:
                        continue
                    #cmd_str = cmd_reg%(str(p), str(mp), str(mp2), str(ep), str(p), str(mp), str(mp2), str(ep))
                    cmd_str = cmd_reg%(str(p), str(mp), str(ep), str(p), str(mp), str(ep))
                    cmd_strs.append(cmd_str)

        else:
            for ep in end_params:
                if ep == 0.0 and p == 0.0:
                    continue
                cmd_str = cmd_reg%(str(p), str(ep), str(p), str(ep))
                #cmd_str = cmd_reg%(str(p), '{:.1f}'.format(ep + p), str(p), '{:.1f}'.format(ep + p))
                #cmd_str = cmd_reg%(str(p+30), str(p), str(ep), str(ep))
                cmd_strs.append(cmd_str)
            #for a in params_a:
            #    for b in params_b:
            #        cmd_str = cmd_reg%(str(a), str(b), str(ep), str(ep))
            #        cmd_strs.append(cmd_str)
else:
    for p in params:
        cmd_str = cmd_reg%(str(p), str(p))
        #cmd_str = cmd_reg%(str(p), str(p), str(p), str(p))
        #cmd_str = cmd_reg%(str(p), str(p/2), str(p), str(p/2))
        cmd_strs.append(cmd_str)

def process_run(cmd_strs, gpu_id):
    for cmd_str in cmd_strs:
        start_time = time.time()
        #cmd_str += ' -gpu %d'%gpu_id
        cmd_str = 'CUDA_VISIBLE_DEVICES=%d '%gpu_id + cmd_str
        print('executing "%s" ...'%(cmd_str))
        cmd.getoutput(cmd_str)
        #time.sleep(5)
        print('"%s" ended, time: %s'%(cmd_str, str(time.time() - start_time)))

gpus = [int(gpu_id) for gpu_id in sys.argv[1].split(',')]
total_gpus = []
for i in range(process_per_gpu):
    total_gpus += gpus
gpus = total_gpus

sub_cmd_strs = []
for i in range(len(gpus)):
    sub_cmd_strs.append([])

for i,cmd_str in enumerate(cmd_strs):
    sub_cmd_strs[i%len(gpus)].append(cmd_str)

for i,gpu in enumerate(gpus):
    p = Process(target=process_run, args=(sub_cmd_strs[i], gpu, ))
    p.start()
