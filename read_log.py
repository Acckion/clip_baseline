import os
root = "/home/liuyuhan/fangbohan/cdfsl/clip-cdfsl/output/log"
datasets = ['CropDiseases', 'EuroSAT', 'ISIC', 'ChestX']

for d in datasets:
    dd = os.path.join(root, d, 'coop_lora')
    fs = os.listdir(dd)
    fs.sort()
    fs = fs[-8:]

    for f in fs:
        l = open(os.path.join(dd, f), 'r').readlines()[-1]
        print(d[:4], f.split('/')[-1], l[:-1])
    print('')
