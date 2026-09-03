import argparse
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import copy
import time
import torchvision
import numpy as np
from torch import Tensor
import torch
from torch import nn
import torch.optim as optim
from datasets_RS import MyDataset_Pan

from CR_20260525 import CR_module_0525
from torch.autograd import Variable

# gpu加速库
import torch.backends.cudnn as cudnn

from torch.utils.data.dataloader import DataLoader

# 进度条
from tqdm import tqdm

#from model_SRCNN import SRCNN

from utils_CR import AverageMeter, calc_psnr, calc_ssim, get_logger

##需要修改的参数
# epoch.pth
# losslog
# psnrlog
# best.pth

'''
python train.py --train-file "path_to_train_file" \
                --eval-file "path_to_eval_file" \
                --outputs-dir "path_to_outputs_file" \
                --scale 3 \
                --lr 1e-4 \
                --batch-size 16 \
                --num-epochs 400 \
                --num-workers 0 \
                --seed 123  
'''
if __name__ == '__main__':

    #对读取的图片采取的处理方法，详情自行搜索transforms的用法
    #transforms_imag=torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

    # 初始参数设定
    parser = argparse.ArgumentParser()   # argparse是python用于解析命令行参数和选项的标准模块
    parser.add_argument('--base-file', type=str, default="")  # base path
    parser.add_argument('--train-file', type=str, default="")  # 训练 文件目录
    parser.add_argument('--trainlabel-root', type=str, default="")  # 训练标签 文件目录
    parser.add_argument('--eval-file', type=str, default="")  # 测试 文件目录
    parser.add_argument('--evallabel-root', type=str, default="")  # 测试 文件目录
    parser.add_argument('--outputs-dir', type=str, default="")   #模型 .pth保存目录
    parser.add_argument('--lr', type=float, default=0.00001)   #学习率
    parser.add_argument('--batch-size', type=int, default=1) # 一次处理的图片大小
    parser.add_argument('--num-workers', type=int, default=0)  # 线程数
    parser.add_argument('--nums-epochs', type=int, default=400)  #训练次数
    parser.add_argument('--seed', type=int, default=123) # 随机种子
    parser.add_argument("--patience", type=int, default=20, help="how long to wait after last time validation loss improved.")
    args = parser.parse_args()
    #输入与标签图片所在的目录
    args.base_file = r'D:\simulation_CR'
    args.train_file=os.path.join(args.base_file,r'256_JL_simu_clouds_train')
    args.train_s1=os.path.join(args.base_file,r'256_S1_train')
    args.trainlabel_root=os.path.join(args.base_file,r'256_JL_reference_train')
    args.eval_file=os.path.join(args.base_file,r'256_JL_simu_clouds_val')
    args.eval_s1=os.path.join(args.base_file,r'256_S1_val')
    args.evallabel_root=os.path.join(args.base_file,r'256_JL_reference_val')
    args.outputs_dir=os.path.join(args.base_file,r'outputs')
    args.batch_size=1    #其大小影响BatchNorm2d
    args.num_epochs=400

    # 输出放入固定文件夹里
    args.outputs_dir = os.path.join(args.outputs_dir, r'NEW')
    # 没有该文件夹就新建一个文件夹
    if not os.path.exists(args.outputs_dir):
        os.makedirs(args.outputs_dir)

    # benckmark模式，加速计算，但寻找最优配置，计算的前馈结果会有差异
    cudnn.benchmark = True
    cudnn.enabled = True

    # gpu或者cpu模式，取决于当前cpu是否可用
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = CR_module_0525(dim=32,  spectral_num=3).to(device)

    # setup optimizer
    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.00001)
    criterion_FFT = torch.nn.MSELoss().to(device)

    # 每次程序运行生成的随机数固定
    torch.manual_seed(args.seed)
    start_time=time.time()

    # 预处理训练集
    train_dataset=MyDataset_Pan(args.train_file,args.train_s1, args.trainlabel_root)
    train_dataloader = DataLoader(
        # 数据
        dataset=train_dataset,
        # 分块
        batch_size=args.batch_size,
        # 数据集数据洗牌,打乱后取batch
        shuffle=True,
        # 工作进程，像是虚拟存储器中的页表机制
        num_workers=args.num_workers,
        # 锁页内存，不换出内存，生成的Tensor数据是属于内存中的锁页内存区
        pin_memory=True,
        # 不取余，丢弃不足batchSize大小的图像
        drop_last=True)
    # 预处理验证集
    eval_dataset = MyDataset_Pan(args.eval_file,args.eval_s1, args.evallabel_root)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=args.batch_size)


# 拷贝权重
    best_model = copy.deepcopy(model)
    best_epoch = 0
    best_ssim = 0.
    best_psnr = 0.
    counter = 0.0

    logger = get_logger(os.path.join(args.outputs_dir, 'logger_description.log'))
    logger.info('start training!')

    # 画图用
    lossLog = []
    psnrLog = []
    # 模型训练入口
    

    start_time = time.time()
    # main
    for epoch in range(1, args.nums_epochs + 1):
        model.train()
        epoch_losses = AverageMeter()
        
        with tqdm(total=(len(train_dataset) - len(train_dataset) % args.batch_size)) as t:
            t.set_description('epoch:{}/{}'.format(epoch, args.num_epochs))
            
            for i, data in enumerate(train_dataloader):
                inputs, inputs_s1, labels = data
                inputs = inputs.to(device)
                inputs = torch.nan_to_num(inputs, nan=0.0, posinf=1.0, neginf=0.0)
                inputs_s1 = inputs_s1.to(device)
                inputs_s1 = torch.nan_to_num(inputs_s1, nan=0.0, posinf=1.0, neginf=0.0)
                labels = labels.to(device)
                
                opt.zero_grad()
                outputs = model(inputs, inputs_s1)
                
                # 检查输出值
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    print(f"Epoch {epoch}, Batch {i}: Output has NaN or Inf!")
                    print(f"Output range: [{outputs.min():.4f}, {outputs.max():.4f}]")
                    continue
                
                loss_m = criterion_FFT(outputs, labels)
                
                # 检查损失值
                if torch.isnan(loss_m) or torch.isinf(loss_m):
                    print(f"Epoch {epoch}, Batch {i}: Loss is NaN or Inf!")
                    print(f"Loss value: {loss_m.item()}")
                    
                    # 检查模型参数
                    for name, param in model.named_parameters():
                        if torch.isnan(param).any() or torch.isinf(param).any():
                            print(f"Parameter {name} has NaN/Inf")
                    
                    # 跳过这个batch
                    opt.zero_grad()
                    continue
                
                loss_m.backward()
                
                # 检查梯度
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                
                if total_norm > 100:
                    print(f"Epoch {epoch}, Batch {i}: Gradient too large: {total_norm:.4f}")
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                opt.step()
                
                epoch_losses.update(loss_m.item(), len(inputs))
                t.set_postfix(loss='{:.6f}'.format(epoch_losses.avg))
                t.update(len(inputs))


        # 记录lossLog 方面画图
        lossLog.append(np.array(epoch_losses.avg))
        # 可以在前面加上路径
        np.savetxt("mapping_lossLog.txt", lossLog)
        print('train loss: {:.6f}'.format(epoch_losses.avg))

        # save trained parameters
        #torch.save(model.state_dict(), os.path.join(args.outputs_dir, 'mapping_epoch_{}.pth'.format(epoch)))
        # save whole models
        torch.save(model,os.path.join(args.outputs_dir, 'epoch_{}.pth'.format(epoch)))

  
        # 是否更新当前最好参数
        
        model.eval()
        epoch_psnr = AverageMeter()
        epoch_ssim = AverageMeter()
        with torch.no_grad():
            for data in eval_dataloader:
                inputs, inputs_s1, labels = data
                inputs = inputs.to(device)
                inputs = torch.nan_to_num(inputs, nan=0.0, posinf=1.0, neginf=0.0)
                inputs_s1 = inputs_s1.to(device)
                inputs_s1 = torch.nan_to_num(inputs_s1, nan=0.0, posinf=1.0, neginf=0.0)
                labels = labels.to(device)
                outputs = model(inputs,inputs_s1)
                # 获得损失
                loss_m = criterion_FFT(outputs,labels)
                epoch_ssim.update(calc_ssim(outputs, labels), len(inputs))
                
                epoch_psnr.update(calc_psnr(outputs, labels), len(inputs))


        print('eval ssim: {:.6f}'.format(epoch_ssim.avg))

        print('eval psnr: {:.6f}'.format(epoch_psnr.avg))

        # 记录psnr
        psnrLog.append(Tensor.cpu(epoch_ssim.avg))
        np.savetxt('mapping_psnrLog.txt', psnrLog)
        
        # 找到更好的权重参数，更新
        if epoch_psnr.avg > best_psnr:
            best_epoch = epoch
            best_psnr = epoch_psnr.avg
            #best_weights = copy.deepcopy(model.state_dict())
            best_model = copy.deepcopy(model)
            counter = 0.0
        else:
            counter = counter + 1
            print("{0} out of {1}".format(counter,args.patience))
            if counter > args.patience:
                print("early stopping!")
                break


      

        logger.info('Epoch:[{}/{}]\t train loss = {:.6f}\t eval ssim = {:.6f}\t eval psnr = {:.6f}\t'.format(epoch,args.num_epochs,epoch_losses.avg,epoch_ssim.avg,epoch_psnr.avg))
        
        print('best epoch: {}, psnr: {:.6f}'.format(best_epoch, best_psnr))

        #torch.save(best_weights, os.path.join(args.outputs_dir, 'mapping_best.pth'))
        torch.save(best_model,os.path.join(args.outputs_dir, 'best.pth'))     
    logger.info('finish!')