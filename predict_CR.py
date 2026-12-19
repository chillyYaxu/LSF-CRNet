import os
import glob
import torch
import torch.backends.cudnn as cudnn
import numpy as np
import argparse
import logging
import json
import time
import tifffile as tiff
from datetime import datetime
import torchvision.utils as vutils

# 引入你的模型和数据集
from CR_20261211 import CR_module_1208
from datasets_RS import MyDataset_Pan
from utils_CR import calc_mean_psnr, compute_index, calc_ssim


def setup_logging(output_path):
    log_dir = os.path.join(output_path, "logs")
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"evaluation_{timestamp}.log"
    log_filepath = os.path.join(log_dir, log_filename)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filepath, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__), log_filepath


class EvaluationLogger:
    def __init__(self, output_path):
        self.output_path = output_path
        self.logger, self.log_file = setup_logging(output_path)
        self.results = {
            "metadata": {"total_files": 0, "processed_files": 0},
            "metrics_summary": {},
            "file_details": []
        }

    def log_start(self, args, total_files):
        self.logger.info("=" * 60)
        self.logger.info("开始图像质量与耗时评估")
        self.logger.info("=" * 60)
        self.results["metadata"]["total_files"] = total_files
        self.results["metadata"]["args"] = vars(args)

    def log_file_metrics(self, filename, metrics):
        metrics_str = ", ".join([
            f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
            for k, v in metrics.items()
        ])
        self.logger.info(f"  ✓ {filename} - {metrics_str}")
        self.results["file_details"].append({
            "filename": filename,
            "metrics": metrics
        })

    def log_file_error(self, filename, error):
        self.logger.error(f"  ✗ {filename} - 处理失败: {str(error)}")

    def log_summary(self, summary_metrics, processed_count):
        self.logger.info("=" * 60)
        for metric_name, value in summary_metrics.items():
            if metric_name != "total_files":
                self.logger.info(f"平均 {metric_name.upper()}: {value:.4f}")
        self.logger.info(
            f"成功处理文件数: {processed_count}/{self.results['metadata']['total_files']}"
        )
        self.results["metadata"]["processed_files"] = processed_count
        self.results["metrics_summary"] = summary_metrics


def save_tiff(tensor, path):
    """将 [C, H, W] 的 Tensor 保存为 Tiff"""
    tensor = torch.clamp(tensor, 0.0, 1.0).cpu().numpy()
    tiff.imwrite(path, tensor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--weights-file',
        default=r"/root/autodl-tmp/real_dataset/outputs/NEW_stable/best.pth",
        type=str
    )
    parser.add_argument(
        '--s2-file',
        default=r"/root/autodl-tmp/real_dataset/s2_test",
        type=str
    )
    parser.add_argument(
        '--s1-file',
        default=r"/root/autodl-tmp/real_dataset/s1_test",
        type=str
    )
    parser.add_argument(
        '--cloudyimage-file',
        default=r"/root/autodl-tmp/real_dataset/s2_cloudy_test",
        type=str
    )
    parser.add_argument(
        '--output-path',
        default=r"/root/autodl-tmp/real_dataset/outputs/NEW_stable/inference",
        type=str
    )
    parser.add_argument(
        '--max-files',
        type=int,
        default=None,
        help='最大处理文件数'
    )
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    os.makedirs(os.path.join(args.output_path, "masks"), exist_ok=True)

    eval_logger = EvaluationLogger(args.output_path)
    logger = eval_logger.logger

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    try:
        logger.info("正在加载模型...")

        model = CR_module_1208(
            dim=32,
            spectral_num=4
        ).to(device)

        checkpoint = torch.load(
            args.weights_file,
            map_location=device
        )

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
        else:
            raise TypeError(f"不支持的权重文件格式: {type(checkpoint)}")

        if len(state_dict) > 0 and all(
            key.startswith("module.") for key in state_dict.keys()
        ):
            state_dict = {
                key.replace("module.", "", 1): value
                for key, value in state_dict.items()
            }

        model.load_state_dict(state_dict, strict=True)
        model.eval()

        logger.info(f"模型加载成功，设备: {device}")

        eval_dataset = MyDataset_Pan(
            args.cloudyimage_file,
            args.s1_file,
            args.s2_file
        )

        if args.max_files:
            eval_dataset.pan_files = eval_dataset.pan_files[:args.max_files]
            eval_dataset.input_files = eval_dataset.input_files[:args.max_files]
            eval_dataset.label_files = eval_dataset.label_files[:args.max_files]

        total_files = len(eval_dataset)
        eval_logger.log_start(args, total_files)

        total_psnr, total_sam, total_ergas, total_ssim = 0.0, 0.0, 0.0, 0.0
        total_inference_time = 0.0
        processed_count = 0

        for i in range(total_files):
            filename = eval_dataset.pan_files[i]
            logger.info(f"[{i + 1}/{total_files}] 开始处理文件: {filename}")

            try:
                pan_img, input_img, label_img = eval_dataset[i]

                x0 = pan_img.unsqueeze(0).to(device)
                x1 = input_img.unsqueeze(0).to(device)
                label_img = label_img.unsqueeze(0).to(device)

                x0 = torch.nan_to_num(x0, nan=0.0, posinf=1.0, neginf=0.0)
                x1 = torch.nan_to_num(x1, nan=0.0, posinf=1.0, neginf=0.0)
                label_img = torch.nan_to_num(label_img, nan=0.0, posinf=1.0, neginf=0.0)

                if device.type == 'cuda':
                    torch.cuda.synchronize()
                start_time = time.perf_counter()

                with torch.no_grad():
                    outputs, x0_1, cloud_mask = model(
                        x0, x1, return_mask=True
                    )

                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end_time = time.perf_counter()

                inference_time = end_time - start_time
                total_inference_time += inference_time

                outputs = torch.clamp(outputs, 0.0, 1.0)

                # 保存 soft mask 可视化图
                mask = cloud_mask.detach().clamp(0.0, 1.0)
                mask_save_path = os.path.join(
                    args.output_path,
                    "masks",
                    f"mask_{os.path.splitext(filename)[0]}.png"
                )
                vutils.save_image(
                    mask,
                    mask_save_path,
                    normalize=False,
                    padding=0
                )

                # 计算指标
                sam, ergas = compute_index(label_img, outputs)
                psnr = calc_mean_psnr(label_img, outputs)
                ssim = calc_ssim(outputs, label_img)

                if torch.isinf(psnr) or torch.isnan(psnr) or psnr > 60.0:
                    logger.warning(f"⚠️ {filename} PSNR 异常 ({psnr})，已用 40.0 替换")
                    psnr = torch.tensor(40.0).to(outputs.device)

                file_metrics = {
                    "psnr": float(psnr),
                    "ssim": float(ssim),
                    "sam": float(sam),
                    "ergas": float(ergas),
                    "inference_time(s)": float(inference_time)
                }
                eval_logger.log_file_metrics(filename, file_metrics)

                total_psnr += float(psnr)
                total_ssim += float(ssim)
                total_sam += float(sam)
                total_ergas += float(ergas)
                processed_count += 1

                out_save_path = os.path.join(
                    args.output_path,
                    f"pred_{filename}"
                )
                save_tiff(outputs.squeeze(0), out_save_path)

            except Exception as e:
                eval_logger.log_file_error(filename, e)
                continue

        if processed_count > 0:
            avg_inference_time = total_inference_time / processed_count
            summary_metrics = {
                "psnr": total_psnr / processed_count,
                "ssim": total_ssim / processed_count,
                "sam": total_sam / processed_count,
                "ergas": total_ergas / processed_count,
                "avg_inference_time(s)": avg_inference_time,
                "total_files": processed_count
            }
            eval_logger.log_summary(summary_metrics, processed_count)
            logger.info(
                f"======> 模型单张图像平均推理耗时: "
                f"{avg_inference_time * 1000:.2f} ms <======"
            )

    except Exception as e:
        logger.critical(
            f"评估过程中发生严重错误: {str(e)}",
            exc_info=True
        )
        raise


if __name__ == "__main__":
    main()