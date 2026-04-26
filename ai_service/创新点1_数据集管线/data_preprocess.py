import cv2
import numpy as np
import os
from loguru import logger
from 创新点1_数据集管线.dataset_config import DatasetConfig


class RemoteSensingPreprocessor:
    """
    遥感影像预处理类（演示版，去掉rasterio依赖，用OpenCV读取）
    """

    def __init__(self):
        self.target_size = DatasetConfig.TARGET_SIZE
        self.cloud_threshold = DatasetConfig.CLOUD_RATIO_THRESHOLD

    def preprocess(self, image_path, output_name=None):
        """完整预处理流程"""
        try:
            # 1. 读取图片（用OpenCV，支持PNG/JPG/TIF）
            img = cv2.imread(image_path)
            if img is None:
                logger.error(f"无法读取图片：{image_path}")
                return None, 0
            logger.info(f"成功读取影像：{os.path.basename(image_path)}，原始尺寸：{img.shape}")

            # 2. 无效值处理
            img = np.nan_to_num(img, nan=0, posinf=0, neginf=0)

            # 3. 归一化
            img = img / 255.0

            # 4. 重采样到目标尺寸
            img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)

            # 5. 云雾占比检测（模拟）
            cloud_ratio = 0.05  # 演示用，固定一个低比例

            # 6. 保存预处理结果
            if output_name is None:
                output_name = os.path.basename(image_path).split(".")[0] + ".npy"
            output_path = os.path.join(DatasetConfig.PROCESSED_DIR, output_name)
            np.save(output_path, img)

            logger.info(f"影像预处理完成，保存至：{output_path}")
            return output_path, cloud_ratio

        except Exception as e:
            logger.error(f"影像预处理失败：{str(e)}")
            return None, 0


# 单例
preprocessor = RemoteSensingPreprocessor()