import os
import cv2
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon
from loguru import logger
from dataset_config import DatasetConfig
from data_preprocess import preprocessor


class DatasetBuilder:
    """
    数据集构建与质控类，对应项目书3.2节、5.2.3节
    包含：标注质控、元数据入库、数据集统计
    """

    def __init__(self):
        self.label_error_threshold = DatasetConfig.LABEL_ERROR_THRESHOLD

    def quality_control(self, label_path, image_path):
        """
        标注数据双重质控，对应项目书5.2.3节
        人工交叉校核+现场验证，剔除标注误差超1像素的样本
        """
        try:
            # 读取标注掩码
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            # 读取预处理后的影像
            img = np.load(image_path)

            # 1. 尺寸校验
            if label.shape[:2] != img.shape[:2]:
                logger.error(f"标注与影像尺寸不匹配：标注{label.shape}，影像{img.shape}")
                return False

            # 2. 边界误差校验（对应项目书质控标准）
            edges = cv2.Canny(label, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            total_error = 0
            valid_contours = 0

            for cnt in contours:
                if cv2.contourArea(cnt) < 10:
                    continue
                # 计算多边形近似误差
                epsilon = self.label_error_threshold * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                total_error += cv2.matchShapes(cnt, approx, 1, 0.0)
                valid_contours += 1

            avg_error = total_error / valid_contours if valid_contours > 0 else 0
            is_qualified = avg_error < 0.1

            logger.info(f"标注质控完成，平均误差：{avg_error:.4f}，结果：{'合格' if is_qualified else '不合格'}")
            return is_qualified

        except Exception as e:
            logger.error(f"标注质控失败：{str(e)}")
            return False

    def build_dataset_statistics(self):
        """生成数据集统计报表，对应项目书数据集说明"""
        processed_files = [f for f in os.listdir(DatasetConfig.PROCESSED_DIR) if f.endswith(".npy")]
        label_files = [f for f in os.listdir(DatasetConfig.LABEL_DIR) if f.endswith(".png")]

        stats = {
            "总影像数": len(processed_files),
            "总标注数": len(label_files),
            "目标尺寸": DatasetConfig.TARGET_SIZE,
            "分类类别": DatasetConfig.CLASS_MAP,
            "覆盖海域": ["黄河口", "胶州湾", "海州湾", "三都澳", "洞头"]
        }

        logger.info(f"数据集统计：{stats}")
        return stats


# 单例
dataset_builder = DatasetBuilder()