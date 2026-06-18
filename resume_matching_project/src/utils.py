#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
utils.py
通用工具函数模块
功能：
1. 文件读写（JSON、CSV、Pickle）
2. 目录创建
3. 日志记录（已由 config.py 提供）
4. 数据加载通用函数
5. 其他辅助函数
"""

import os
import json
import pickle
import pandas as pd
from typing import Any, Dict, List, Optional, Union
from src.config import LOGGER, OUTPUT_DIR, DATA_DIR


# ==================== 目录管理 ====================

def ensure_dir(dir_path: str) -> bool:
    """
    确保目录存在，不存在则创建
    Args:
        dir_path: 目录路径
    Returns:
        是否成功
    """
    try:
        os.makedirs(dir_path, exist_ok=True)
        return True
    except Exception as e:
        LOGGER.error(f"创建目录失败: {dir_path}, 错误: {e}")
        return False


def ensure_dirs(dir_paths: List[str]) -> bool:
    """
    批量创建目录
    Args:
        dir_paths: 目录路径列表
    Returns:
        是否全部成功
    """
    success = True
    for dir_path in dir_paths:
        if not ensure_dir(dir_path):
            success = False
    return success


def get_output_subdir(subdir_name: str) -> str:
    """
    获取输出子目录路径，不存在则创建
    Args:
        subdir_name: 子目录名称（如 'cleaned', 'features', 'scores'）
    Returns:
        子目录完整路径
    """
    subdir_path = os.path.join(OUTPUT_DIR, subdir_name)
    ensure_dir(subdir_path)
    return subdir_path


# ==================== 文件读写 ====================

def save_csv(df: pd.DataFrame, file_path: str, index: bool = False) -> bool:
    """
    保存 DataFrame 为 CSV 文件
    Args:
        df: 要保存的 DataFrame
        file_path: 保存路径
        index: 是否保存索引
    Returns:
        是否成功
    """
    try:
        ensure_dir(os.path.dirname(file_path))
        df.to_csv(file_path, index=index, encoding="utf-8-sig")
        LOGGER.info(f"CSV 保存成功: {file_path} ({len(df)} 条记录)")
        return True
    except Exception as e:
        LOGGER.error(f"CSV 保存失败: {file_path}, 错误: {e}")
        return False


def load_csv(file_path: str) -> Optional[pd.DataFrame]:
    """
    加载 CSV 文件
    Args:
        file_path: 文件路径
    Returns:
        DataFrame 或 None
    """
    try:
        if not os.path.exists(file_path):
            LOGGER.error(f"文件不存在: {file_path}")
            return None
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        LOGGER.info(f"CSV 加载成功: {file_path} ({len(df)} 条记录)")
        return df
    except Exception as e:
        LOGGER.error(f"CSV 加载失败: {file_path}, 错误: {e}")
        return None


def save_json(data: Any, file_path: str, indent: int = 2) -> bool:
    """
    保存数据为 JSON 文件
    Args:
        data: 要保存的数据
        file_path: 保存路径
        indent: 缩进空格数
    Returns:
        是否成功
    """
    try:
        ensure_dir(os.path.dirname(file_path))
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
        LOGGER.info(f"JSON 保存成功: {file_path}")
        return True
    except Exception as e:
        LOGGER.error(f"JSON 保存失败: {file_path}, 错误: {e}")
        return False


def load_json(file_path: str) -> Optional[Any]:
    """
    加载 JSON 文件
    Args:
        file_path: 文件路径
    Returns:
        JSON 数据或 None
    """
    try:
        if not os.path.exists(file_path):
            LOGGER.error(f"文件不存在: {file_path}")
            return None
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        LOGGER.info(f"JSON 加载成功: {file_path}")
        return data
    except Exception as e:
        LOGGER.error(f"JSON 加载失败: {file_path}, 错误: {e}")
        return None


def save_pickle(data: Any, file_path: str) -> bool:
    """
    保存数据为 Pickle 文件
    Args:
        data: 要保存的数据
        file_path: 保存路径
    Returns:
        是否成功
    """
    try:
        ensure_dir(os.path.dirname(file_path))
        with open(file_path, "wb") as f:
            pickle.dump(data, f)
        LOGGER.info(f"Pickle 保存成功: {file_path}")
        return True
    except Exception as e:
        LOGGER.error(f"Pickle 保存失败: {file_path}, 错误: {e}")
        return False


def load_pickle(file_path: str) -> Optional[Any]:
    """
    加载 Pickle 文件
    Args:
        file_path: 文件路径
    Returns:
        数据或 None
    """
    try:
        if not os.path.exists(file_path):
            LOGGER.error(f"文件不存在: {file_path}")
            return None
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        LOGGER.info(f"Pickle 加载成功: {file_path}")
        return data
    except Exception as e:
        LOGGER.error(f"Pickle 加载失败: {file_path}, 错误: {e}")
        return None


def save_text(text: str, file_path: str) -> bool:
    """
    保存文本文件
    Args:
        text: 文本内容
        file_path: 保存路径
    Returns:
        是否成功
    """
    try:
        ensure_dir(os.path.dirname(file_path))
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)
        LOGGER.info(f"文本保存成功: {file_path}")
        return True
    except Exception as e:
        LOGGER.error(f"文本保存失败: {file_path}, 错误: {e}")
        return False


def load_text(file_path: str) -> Optional[str]:
    """
    加载文本文件
    Args:
        file_path: 文件路径
    Returns:
        文本内容或 None
    """
    try:
        if not os.path.exists(file_path):
            LOGGER.error(f"文件不存在: {file_path}")
            return None
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        LOGGER.info(f"文本加载成功: {file_path}")
        return text
    except Exception as e:
        LOGGER.error(f"文本加载失败: {file_path}, 错误: {e}")
        return None


# ==================== 数据验证 ====================

def validate_file_exists(file_path: str) -> bool:
    """
    检查文件是否存在
    Args:
        file_path: 文件路径
    Returns:
        是否存在
    """
    exists = os.path.exists(file_path)
    if not exists:
        LOGGER.warning(f"文件不存在: {file_path}")
    return exists


def validate_files_exist(file_paths: List[str]) -> bool:
    """
    批量检查文件是否存在
    Args:
        file_paths: 文件路径列表
    Returns:
        是否全部存在
    """
    all_exist = True
    for file_path in file_paths:
        if not validate_file_exists(file_path):
            all_exist = False
    return all_exist


# ==================== 数据转换 ====================

def safe_int_conversion(value: Any, default: int = 0) -> int:
    """
    安全转换为整数
    Args:
        value: 待转换的值
        default: 转换失败时的默认值
    Returns:
        转换后的整数
    """
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


def safe_float_conversion(value: Any, default: float = 0.0) -> float:
    """
    安全转换为浮点数
    Args:
        value: 待转换的值
        default: 转换失败时的默认值
    Returns:
        转换后的浮点数
    """
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def normalize_score(score: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """
    将分数归一化到 0-100 区间
    Args:
        score: 原始分数
        min_val: 原始最小值
        max_val: 原始最大值
    Returns:
        归一化后的分数 (0-100)
    """
    if max_val == min_val:
        return 50.0

    # 归一化到 [0, 1]
    normalized = (score - min_val) / (max_val - min_val)
    # 限制范围并转换为 0-100
    result = max(0.0, min(1.0, normalized)) * 100
    return round(result, 2)


# ==================== 字符串处理 ====================

def split_and_clean(text: str, delimiter: str = ";") -> List[str]:
    """
    按分隔符拆分字符串并清理空白
    Args:
        text: 原始字符串
        delimiter: 分隔符
    Returns:
        清理后的列表
    """
    if not text or pd.isna(text):
        return []
    return [item.strip() for item in str(text).split(delimiter) if item.strip()]


def join_list(items: List[str], delimiter: str = ";") -> str:
    """
    将列表连接为字符串
    Args:
        items: 字符串列表
        delimiter: 分隔符
    Returns:
        连接后的字符串
    """
    if not items:
        return ""
    return delimiter.join([str(item).strip() for item in items if str(item).strip()])


# ==================== 进度显示 ====================

def print_progress(current: int, total: int, prefix: str = "", suffix: str = "") -> None:
    """
    打印进度条
    Args:
        current: 当前进度
        total: 总数
        prefix: 前缀文字
        suffix: 后缀文字
    """
    if total == 0:
        return

    percentage = (current / total) * 100
    bar_length = 50
    filled_length = int(bar_length * current // total)
    bar = "█" * filled_length + "░" * (bar_length - filled_length)

    print(f"\r{prefix} |{bar}| {percentage:.1f}% {suffix}", end="")

    if current == total:
        print()


# ==================== 数据统计 ====================

def get_data_summary(df: pd.DataFrame, name: str = "DataFrame") -> Dict[str, Any]:
    """
    获取数据框的统计信息
    Args:
        df: 数据框
        name: 数据名称
    Returns:
        统计信息字典
    """
    summary = {
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "null_counts": df.isnull().sum().to_dict(),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024
    }

    LOGGER.info(f"数据统计 - {name}: {summary['rows']} 行 x {summary['columns']} 列, "
                f"内存: {summary['memory_usage_mb']:.2f} MB")

    return summary


# ==================== 主函数（用于测试） ====================

def main():
    """测试工具函数"""
    print("=" * 50)
    print("测试 utils.py 工具函数")
    print("=" * 50)

    # 测试目录创建
    test_dir = os.path.join(OUTPUT_DIR, "test_utils")
    result = ensure_dir(test_dir)
    print(f"1. 创建目录 {test_dir}: {'✅' if result else '❌'}")

    # 测试数据保存/加载
    test_data = {"name": "测试", "value": 100}
    test_json_path = os.path.join(test_dir, "test.json")
    save_json(test_data, test_json_path)
    loaded_data = load_json(test_json_path)
    print(f"2. JSON 保存/加载: {'✅' if loaded_data == test_data else '❌'}")

    # 测试列表处理
    test_str = "Python; SQL; Pandas; NumPy"
    result_list = split_and_clean(test_str)
    print(f"3. 字符串拆分: {test_str} -> {result_list}")

    # 测试分数归一化
    score = normalize_score(0.75, 0, 1)
    print(f"4. 分数归一化 (0.75 -> 0-100): {score}")

    print("\n✅ utils.py 工具函数测试完成")


if __name__ == "__main__":
    main()