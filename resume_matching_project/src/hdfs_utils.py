"""
hdfs_utils.py
HDFS 文件操作工具函数
功能：目录创建、文件上传/下载、文件查询、存在性校验
"""

import subprocess
import os
from typing import List, Optional, Tuple

from src.config import HDFS_NAMENODE, HDFS_USER, LOGGER


def run_hdfs_command(cmd: List[str]) -> Tuple[bool, str, str]:
    """
    执行 HDFS 命令
    Args:
        cmd: 命令列表，如 ['hdfs', 'dfs', '-ls', '/']
    Returns:
        (success, stdout, stderr)
    """
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False
        )
        success = result.returncode == 0
        if not success:
            LOGGER.error(f"HDFS命令执行失败: {' '.join(cmd)}")
            LOGGER.error(f"错误信息: {result.stderr}")
        return success, result.stdout, result.stderr
    except Exception as e:
        LOGGER.error(f"HDFS命令异常: {e}")
        return False, "", str(e)


def hdfs_exists(path: str) -> bool:
    """
    检查 HDFS 路径是否存在
    Args:
        path: HDFS 路径，如 /user/xxx/file.csv
    Returns:
        是否存在
    """
    cmd = ['hdfs', 'dfs', '-test', '-e', path]
    success, _, _ = run_hdfs_command(cmd)
    return success


def hdfs_is_dir(path: str) -> bool:
    """
    检查 HDFS 路径是否为目录
    Args:
        path: HDFS 路径
    Returns:
        是否为目录
    """
    cmd = ['hdfs', 'dfs', '-test', '-d', path]
    success, _, _ = run_hdfs_command(cmd)
    return success


def hdfs_is_file(path: str) -> bool:
    """
    检查 HDFS 路径是否为文件
    Args:
        path: HDFS 路径
    Returns:
        是否为文件
    """
    cmd = ['hdfs', 'dfs', '-test', '-f', path]
    success, _, _ = run_hdfs_command(cmd)
    return success


def hdfs_mkdir(path: str, parents: bool = True) -> bool:
    """
    创建 HDFS 目录
    Args:
        path: HDFS 路径
        parents: 是否创建父目录
    Returns:
        是否成功
    """
    if hdfs_exists(path) and hdfs_is_dir(path):
        LOGGER.info(f"HDFS目录已存在: {path}")
        return True

    cmd = ['hdfs', 'dfs', '-mkdir']
    if parents:
        cmd.append('-p')
    cmd.append(path)

    success, _, stderr = run_hdfs_command(cmd)
    if success:
        LOGGER.info(f"HDFS目录创建成功: {path}")
    else:
        LOGGER.error(f"HDFS目录创建失败: {path}, {stderr}")
    return success


def hdfs_upload(local_path: str, hdfs_path: str, overwrite: bool = True) -> bool:
    """
    上传本地文件到 HDFS
    Args:
        local_path: 本地文件路径
        hdfs_path: HDFS 目标路径（可包含文件名）
        overwrite: 是否覆盖已存在文件
    Returns:
        是否成功
    """
    if not os.path.exists(local_path):
        LOGGER.error(f"本地文件不存在: {local_path}")
        return False

    cmd = ['hdfs', 'dfs', '-put']
    if overwrite and hdfs_exists(hdfs_path):
        cmd = ['hdfs', 'dfs', '-put', '-f']

    cmd.extend([local_path, hdfs_path])

    success, _, stderr = run_hdfs_command(cmd)
    if success:
        LOGGER.info(f"文件上传成功: {local_path} -> {hdfs_path}")
    else:
        LOGGER.error(f"文件上传失败: {local_path} -> {hdfs_path}, {stderr}")
    return success


def hdfs_download(hdfs_path: str, local_path: str, overwrite: bool = True) -> bool:
    """
    从 HDFS 下载文件到本地
    Args:
        hdfs_path: HDFS 文件路径
        local_path: 本地目标路径
        overwrite: 是否覆盖已存在文件
    Returns:
        是否成功
    """
    if not hdfs_exists(hdfs_path):
        LOGGER.error(f"HDFS文件不存在: {hdfs_path}")
        return False

    if os.path.exists(local_path) and not overwrite:
        LOGGER.warning(f"本地文件已存在且不覆盖: {local_path}")
        return False

    cmd = ['hdfs', 'dfs', '-get']
    if overwrite:
        cmd = ['hdfs', 'dfs', '-get', '-f']

    cmd.extend([hdfs_path, local_path])

    success, _, stderr = run_hdfs_command(cmd)
    if success:
        LOGGER.info(f"文件下载成功: {hdfs_path} -> {local_path}")
    else:
        LOGGER.error(f"文件下载失败: {hdfs_path} -> {local_path}, {stderr}")
    return success


def hdfs_list(path: str) -> List[str]:
    """
    列出 HDFS 路径下的文件和目录
    Args:
        path: HDFS 路径
    Returns:
        文件和目录名称列表
    """
    if not hdfs_exists(path):
        LOGGER.error(f"HDFS路径不存在: {path}")
        return []

    cmd = ['hdfs', 'dfs', '-ls', path]
    success, stdout, stderr = run_hdfs_command(cmd)

    if not success:
        LOGGER.error(f"列出目录失败: {path}, {stderr}")
        return []

    items = []
    for line in stdout.strip().split('\n'):
        if line.startswith('Found') or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 8:
            items.append(parts[-1])

    return items


def hdfs_delete(path: str, recursive: bool = True) -> bool:
    """
    删除 HDFS 文件或目录
    Args:
        path: HDFS 路径
        recursive: 是否递归删除
    Returns:
        是否成功
    """
    if not hdfs_exists(path):
        LOGGER.warning(f"HDFS路径不存在，跳过删除: {path}")
        return True

    cmd = ['hdfs', 'dfs', '-rm']
    if recursive:
        cmd.append('-r')
    cmd.append(path)

    success, _, stderr = run_hdfs_command(cmd)
    if success:
        LOGGER.info(f"HDFS删除成功: {path}")
    else:
        LOGGER.error(f"HDFS删除失败: {path}, {stderr}")
    return success


def hdfs_create_project_dirs() -> bool:
    """
    创建项目所需的 HDFS 目录结构
    目录结构：
    /resume_matching/
    ├── raw_data/      # 原始数据
    └── cleaned_data/  # 清洗后数据
    Returns:
        是否全部成功
    """
    from src.config import HDFS_RAW_PATH, HDFS_CLEANED_PATH

    LOGGER.info("创建 HDFS 项目目录结构...")

    dirs = [
        HDFS_RAW_PATH,
        HDFS_CLEANED_PATH
    ]

    all_success = True
    for d in dirs:
        if not hdfs_mkdir(d):
            all_success = False

    if all_success:
        LOGGER.info(f"HDFS目录结构创建完成: {dirs}")

    return all_success


def hdfs_upload_raw_data() -> bool:
    """
    上传原始数据到 HDFS
    Returns:
        是否全部成功
    """
    from src.config import DATA_DIR, HDFS_RAW_PATH

    LOGGER.info("上传原始数据到 HDFS...")

    local_files = [
        ("resumes.csv", "resumes.csv"),
        ("jobs.csv", "jobs.csv"),
        ("stopwords.txt", "stopwords.txt"),
        ("skill_alias.json", "skill_alias.json")
    ]

    all_success = True
    for local_name, hdfs_name in local_files:
        local_path = os.path.join(DATA_DIR, local_name)
        hdfs_path = f"{HDFS_RAW_PATH}/{hdfs_name}"

        if not hdfs_upload(local_path, hdfs_path, overwrite=True):
            all_success = False

    return all_success


def main():
    """测试 HDFS 工具函数"""
    print("=" * 50)
    print("测试 HDFS 工具函数")
    print("=" * 50)

    # 1. 创建目录
    success = hdfs_create_project_dirs()
    print(f"1. 创建项目目录: {'✅' if success else '❌'}")

    # 2. 上传原始数据
    success = hdfs_upload_raw_data()
    print(f"2. 上传原始数据: {'✅' if success else '❌'}")

    # 3. 列出 HDFS 目录
    from src.config import HDFS_RAW_PATH
    items = hdfs_list(HDFS_RAW_PATH)
    print(f"3. HDFS 目录内容: {items}")

    print("\n✅ HDFS 工具测试完成")


if __name__ == "__main__":
    main()