# -*- coding: utf-8 -*-
"""
OCR 图像文字识别模块
===================
功能：使用 PaddleOCR 对图像文件进行批量文字识别，并将识别结果保存为文本文件
核心流程：遍历目录 -> 识别图像 -> 过滤低分结果 -> 保存文本
"""

import os
import logging

# 设置 OpenMP 线程数为 1，避免多线程冲突，提高 OCR 稳定性
os.environ['OMP_NUM_THREADS'] = '1'

from paddleocr import PaddleOCR


def ocr_img(img_path, threshold=0.5):
    """
    对单张图像进行 OCR 文字识别

    参数:
        img_path (str): 图像文件的完整路径
        threshold (float): 置信度阈值，低于此分数的识别结果将被过滤 (默认 0.5)

    处理流程:
        1. 初始化 PaddleOCR 模型 (中文，PP-OCRv5 版本)
        2. 执行图像识别，获取文本和置信度分数
        3. 过滤低置信度的识别结果
        4. 将有效识别结果保存到同名 TXT 文件中

    输出文件:
        与图像同名的 _OCR.txt 文件，例如：image_OCR.txt

    异常处理:
        - 无识别文本时抛出 ValueError
        - 无置信度分数时抛出 ValueError
        - 所有结果都被过滤时抛出 ValueError
        - 其他异常记录到日志
    """
    # 构建输出文件路径：与图像同目录，文件名添加_OCR 后缀
    output_path = os.path.join(
        os.path.dirname(img_path),
        f"{os.path.splitext(os.path.basename(img_path))[0]}_OCR.txt"
    )

    try:
        # 初始化 PaddleOCR 识别器
        # lang="ch": 支持中英文识别
        # ocr_version="PP-OCRv5": 使用 PP-OCRv5 版本，精度更高
        # use_doc_orientation_classify=False: 不使用文档方向分类 (简化流程)
        # use_doc_unwarping=False: 不使用文档矫正 (简化流程)
        # use_textline_orientation=False: 不使用文本行方向检测 (简化流程)
        ocr = PaddleOCR(
            lang="ch",
            ocr_version="PP-OCRv5",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

        # 执行 OCR 预测，返回包含识别结果的列表
        result = ocr.predict(img_path)

        # 验证识别结果：检查是否有识别出的文本
        if not result[0]['rec_texts']:
            raise ValueError(f"No texts found in {img_path}!")

        # 验证识别结果：检查是否有置信度分数
        if not result[0]['rec_scores']:
            raise ValueError(f"No scores found in {img_path}!")

        # 根据置信度阈值过滤识别结果
        # filter_datas 格式：[(文本，分数), ...]
        filter_datas = [(text, score) for text, score in
                        zip(result[0]['rec_texts'], result[0]['rec_scores'])
                        if score > threshold]

        # 验证过滤后的结果：确保至少有一条有效数据
        if not filter_datas:
            raise ValueError(f"No datas found in {img_path}!")

        # 分离文本和分数，只保留文本内容
        rec_texts, _ = zip(*filter_datas)

        # 将识别结果写入文件
        if rec_texts:
            with open(output_path, 'w', encoding='utf-8') as file:
                # 每条文本占一行，UTF-8 编码避免乱码
                file.write('\n'.join(rec_texts))
            print(f"🎉 {img_path}-->识别完成!")
        else:
            logging.warning(f'❌ {img_path}-->识别失败!')

    except Exception as e:
        # 捕获所有异常并记录错误日志
        logging.error(f'❌ {img_path}-->处理出错!')
        logging.error(f'错误原因--->{e}')


def func(ROOT_DIR):
    """
    批量处理指定目录下的所有图像文件

    参数:
        ROOT_DIR (str): 待处理图像的根目录路径

    处理逻辑:
        1. 验证目录是否存在
        2. 第一次遍历：统计图像总数 (用于进度显示)
        3. 第二次遍历：逐个处理图像并调用 ocr_img()
        4. 跳过根目录本身，只处理子目录中的文件

    支持的图像格式:
        .png, .jpg, .jpeg, .gif, .bmp, .tiff

    进度显示:
        格式：🚀 [当前序号/总数]-->图像路径
    """
    # 验证目录存在性，不存在则直接退出程序
    if not os.path.exists(ROOT_DIR):
        exit(f"{ROOT_DIR}不存在!")

    # 定义支持的图像文件扩展名元组
    img_ext = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff')

    # 第一阶段：统计图像总数
    cnt_img = 0
    for root, dirs, files in os.walk(ROOT_DIR):
        # 跳过根目录本身，只处理子目录
        if root == ROOT_DIR:
            continue
        for file in files:
            # 不区分大小写判断文件扩展名
            if file.lower().endswith(img_ext):
                cnt_img += 1

    # 第二阶段：遍历并处理每个图像文件
    idx = 1
    for root, dirs, files in os.walk(ROOT_DIR):
        # 跳过根目录本身，只处理子目录
        if root == ROOT_DIR:
            continue
        for file in files:
            # 不区分大小写判断文件扩展名
            if file.lower().endswith(img_ext):
                # 构建图像完整路径
                img_path = os.path.join(root, file)
                # 打印处理进度
                print(f"🚀 [{idx}/{cnt_img}]-->{img_path}!")
                try:
                    # 调用单图识别函数
                    ocr_img(img_path)
                    # 成功处理后序号 +1
                    idx += 1
                except Exception as e:
                    # 记录单个文件处理失败的错误日志
                    logging.error(f'❌ {img_path}-->处理出错!')
                    logging.error(f'错误原因--->{e}')


if __name__ == "__main__":
    # 程序入口：设置待处理的根目录
    # ⚠️注意：必须使用绝对路径，否则可能导致路径解析错误
    # 示例：func(r"C:\Users\97653\Desktop\外贸图片")
    func("")