"""
qwen_vl_utils - Qwen2.5-VL 官方视觉信息处理工具
用于从 messages 中提取 image inputs 和 video inputs
来源: https://github.com/QwenLM/Qwen2.5-VL/blob/main/utils.py
"""

from typing import List, Dict, Any, Optional, Union
import base64


def fetch_image(http_url: str) -> bytes:
    """从 HTTP URL 下载图片"""
    import requests
    response = requests.get(http_url)
    return response.content


def load_image_from_base64(image_base64: str) -> bytes:
    """从 base64 字符串加载图片"""
    return base64.b64decode(image_base64)


def get_image_from_url(image_url: str) -> bytes:
    """从 URL 或本地路径加载图片 bytes"""
    if image_url.startswith("http://") or image_url.startswith("https://"):
        return fetch_image(image_url)
    elif image_url.startswith("file://"):
        image_url = image_url[7:]
    with open(image_url, "rb") as f:
        return f.read()


def process_vision_info(
    messages: List[Dict[str, Any]],
    return_video_kwargs: bool = False,
    device=None,
) -> tuple:
    """
    从对话消息中提取视觉信息（图片/视频）
    
    Args:
        messages: 包含视觉内容的对话消息列表
        return_video_kwargs: 是否返回视频处理参数
    
    Returns:
        (image_inputs, video_kwargs) - 图片输入列表和视频参数字典
    """
    image_inputs = []
    video_kwargs = {}

    for msg in messages:
        role = msg.get("role")
        if role not in ["user", "assistant"]:
            continue

        content = msg.get("content")
        if content is None:
            continue

        # 处理单个内容项或内容列表
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    item_type = item.get("type", "")
                    if item_type == "image":
                        image_url = item.get("image")
                        if image_url:
                            try:
                                image_bytes = get_image_from_url(image_url)
                                image_inputs.append(image_bytes)
                            except Exception:
                                pass
                    elif item_type == "video":
                        video_url = item.get("video")
                        if video_url:
                            video_kwargs["video_url"] = video_url
                            video_kwargs["fps"] = item.get("fps", 2.0)
                            video_kwargs["max_pixels"] = item.get("max_pixels", 1003520)
        elif isinstance(content, str):
            # 纯文本消息，无视觉信息
            pass

    return image_inputs, video_kwargs if return_video_kwargs else (image_inputs, None)
