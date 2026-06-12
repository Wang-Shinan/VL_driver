"""通用注册表 —— 让模型 / PEFT 方法 / 训练器 / 任务可按名字插拔。

用法::

    from autodrive.registry import Registry

    MODELS = Registry("models")

    @MODELS.register("qwen2_5_vl")
    class Qwen25VLAdapter(ModelAdapter):
        ...

    adapter_cls = MODELS.get("qwen2_5_vl")

设计目标：新增一个模型/方法只需在其模块里 `@REGISTRY.register("name")`，
框架其余部分（训练、推理、评估）完全不需改动。
"""

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str) -> None:
        self.name = name
        self._entries: Dict[str, T] = {}

    def register(self, key: str) -> Callable[[T], T]:
        """装饰器：把类/函数以 ``key`` 注册进表。"""

        def _wrap(obj: T) -> T:
            if key in self._entries:
                raise KeyError(f"[{self.name}] 重复注册: {key!r}")
            self._entries[key] = obj
            return obj

        return _wrap

    def get(self, key: str) -> T:
        if key not in self._entries:
            raise KeyError(
                f"[{self.name}] 未知条目 {key!r}，可选: {sorted(self._entries)}"
            )
        return self._entries[key]

    def keys(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries
