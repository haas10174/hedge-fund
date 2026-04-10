"""
Message bus with swappable backends:
  - asyncio (default, zero-infra, single process)
  - redis (multi-process production)
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from typing import Any, Callable, Coroutine

from config.settings import settings

logger = logging.getLogger(__name__)

HandlerType = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


class AsyncioBackend:
    def __init__(self) -> None:
        self._handlers: dict[str, list[HandlerType]] = defaultdict(list)

    async def publish(self, topic: str, message: dict[str, Any]) -> None:
        handlers = self._handlers.get(topic, [])
        if not handlers:
            return
        coros = [h(message) for h in handlers]
        results = await asyncio.gather(*coros, return_exceptions=True)
        for handler, r in zip(handlers, results):
            if isinstance(r, Exception):
                logger.error("Handler error on topic %s in %s: %s",
                             topic, getattr(handler, "__qualname__", handler), r, exc_info=r)

    def subscribe(self, topic: str, handler: HandlerType) -> None:
        self._handlers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: HandlerType) -> None:
        self._handlers[topic] = [h for h in self._handlers[topic] if h is not handler]

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


class RedisBackend:
    def __init__(self, url: str) -> None:
        self._url = url
        self._handlers: dict[str, list[HandlerType]] = defaultdict(list)
        self._pubsub = None
        self._redis = None
        self._listener_task: asyncio.Task | None = None

    async def start(self) -> None:
        import aioredis
        self._redis = await aioredis.from_url(self._url, decode_responses=True)
        self._pubsub = self._redis.pubsub()
        self._listener_task = asyncio.create_task(self._listen())

    async def stop(self) -> None:
        if self._listener_task:
            self._listener_task.cancel()
        if self._redis:
            await self._redis.close()

    async def publish(self, topic: str, message: dict[str, Any]) -> None:
        await self._redis.publish(topic, json.dumps(message))

    def subscribe(self, topic: str, handler: HandlerType) -> None:
        self._handlers[topic].append(handler)
        if self._pubsub:
            asyncio.create_task(self._pubsub.subscribe(topic))

    def unsubscribe(self, topic: str, handler: HandlerType) -> None:
        self._handlers[topic] = [h for h in self._handlers[topic] if h is not handler]

    async def _listen(self) -> None:
        async for msg in self._pubsub.listen():
            if msg["type"] != "message":
                continue
            topic = msg["channel"]
            data = json.loads(msg["data"])
            for handler in self._handlers.get(topic, []):
                try:
                    await handler(data)
                except Exception as e:
                    logger.error("Redis handler error on %s: %s", topic, e)


class MessageBus:
    def __init__(self) -> None:
        if settings.messaging_backend == "redis":
            self._backend: AsyncioBackend | RedisBackend = RedisBackend(settings.redis_url)
        else:
            self._backend = AsyncioBackend()

    async def start(self) -> None:
        await self._backend.start()
        logger.info("MessageBus started (backend=%s)", settings.messaging_backend)

    async def stop(self) -> None:
        await self._backend.stop()

    async def publish(self, topic: str, message: Any) -> None:
        if hasattr(message, "model_dump"):
            data = message.model_dump(mode="json")
        else:
            data = message
        logger.debug("BUS PUBLISH %s from %s", topic, data.get("sender_agent_id", "?"))
        await self._backend.publish(topic, data)

    def subscribe(self, topic: str, handler: HandlerType) -> None:
        self._backend.subscribe(topic, handler)

    def unsubscribe(self, topic: str, handler: HandlerType) -> None:
        self._backend.unsubscribe(topic, handler)
